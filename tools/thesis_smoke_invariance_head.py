"""Check the V3 class-wise head penalty on a paired five-round prefix (no test)."""
import argparse
import json
import math
import os
from pathlib import Path

import torch

from thesis_diagnose_invariance import BASE, EPS, inputs, load, read
from thesis_train_fedavg import aggregate, build_model, derived_seed, digest, evaluate, load_split, snapshot
from thesis_train_invariance import featurize, invariance_loss, project_training_features
from thesis_train_invariance import train_block as inv_only_block

HEAD_WEIGHT = 1.0
SEED = 42


def head_penalty(weight, z, zp, labels):
    """Equal weight per represented class. Stop gradient through the residual."""
    terms = []
    delta = (z - zp).detach()
    for label in range(weight.size(0)):
        present = labels == label
        if present.any():
            direction = delta[present].mean(0)
            w = weight[label]
            cosine = torch.dot(w / (w.norm() + EPS), direction / (direction.norm() + EPS))
            terms.append(cosine.square())
    return torch.stack(terms).mean() if terms else weight.sum() * 0.


def head_block(model, h, hp, y, ids, cfg, rnd, client, coefficient=HEAD_WEIGHT):
    """Both classes have valid fixed bases. Use the v1 client and batch streams."""
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=cfg['learning_rate'],
                          momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    rng = torch.Generator().manual_seed(derived_seed(cfg['seed'], 'batch', rnd, client))
    totals = dict(ce=0., inv=0., head=0., total=0.)
    for _ in range(cfg['local_steps']):
        idx = ids[torch.randint(len(ids), (cfg['batch_size'],), generator=rng)].to(h.device)
        opt.zero_grad(set_to_none=True)
        z, zp = featurize(model, h[idx]), featurize(model, hp[idx])
        ce = torch.nn.functional.cross_entropy(model.head(z), y[idx])
        inv = invariance_loss(z, zp, EPS)
        penalty = head_penalty(model.head.weight, z, zp, y[idx])
        loss = ce + inv + coefficient * penalty
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite training loss')
        loss.backward()
        opt.step()
        for name, value in zip(totals, (ce, inv, penalty, loss)):
            totals[name] += value.item() / cfg['local_steps']
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Nonfinite parameters')
    return totals


def self_test():
    torch.manual_seed(42)
    w = torch.eye(2, requires_grad=True)
    z = torch.tensor([[1., 1.], [1., -1.], [1., 0.]], requires_grad=True)
    zp = torch.zeros_like(z, requires_grad=True)
    y = torch.tensor([0, 0, 1])
    # Class 0: parallel after averaging. Class 1: perpendicular.
    assert head_penalty(w, z, zp, y).item() == .5
    assert head_penalty(w, z, z, y).item() == 0
    assert head_penalty(w, z[:0], zp[:0], y[:0]).item() == 0
    p = head_penalty(w, z[:1], zp[:1], y[:1])
    assert abs(p.item() - .5) < 1e-6
    p.backward()
    assert z.grad is None and zp.grad is None
    assert w.grad[0].abs().sum() > 0 and w.grad[1].abs().sum() == 0

    cfg = dict(input_dim=512, rank=32, layer_norm_affine=False, classes=2, seed=42,
               learning_rate=.01, momentum=0., weight_decay=0., local_steps=5, batch_size=32)
    model = build_model(cfg)
    init = snapshot(model)
    h, y = torch.randn(64, 512), torch.arange(64) % 2
    hp, valid = project_training_features(h, y, {i: torch.eye(512)[:, i:i+1] for i in (0, 1)})
    ids = torch.arange(64)
    for steps in (1, 5):
        cfg['local_steps'] = steps
        model.load_state_dict(init)
        inv_only_block(model, h, hp, valid, y, ids, cfg, 1, 0, 1., EPS)
        expected = snapshot(model)
        model.load_state_dict(init)
        head_block(model, h, hp, y, ids, cfg, 1, 0, coefficient=0.)
        assert all(torch.equal(t, expected[k]) for k, t in model.state_dict().items())
        model.load_state_dict(init)
        head_block(model, h, hp, y, ids, cfg, 1, 0)
        assert not torch.equal(model.head.weight, expected['head.weight'])
        if steps == 1:
            assert all(torch.equal(t, expected[k]) for k, t in model.state_dict().items()
                       if k != 'head.weight')
    print('PASS: per-class means, missing/zero residuals, stop-gradient, paired SGD and head update')


def prefix(cfg, train, val, bases, initial, schedule, history, device):
    h, y = train['features'].to(device), train['y'].to(device)
    hp, valid = project_training_features(h, y, {k: b.to(device) for k, b in bases.items()})
    if not valid.all():
        raise ValueError('Both classes need valid bases')
    indices = {c: torch.where(train['client_id'] == c)[0] for c in range(cfg['num_clients'])}
    model = build_model(cfg['model']).to(device)
    local = build_model(cfg['model']).to(device)
    model.load_state_dict(initial)
    if evaluate(model, val, device) != history[0]['validation']:
        raise ValueError('Cannot reproduce initial validation')
    # Replay round 1 with the new coefficient set to zero before the smoke run.
    states, sizes = [], []
    for client in schedule[0]['clients']:
        local.load_state_dict(initial)
        head_block(local, h, hp, y, indices[client], cfg, 1, client, coefficient=0.)
        states.append(snapshot(local))
        sizes.append(len(indices[client]))
    model.load_state_dict(aggregate(states, sizes))
    if evaluate(model, val, device) != history[1]['validation']:
        raise ValueError('Zero-head round 1 failed to match the invariance-only run')
    print('PASS: zero-head round 1 reproduces previous validation. Resetting to initialization.', flush=True)
    model.load_state_dict(initial)
    output = []
    for entry in schedule[:5]:
        rnd, clients = entry['round'], entry['clients']
        start = snapshot(model)
        states, sizes, losses = [], [], []
        for client in clients:
            local.load_state_dict(start)
            losses.append(head_block(local, h, hp, y, indices[client], cfg, rnd, client))
            states.append(snapshot(local))
            sizes.append(len(indices[client]))
        model.load_state_dict(aggregate(states, sizes))
        metrics = {key: sum(x[key] for x in losses) / len(losses) for key in losses[0]}
        if (not 0 <= metrics['head'] <= 1.00001 or not math.isclose(
                metrics['total'], metrics['ce'] + metrics['inv'] + HEAD_WEIGHT * metrics['head'],
                rel_tol=1e-6, abs_tol=1e-7)):
            raise ValueError('Inconsistent objective')
        row = dict(round=rnd, clients=clients, losses=metrics, validation=evaluate(model, val, device))
        output.append(row)
        print(f"round {rnd}/5: CE={metrics['ce']:.5f}, inv={metrics['inv']:.6f}, "
              f"head={metrics['head']:.6f}, val_bal_acc={row['validation']['balanced_acc']:.4f}", flush=True)
    if len(output) != 5 or sum(len(r['clients']) for r in output) * cfg['local_steps'] != 330:
        raise ValueError('Invalid prefix budget')
    if not any(r['losses']['head'] > 0 for r in output):
        raise ValueError('No active head term')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--self-test', action='store_true')
    group.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', type=Path, default=BASE / 'invariance_head_smoke_seed42_v1.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.self_test:
        self_test()
        return
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if not torch.cuda.is_available():
        raise RuntimeError('Use the same CUDA environment as the paired reference')
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    print('Verifying paired seed 42 inputs...', flush=True)
    cfg, train, bases, paths, hashes = inputs(SEED)
    run = paths['inv_200'].parent
    if digest(run / 'metrics.jsonl') != read(run / 'summary.json')['metrics_history_sha256']:
        raise ValueError('Invariance reference history changed')
    history = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    schedule = read(run / 'schedule.json')
    cache, manifest = BASE / 'clip_features_seed42', BASE / 'waterbirds_seed42'
    val = load_split(cache, manifest, 'val', read(cache / 'cache_meta.json'), read(manifest / 'protocol.json'))
    if set(train['img_id'].tolist()) & set(val['img_id'].tolist()) or not (val['client_id'] == -1).all():
        raise ValueError('Invalid validation membership')
    rows = prefix(cfg, train, val, bases, load(paths['initial']), schedule, history, 'cuda')
    report = dict(status='PASS', protocol='thesis-invariance-head-smoke-v1', seed=SEED,
                  smoke_only=True, formal_result=False, test_evaluated=False, background_labels_read=False,
                  lambda_invariance=1., lambda_head=HEAD_WEIGHT, projection='raw', steps=330,
                  audit_steps=150, reference_sha256=hashes, script_sha256=digest(Path(__file__)),
                  torch=str(torch.__version__), rounds=rows)
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output.exists():
        if read(args.output) != report:
            raise FileExistsError(f'Use a new --output to preserve {args.output}')
    else:
        with args.output.open('x', encoding='utf-8') as f:
            f.write(payload)
    print('PASS: head regularization smoke only, no test evaluation. Saved', args.output)


if __name__ == '__main__':
    main()
