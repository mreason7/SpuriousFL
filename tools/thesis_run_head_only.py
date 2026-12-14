"""Head regularization without the invariance loss. Training/validation only."""
import argparse
import json
import math
import os
import shutil
import subprocess
import time

import torch

from thesis_diagnose_invariance import first_batches, inputs, load, read
from thesis_evaluate_fedavg import audit_history
from thesis_run_head_paired import BASE, ROOT, SEEDS, verify_training
from thesis_smoke_invariance_head import head_penalty
from thesis_train_fedavg import aggregate, build_model, derived_seed, digest, evaluate, load_split, snapshot
from thesis_train_invariance import featurize, project_training_features
from thesis_train_invariance_head import probe, save
from thesis_train_local import train_block as ce_block

METHOD = 'FedAvg_random_head_only'
PROTOCOL = 'thesis-head-only-v1'


def block(model, h, hp, y, ids, cfg, rnd, client, weight=1.):
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=cfg['learning_rate'],
                          momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    rng = torch.Generator().manual_seed(derived_seed(cfg['seed'], 'batch', rnd, client))
    totals = dict(ce=0., head=0., total=0.)
    for _ in range(cfg['local_steps']):
        batch = ids[torch.randint(len(ids), (cfg['batch_size'],), generator=rng)].to(h.device)
        opt.zero_grad(set_to_none=True)
        z = featurize(model, h[batch])
        ce = torch.nn.functional.cross_entropy(model.head(z), y[batch])
        # Same detached residual as the joint model. No invariance term or frozen adapter.
        with torch.no_grad():
            zp = featurize(model, hp[batch])
        penalty = head_penalty(model.head.weight, z, zp, y[batch])
        loss = ce + weight * penalty
        if not torch.isfinite(loss):
            raise ValueError('Nonfinite loss')
        loss.backward()
        opt.step()
        for key, value in zip(totals, (ce, penalty, loss)):
            totals[key] += value.item() / cfg['local_steps']
    if any(not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('Nonfinite model')
    return totals


def self_test():
    torch.manual_seed(42)
    cfg = read(ROOT / 'conf/thesis_baseline_v1.json')
    m = build_model(cfg['model'])
    init = snapshot(m)
    h = torch.randn(64, 512)
    y, ids = torch.arange(64) % 2, torch.arange(64)
    hp, _ = project_training_features(h, y, {i: torch.eye(512)[:, i:i+1] for i in (0, 1)})
    for steps in (1, 5):
        cfg['local_steps'] = steps
        m.load_state_dict(init)
        ce_block(m, h, y, ids, cfg, 1, 0)
        baseline = snapshot(m)
        for projected, weight in [(hp, 0.), (h, 1.)]:
            m.load_state_dict(init)
            block(m, h, projected, y, ids, cfg, 1, 0, weight)
            assert all(torch.equal(v, baseline[k]) for k, v in m.state_dict().items())
        m.load_state_dict(init)
        loss = block(m, h, hp, y, ids, cfg, 1, 0)
        assert loss['head'] > 0 and not torch.equal(m.head.weight, baseline['head.weight'])
        if steps == 1:
            assert all(torch.equal(v, baseline[k]) for k, v in m.state_dict().items() if k != 'head.weight')
            assert not torch.equal(m.up.weight, init['up.weight'])
    print('PASS: CE replay, zero residual, head-only direct update and trainable adapter', flush=True)


def run(seed, out, device, commit, smoke=False):
    cfg, train, bases, paths, hashes = inputs(seed)
    joint = verify_training(seed)
    if hashes != joint['reference_sha256']:
        raise ValueError('Inputs differ from joint training')
    ref = paths['initial'].parent
    inv = paths['inv_200'].parent
    schedule = read(ref / 'schedule.json')
    if seed == 42:
        cache, manifest = BASE / 'clip_features_seed42', BASE / 'waterbirds_seed42'
    else:
        cache, manifest = ref.parent / 'cache', ref.parent / 'manifest'
    val = load_split(cache, manifest, 'val', read(cache / 'cache_meta.json'), read(manifest / 'protocol.json'))
    if set(train['img_id'].tolist()) & set(val['img_id'].tolist()) or not (val['client_id'] == -1).all():
        raise ValueError('Invalid validation membership')
    h, y = train['features'].to(device), train['y'].to(device)
    hp, valid = project_training_features(h, y, {k: b.to(device) for k, b in bases.items()})
    if not valid.all():
        raise ValueError('Missing basis')
    indices = {i: torch.where(train['client_id'] == i)[0] for i in range(cfg['num_clients'])}
    initial = load(paths['initial'])
    model, local = (build_model(cfg['model']).to(device) for _ in range(2))
    model.load_state_dict(initial)
    best = evaluate(model, val, device)
    with (ref / 'metrics.jsonl').open(encoding='utf8') as f:
        first = [json.loads(next(f)) for _ in range(2)]
    if best != first[0]['validation'] or first[1]['clients'] != schedule[0]['clients']:
        raise ValueError('FedAvg initialization or first schedule mismatch')

    def advance(entry, coefficient):
        state = snapshot(model)
        losses, states, sizes = [], [], []
        for client in entry['clients']:
            local.load_state_dict(state)
            ids = indices[client]
            losses.append(block(local, h, hp, y, ids, cfg, entry['round'], client, coefficient))
            states.append(snapshot(local))
            sizes.append(len(ids))
        model.load_state_dict(aggregate(states, sizes))
        means = {k: sum(l[k] for l in losses) / len(losses) for k in losses[0]}
        if (not 0 <= means['head'] <= 1.00001 or not math.isclose(
                means['ce'] + coefficient * means['head'], means['total'], rel_tol=1e-6, abs_tol=1e-7)):
            raise ValueError('Unexpected objective')
        return dict(entry, losses=means, validation=evaluate(model, val, device))

    check = advance(schedule[0], 0.)
    if (check['validation'] != first[1]['validation'] or not math.isclose(
            check['losses']['ce'], first[1]['mean_local_step_loss'], rel_tol=1e-5, abs_tol=1e-7)):
        raise ValueError('FedAvg first round not reproduced')
    print(f'[{seed}] PASS: CE-only first round reproduced. Restarting from initial.pt', flush=True)
    model.load_state_dict(initial)
    rounds = 5 if smoke else 200
    method = dict(joint['method_config'], protocol=PROTOCOL, lambda_invariance=0.,
                  invariance='disabled; projected path used only in detached head residual')
    if not smoke:
        out.mkdir(parents=True, exist_ok=False)
        for name in ('config.json', 'schedule.json', 'initial.pt', 'subspaces.pt', 'subspace_summary.json'):
            shutil.copyfile(inv / name, out / name)
        save(out / 'method_config.json', method)
    start = time.perf_counter()
    best_round, best_state = 0, initial
    records = [dict(round=0, validation=best)]
    for entry in schedule[:rounds]:
        row = advance(entry, 1.)
        rnd, score = row['round'], row['validation']
        if score['balanced_acc'] > best['balanced_acc']:
            best_round, best, best_state = rnd, score, snapshot(model)
        row['best_round'] = best_round
        records.append(row)
        if rnd <= 5 or rnd % 20 == 0:
            print(f"[{seed}] {rnd}/{rounds}: CE={row['losses']['ce']:.6f}, head={row['losses']['head']:.6f}, "
                  f"val_bal_acc={score['balanced_acc']:.4f}, best_round={best_round}", flush=True)
    steps = sum(len(r['clients']) for r in records[1:]) * cfg['local_steps']
    if steps != (330 if smoke else 9105) or not any(r['losses']['head'] > 0 for r in records[1:]):
        raise ValueError('Inactive penalty or wrong step count')
    if smoke:
        print('PASS: five-round head-only smoke, no saved weights or test evaluation')
        return
    with (out / 'metrics.jsonl').open('x', encoding='utf8') as f:
        for row in records:
            print(json.dumps(row, allow_nan=False), file=f)
    torch.save(best_state, out / 'best.pt')
    torch.save(snapshot(model), out / 'last.pt')
    model.load_state_dict(load(out / 'best.pt'))
    if evaluate(model, val, device) != best:
        raise ValueError('Best checkpoint mismatch')
    elapsed = time.perf_counter() - start
    model.load_state_dict(load(out / 'last.pt'))
    diagnostic = probe(model, (h, hp, y, indices), [b.to(device) for b in first_batches(cfg, train['client_id'])])
    report = dict(status='PASS', method=METHOD, seed=seed, method_config=method, smoke_only=False,
                  formal_result=True, test_evaluated=False, background_labels_read=False,
                  inference_uses_labels_or_subspaces=False, alignment_diagnostics_read=False,
                  rounds_completed=rounds, best_round=best_round, best_validation=best,
                  local_optimizer_steps=steps, control_replay_steps=150, reference_sha256=hashes,
                  probe_round200=diagnostic, training_validation_checkpoint_wall_seconds=elapsed,
                  script_sha256=digest(__file__), head_code_sha256=joint['head_code_sha256'],
                  git_commit=commit, torch_version=str(torch.__version__), device=str(device))
    for k in ('cache_meta_sha256', 'source_protocol_sha256', 'valid_subspace_classes',
              'statistics_upload_bytes_fp64_plus_int64_counts', 'basis_downlink_bytes_fp32_all_30_clients'):
        report[k] = joint[k]
    payload = sum(x.numel() * x.element_size() for x in model.state_dict().values())
    report.update(model_payload_bytes=payload, trainable_parameters=sum(p.numel() for p in model.parameters()),
                  uplink_payload_bytes=payload * (steps // cfg['local_steps']),
                  downlink_payload_bytes=payload * (steps // cfg['local_steps']))
    for name, field in FILES.items():
        report[field] = digest(out / name)
    verify(out, report, seed, joint)
    save(out / 'summary.json', report)
    return report


FILES = {
    'config.json': 'config_sha256', 'schedule.json': 'schedule_sha256', 'initial.pt': 'initial_sha256',
    'subspaces.pt': 'subspaces_sha256', 'subspace_summary.json': 'subspace_summary_sha256',
    'method_config.json': 'method_config_sha256', 'metrics.jsonl': 'metrics_history_sha256',
    'best.pt': 'best_sha256', 'last.pt': 'last_sha256',
}


def verify(out, report, seed, joint):
    expected = dict(joint['method_config'], protocol=PROTOCOL, lambda_invariance=0.,
                    invariance='disabled; projected path used only in detached head residual')
    if (report['status'] != 'PASS' or report['method'] != METHOD or report['seed'] != seed
            or report['smoke_only'] is not False or report['formal_result'] is not True
            or report['background_labels_read'] is not False or report['test_evaluated'] is not False
            or report['rounds_completed'] != 200 or report['local_optimizer_steps'] != 9105
            or report['script_sha256'] != digest(__file__) or report['method_config'] != expected
            or read(out / 'method_config.json') != expected or expected['lambda_head_regularization'] != 1):
        raise ValueError(f'Invalid training record at {out}')
    for name, field in FILES.items():
        if digest(out / name) != report[field]:
            raise ValueError(f'Changed {out / name}')
    for key in ('schedule_sha256', 'initial_sha256', 'config_sha256', 'subspaces_sha256',
                'subspace_summary_sha256', 'trainable_parameters', 'model_payload_bytes', 'reference_sha256',
                'head_code_sha256', 'cache_meta_sha256', 'source_protocol_sha256', 'local_optimizer_steps',
                'uplink_payload_bytes', 'downlink_payload_bytes'):
        if report[key] != joint[key]:
            raise ValueError(f'Pairing mismatch: {key}')
    with (out / 'metrics.jsonl').open(encoding='utf8') as f:
        history = [json.loads(line) for line in f]
    audit_history(history, read(out / 'schedule.json'), report)
    for row in history[1:]:
        loss = row['losses']
        if not (0 <= loss['head'] <= 1.00001 and math.isfinite(loss['total'])
                and math.isclose(loss['ce'] + loss['head'], loss['total'], rel_tol=1e-6, abs_tol=1e-7)):
            raise ValueError('Invalid objective history')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--self-test', action='store_true')
    mode.add_argument('--smoke', action='store_true', help='Seed 42, five rounds, no output files')
    mode.add_argument('--train-all', action='store_true', help='Train and validate the three paired seeds')
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1)
    self_test()
    if args.self_test:
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    rows = []
    for seed in ([42] if args.smoke else SEEDS):
        torch.manual_seed(seed)
        out = BASE / f'head_only_seed{seed}_v1'
        print(f'Checking seed {seed}, commit {commit[:7]}...', flush=True)
        if args.smoke:
            run(seed, out, 'cuda', commit, smoke=True)
            return
        if out.exists():
            if not (out / 'summary.json').is_file():
                raise FileExistsError(f'Preserved incomplete directory: {out}')
            report = read(out / 'summary.json')
            verify(out, report, seed, verify_training(seed))
            print('Verified existing training:', out)
        else:
            report = run(seed, out, 'cuda', commit)
            print('Saved:', out)
        rows.append({k: report[k] for k in ('seed', 'best_round', 'best_validation', 'local_optimizer_steps',
                                           'training_validation_checkpoint_wall_seconds', 'test_evaluated')})
    print(json.dumps(rows, indent=2))
    print('PASS: all three head-only trainings verified, no test evaluation')


if __name__ == '__main__':
    main()
