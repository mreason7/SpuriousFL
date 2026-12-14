"""Probe paired adapters on training features only, without optimizer updates."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch

from thesis_train_fedavg import build_model, derived_seed, digest, load_split, make_schedule
from thesis_train_invariance import featurize, invariance_loss, project_training_features

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/thesis'
SEEDS = (42, 3407, 2026)
EPS = 1e-8


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def inputs(seed):
    if seed == 42:
        ref, inv = BASE / 'fedavg_seed42_v1', BASE / 'invariance_seed42_v1'
        cache, manifest = BASE / 'clip_features_seed42', BASE / 'waterbirds_seed42'
    else:
        folder = BASE / 'paired_v1' / f'seed{seed}'
        ref, inv = folder / 'fedavg', folder / 'invariance'
        cache, manifest = folder / 'cache', folder / 'manifest'
    a, b = read(ref / 'summary.json'), read(inv / 'summary.json')
    cfg, method = read(ref / 'config.json'), read(inv / 'method_config.json')
    meta, protocol = read(cache / 'cache_meta.json'), read(manifest / 'protocol.json')
    if (cfg != dict(read(ROOT / 'conf/thesis_baseline_v1.json'), seed=seed)
            or method != read(ROOT / 'conf/thesis_invariance_v1.json')
            or method != b['method_config'] or method['lambda_invariance'] != 1
            or method['lambda_head_regularization'] != 0 or method['normalization_epsilon'] != EPS
            or protocol['partition_seed'] != seed or b['seed'] != seed
            or read(ref / 'schedule.json') != make_schedule(cfg)
            or b['reference_summary_sha256'] != digest(ref / 'summary.json')
            or b['method_config_sha256'] != digest(inv / 'method_config.json')
            or b['subspaces_sha256'] != digest(inv / 'subspaces.pt')
            or meta['source_protocol_sha256'] != digest(manifest / 'protocol.json')):
        raise ValueError(f'Seed {seed}: inconsistent source or configuration')
    for run, report, name in [(ref, a, 'FedAvg_random'), (inv, b, 'FedAvg_random_invariance')]:
        if (report['method'] != name or report['status'] != 'PASS'
                or report['formal_result'] is not True or report['smoke_only'] is not False
                or report['rounds_completed'] != 200 or report['test_evaluated'] is not False
                or report['background_labels_read'] is not False):
            raise ValueError(f'Expected complete training at {run}')
        if seed != 42:
            marker = read(run.parent / (run.name + '.done.json'))['files']
            for filename in ('last.pt', 'summary.json'):
                if digest(run / filename) != marker[filename]:
                    raise ValueError(f'Paired-run hash mismatch at {run / filename}')
        for path, field in [(run / 'config.json', 'config_sha256'), (run / 'initial.pt', 'initial_sha256'),
                            (run / 'schedule.json', 'schedule_sha256'),
                            (cache / 'cache_meta.json', 'cache_meta_sha256'),
                            (manifest / 'protocol.json', 'source_protocol_sha256')]:
            if digest(path) != report[field] or report[field] != a[field]:
                raise ValueError(f'Pairing or hash mismatch at {path}')
    spaces = load(inv / 'subspaces.pt')
    bases = {}
    for key in ('0', '1'):
        basis = spaces[key]['basis']
        if (not spaces[key]['valid'] or basis.shape != (512, 1) or basis.dtype != torch.float64
                or not torch.isfinite(basis).all() or abs(basis.norm().item() - 1) > 1e-9):
            raise ValueError(f'Invalid rank-one basis for class {key}')
        bases[int(key)] = basis.float()
    train = load_split(cache, manifest, 'train', meta, protocol)
    paths = {'initial': ref / 'initial.pt', 'E0_200': ref / 'last.pt', 'inv_200': inv / 'last.pt'}
    provenance = {'checkpoints': {k: digest(v) for k, v in paths.items()},
                  'fedavg_summary': digest(ref / 'summary.json'), 'inv_summary': digest(inv / 'summary.json'),
                  'subspaces': b['subspaces_sha256'], 'train': meta['splits']['train']['sha256']}
    return cfg, train, bases, paths, provenance


def first_batches(cfg, clients):
    # Replay the first minibatch of round 1 for each client at all three snapshots.
    if set(clients.tolist()) != set(range(cfg['num_clients'])):
        raise ValueError('Unexpected client IDs')
    for client in range(cfg['num_clients']):
        ids = torch.where(clients == client)[0]
        rng = torch.Generator().manual_seed(derived_seed(cfg['seed'], 'batch', 1, client))
        yield ids[torch.randint(len(ids), (cfg['batch_size'],), generator=rng)]


def gradients(model, h, hp, y, batches):
    params = list(model.down.parameters()) + list(model.up.parameters())
    ratios, cosines = [], []
    for idx in batches:
        z = featurize(model, h[idx])
        ce = torch.nn.functional.cross_entropy(model.head(z), y[idx])
        inv = invariance_loss(z, featurize(model, hp[idx]), EPS)
        gc = torch.cat([g.flatten() for g in torch.autograd.grad(ce, params, retain_graph=True)]).double()
        gi = torch.cat([g.flatten() for g in torch.autograd.grad(inv, params)]).double()
        c, i = gc.norm().item(), gi.norm().item()
        if not torch.isfinite(gc).all() or not torch.isfinite(gi).all():
            raise ValueError('Nonfinite gradient')
        if c > 0:
            ratios.append(i / c)
            if i > 0:
                cosines.append(torch.dot(gc, gi).item() / (c * i))
    return {'median_inv_over_ce': median(ratios) if ratios else None, 'ratio_n': len(ratios),
            'median_cosine': median(cosines) if cosines else None, 'cosine_n': len(cosines)}


@torch.no_grad()
def sensitivity(model, h, hp, y):
    z, zp = featurize(model, h), featurize(model, hp)
    logits, projected = model.head(z), model.head(zp)
    margin = logits[:, 1] - logits[:, 0]
    diff = (margin - (projected[:, 1] - projected[:, 0])).abs()
    flips = logits.argmax(1) != projected.argmax(1)
    values = {}
    for label in (0, 1):
        mask = y == label
        if not mask.any():
            raise ValueError('Both classes required')
        values[str(label)] = {'n': int(mask.sum()), 'inv_loss': invariance_loss(z[mask], zp[mask], EPS).item(),
                              'mean_abs_margin_shift': diff[mask].mean().item(), 'flips': int(flips[mask].sum())}
    return values, margin


def diagnose(seed):
    cfg, train, bases, paths, hashes = inputs(seed)
    h, y = train['features'], train['y']
    hp, valid = project_training_features(h, y, bases)
    if not valid.all():
        raise ValueError('Incomplete projection')
    batches = list(first_batches(cfg, train['client_id']))
    model = build_model(cfg['model']).eval()
    result, margins = {}, {}
    for name, path in paths.items():
        model.load_state_dict(load(path))
        by_class, margins[name] = sensitivity(model, h, hp, y)
        result[name] = {'classes': by_class, 'adapter_grad': gradients(model, h, hp, y, batches)}
    delta = (margins['E0_200'] - margins['inv_200']).abs()
    return {'seed': seed, 'snapshots': result, 'sha256': hashes,
            'unprojected_mean_abs_margin_difference': {str(i): delta[y == i].mean().item() for i in (0, 1)}}


def self_test():
    torch.manual_seed(42)
    cfg = {'input_dim': 8, 'rank': 3, 'classes': 2, 'layer_norm_affine': False,
           'seed': 42, 'batch_size': 8, 'num_clients': 3}
    model = build_model(cfg).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    h, y = torch.randn(24, 8), torch.arange(24) % 2
    batches = list(first_batches(cfg, torch.arange(24) // 8))
    hp, valid = project_training_features(h, y, {i: torch.eye(8)[:, i:i+1] for i in (0, 1)})
    assert valid.all() and (hp[torch.arange(24), y] == 0).all()
    identity, _ = sensitivity(model, h, h, y)
    assert all(v['inv_loss'] == v['mean_abs_margin_shift'] == v['flips'] == 0 for v in identity.values())
    zero = gradients(model, h, h, y, batches)
    assert zero['median_inv_over_ce'] == 0 and zero['cosine_n'] == 0
    actual, _ = sensitivity(model, h, hp, y)
    diff = (model(h) - model(hp)).detach()
    for i in (0, 1):
        expected = (diff[y == i, 1] - diff[y == i, 0]).abs().mean().item()
        assert abs(actual[str(i)]['mean_abs_margin_shift'] - expected) < 1e-6
    g = gradients(model, h, hp, y, batches)
    assert g['ratio_n'] == g['cosine_n'] == 3 and g['median_inv_over_ce'] > 0
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    print('PASS: identity, projection, margin, gradients and unchanged model')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--output', type=Path, default=BASE / 'invariance_mechanism_v1.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.self_test:
        self_test()
        return
    rows = []
    for seed in SEEDS:
        print(f'Checking seed {seed} on CPU...', flush=True)
        row = diagnose(seed)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != 'sha256'}, allow_nan=False), flush=True)
    report = {'protocol': 'thesis-invariance-mechanism-v1', 'split': 'train',
              'torch': str(torch.__version__), 'script_sha256': digest(Path(__file__)),
              'last_checkpoint_hashes': '42 measured now, 3407 and 2026 checked against paired-run markers',
              'batch_rule': 'first minibatch of round 1 per client, reused at all snapshots', 'rows': rows}
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output.exists():
        if read(args.output) != report:
            raise FileExistsError(f'Different report exists at {args.output}. Use a fresh --output path.')
    else:
        with args.output.open('x', encoding='utf-8') as f:
            f.write(payload)
    print('PASS: three training-only diagnostics, no model updates. Saved', args.output)


if __name__ == '__main__':
    main()
