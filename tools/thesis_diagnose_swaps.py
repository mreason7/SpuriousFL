"""Training-only adapter/head swaps on the existing paired round-200 checkpoints."""
import argparse
import json
import math
from pathlib import Path

import torch

from thesis_diagnose_invariance import BASE, SEEDS, inputs, load, read
from thesis_train_fedavg import build_model, digest
from thesis_train_invariance import featurize, project_training_features

V1 = BASE / 'invariance_mechanism_v1.json'
MODELS = ('E0_200', 'inv_200')


def centered_projection(h, y, bases):
    """Keep the empirical per-class mean score along u, using samples as weights."""
    centered = h.clone()
    fractions = {}
    for label, basis in bases.items():
        mask = y == label
        score = (h[mask] @ basis).double()
        if score.shape != (int(mask.sum()), 1) or not len(score):
            raise ValueError('Expected a rank-one projection and both classes')
        power = score.square().mean().item()
        mean = score.mean()
        fractions[str(label)] = mean.item() ** 2 / power if power else None
        centered[mask] = h[mask] - (score - mean).float() @ basis.T
    return centered, fractions


def decompose(cells):
    """First index: adapter. Second index: head. Average the two replacement orders."""
    a, b, c, d = (cells[k] for k in ('00', '10', '01', '11'))
    adapter = ((b - a) + (d - c)) / 2
    head = ((c - a) + (d - b)) / 2
    if not math.isclose(adapter + head, d - a, abs_tol=1e-10):
        raise ValueError('Inconsistent decomposition')
    return {'cells': cells, 'adapter_delta': adapter, 'head_delta': head, 'total_delta': d - a}


def margin(head, z):
    logits = head(z)
    return logits[:, 1] - logits[:, 0]


@torch.no_grad()
def probe(models, h, y, bases):
    raw, valid = project_training_features(h, y, bases)
    if not valid.all() or set(bases) != {0, 1}:
        raise ValueError('Expected a valid basis for every sample')
    centered, fractions = centered_projection(h, y, bases)
    z = [featurize(model, h) for model in models]
    scores = {(i, j): margin(model.head, features)
              for i, features in enumerate(z) for j, model in enumerate(models)}
    results = {}
    for label in (0, 1):
        mask = y == label
        # A tie is class 0, as in torch.argmax with two logits.
        flips = ((scores[0, 0] > 0) != (scores[1, 1] > 0)) & mask
        results[str(label)] = {'n': int(mask.sum()), 'original_pair_flips': int(flips.sum()),
                               'mean_projection_energy_fraction': fractions[str(label)]}
    for mode, features in [('raw', raw), ('centered', centered)]:
        projected = [featurize(model, features) for model in models]
        shifts = {(i, j): (scores[i, j] - margin(models[j].head, projected[i])).abs()
                  for i, j in scores}
        for label in (0, 1):
            mask = y == label
            cells = {f'{i}{j}': float(v[mask].double().mean()) for (i, j), v in shifts.items()}
            results[str(label)][mode] = decompose(cells)
    return results


def diagnose(seed, previous):
    cfg, train, bases, paths, hashes = inputs(seed)
    if previous['seed'] != seed or previous['sha256'] != hashes:
        raise ValueError(f'Seed {seed}: inputs differ from the first diagnostic')
    models = []
    for name in MODELS:
        model = build_model(cfg['model'])
        model.load_state_dict(load(paths[name]))
        models.append(model.eval())
    classes = probe(models, train['features'], train['y'], bases)
    for label, values in classes.items():
        for idx, name in enumerate(MODELS):
            ref = previous['snapshots'][name]['classes'][label]
            now = values['raw']['cells'][str(idx) * 2]
            if (values['n'] != ref['n'] or not math.isclose(now, ref['mean_abs_margin_shift'],
                                                          rel_tol=1e-5, abs_tol=1e-6)):
                raise ValueError(f'Seed {seed}, class {label}: cannot reproduce {name} sensitivity')
    return {'seed': seed, 'classes': classes, 'sha256': hashes}


def self_test():
    bases = {0: torch.eye(3)[:, :1], 1: torch.eye(3)[:, 1:2]}
    h = torch.tensor([[1., 0., 0.], [3., 0., 1.], [1., -2., 1.], [1., 2., 3.]])
    y = torch.tensor([0, 0, 1, 1])
    centered, fractions = centered_projection(h, y, bases)
    assert fractions == {'0': 0.8, '1': 0.0}
    assert torch.equal(centered[:2, 0], torch.tensor([2., 2.]))
    assert torch.equal(centered[2:, 1], torch.zeros(2))
    for label in (0, 1):
        assert torch.equal(h[y == label].mean(0), centered[y == label].mean(0))
    d = decompose({'00': 5., '10': 2., '01': 6., '11': 4.})
    assert d['adapter_delta'] == -2.5 and d['head_delta'] == 1.5
    torch.manual_seed(42)
    cfg = {'input_dim': 3, 'rank': 2, 'layer_norm_affine': False, 'classes': 2}
    m0, m1 = build_model(cfg).eval(), build_model(cfg).eval()
    m1.load_state_dict(m0.state_dict())
    with torch.no_grad():
        m1.head.weight.mul_(2)
    res = probe([m0, m1], h, y, bases)
    for val in res.values():
        assert val['raw']['adapter_delta'] == 0
        assert math.isclose(val['raw']['cells']['11'], 2 * val['raw']['cells']['00'], abs_tol=1e-6)
    m1.load_state_dict(m0.state_dict())
    with torch.no_grad():
        m1.up.weight.fill_(0)
        m1.up.bias[0] = 1.
    before = [p.clone() for m in (m0, m1) for p in m.parameters()]
    res = probe([m0, m1], h, y, bases)
    assert all(v['raw']['head_delta'] == 0 for v in res.values())
    assert any(abs(v['raw']['adapter_delta']) > 1e-6 for v in res.values())
    assert all(torch.equal(p, q) for p, q in zip(before, list(m0.parameters()) + list(m1.parameters())))
    print('PASS: centering, attribution identity, isolated swaps, unchanged weights')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--output', type=Path, default=BASE / 'invariance_swaps_v1.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.self_test:
        self_test()
        return
    previous = read(V1)
    if (previous['protocol'] != 'thesis-invariance-mechanism-v1' or previous['split'] != 'train'
            or [row['seed'] for row in previous['rows']] != list(SEEDS)):
        raise ValueError('Expected the three-seed training diagnostic')
    rows = []
    for seed, prior in zip(SEEDS, previous['rows']):
        print(f'Checking seed {seed} on CPU...', flush=True)
        row = diagnose(seed, prior)
        rows.append(row)
        print(json.dumps({'seed': seed, 'classes': row['classes']}, allow_nan=False), flush=True)
    report = {'protocol': 'thesis-invariance-swaps-v1', 'split': 'train', 'round': 200,
              'torch': str(torch.__version__), 'script_sha256': digest(Path(__file__)),
              'previous_sha256': digest(V1), 'rows': rows}
    payload = json.dumps(report, indent=2, allow_nan=False) + '\n'
    if args.output.exists():
        if read(args.output) != report:
            raise FileExistsError(f'Use a new --output path to preserve {args.output}')
    else:
        with args.output.open('x', encoding='utf-8') as f:
            f.write(payload)
    print('PASS: matched previous diagnostics, training features only, no updates. Saved', args.output)


if __name__ == '__main__':
    main()
