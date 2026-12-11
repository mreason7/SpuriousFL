"""Diagnose frozen rank-one subspaces against validation background differences."""
import argparse
import csv
import json
import subprocess
import time
from pathlib import Path

from thesis_train_fedavg import derived_seed, digest, load_split


def align_backgrounds(rows, ids, labels):
    by_id = {int(row['img_id']): row for row in rows}
    if (len(ids) != len(labels) or len(by_id) != len(rows)
            or set(by_id) != set(ids) or len(set(ids)) != len(ids)):
        raise ValueError('Diagnostic IDs must exactly match validation IDs without duplicates')
    backgrounds = []
    for img_id, label in zip(ids, labels):
        row = by_id[img_id]
        if int(row['split']) != 1 or int(row['y']) != label or int(row['place']) not in (0, 1):
            raise ValueError('Invalid validation diagnostic label')
        backgrounds.append(int(row['place']))
    return backgrounds


def projection_ratio(basis, delta):
    import torch
    if (basis.ndim != 2 or delta.ndim != 1 or basis.shape[0] != len(delta)
            or basis.shape[1] != 1 or not torch.isfinite(basis).all() or not torch.isfinite(delta).all()
            or not torch.allclose(basis.T @ basis, torch.eye(1, dtype=basis.dtype), atol=1e-9, rtol=0)):
        raise ValueError('Finite rank-one orthonormal basis and compatible direction required')
    norm_sq = delta.square().sum()
    if norm_sq <= 1e-24:
        raise ValueError('Background difference direction is zero within fixed tolerance')
    value = float((basis.T @ delta).square().sum() / norm_sq)
    if not -1e-12 <= value <= 1 + 1e-12:
        raise ValueError('Invalid squared projection ratio')
    return min(1., max(0., value))


def random_ratios(delta, seed):
    import torch
    generator = torch.Generator(device='cpu').manual_seed(seed)
    directions = torch.randn((1000, len(delta)), generator=generator, dtype=torch.float64)
    directions /= directions.norm(dim=1, keepdim=True)
    unit = delta / delta.norm()
    return (directions @ unit).square().clamp(0, 1)


def self_test():
    import torch
    torch.set_num_threads(1)
    basis = torch.tensor([[1.], [0.]], dtype=torch.float64)
    for delta, expected in [([1., 0.], 1.), ([0., 1.], 0.), ([1., 1.], .5)]:
        d = torch.tensor(delta, dtype=torch.float64)
        assert abs(projection_ratio(basis, d) - expected) < 1e-12
        assert abs(projection_ratio(-basis, d * -7) - expected) < 1e-12
    for b, d in [(basis * 2, torch.ones(2, dtype=torch.float64)),
                 (basis, torch.zeros(2, dtype=torch.float64))]:
        try:
            projection_ratio(b, d)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid geometry accepted')
    d = torch.zeros(8, dtype=torch.float64); d[0] = 1
    random = random_ratios(d, 42)
    assert torch.equal(random, random_ratios(d, 42))
    assert abs(float(random.mean()) - 1/8) < .035
    rows = [{'img_id': 10, 'split': 1, 'y': 0, 'place': 1},
            {'img_id': 20, 'split': 1, 'y': 1, 'place': 0}]
    assert align_backgrounds(rows[::-1], [10, 20], [0, 1]) == [1, 0]
    for bad in [rows[:1], rows + rows[:1], [dict(rows[0], y=1), rows[1]],
                [dict(rows[0], split=2), rows[1]]]:
        try:
            align_backgrounds(bad, [10, 20], [0, 1])
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid diagnostic alignment accepted')
    print('PASS: known projection ratios, sign/scale invariance, random reproducibility, diagnostic ID checks', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('subspace-dir', 'cache-dir', 'manifest-dir', 'output'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if not all((args.subspace_dir, args.cache_dir, args.manifest_dir, args.output)):
        parser.error('subspace-dir, cache-dir, manifest-dir and output are required')
    if args.output.exists():
        raise FileExistsError(f'Output exists: {args.output}')
    def read_json(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))
    source, cache, manifest = args.subspace_dir, args.cache_dir, args.manifest_dir
    prep = read_json(source / 'summary.json')
    meta, protocol = read_json(cache / 'cache_meta.json'), read_json(manifest / 'protocol.json')
    if (prep['status'] != 'PASS' or prep['complete'] is not True
            or prep['protocol'] != 'thesis-class-subspace-equal-rank1-v1'
            or prep['requested_rank_per_class'] != 1 or prep['min_class_samples_per_client'] != 5
            or prep['statistics_dtype'] != 'float64' or prep['seed'] != protocol['partition_seed']
            or prep['background_labels_read'] is not False or prep['validation_data_read'] is not False
            or prep['test_data_read'] is not False):
        raise ValueError('Frozen label-free rank-one estimation required')
    for path, expected in [(source / 'subspaces.pt', prep['subspaces_sha256']),
                           (cache / 'cache_meta.json', prep['cache_meta_sha256']),
                           (manifest / 'protocol.json', prep['source_protocol_sha256']),
                           (manifest / 'train.csv', prep['train_manifest_sha256']),
                           (manifest / 'diagnostic_groups.csv', protocol['files_sha256']['diagnostic_groups.csv'])]:
        if digest(path) != expected:
            raise ValueError(f'Provenance hash mismatch: {path.name}')
    if (meta['complete'] is not True or meta['smoke_only'] is not False
            or meta['protocol'] != 'thesis-clip-openai-vitb16-fp32-raw-v1'
            or meta['source_protocol_sha256'] != prep['source_protocol_sha256']
            or meta['splits']['train']['sha256'] != prep['train_features_sha256']
            or protocol['files_sha256']['train.csv'] != prep['train_manifest_sha256']):
        raise ValueError('Subspace/cache membership mismatch')
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spaces = torch.load(source / 'subspaces.pt', map_location='cpu', weights_only=True)
    if set(spaces) != {'0', '1'}:
        raise ValueError('Expected exactly two class subspaces')
    val = load_split(cache, manifest, 'val', meta, protocol)
    if not (val['client_id'] == -1).all():
        raise ValueError('Validation data cannot have training client membership')
    with (manifest / 'train.csv').open(newline='', encoding='utf-8') as f:
        training_ids = {int(r['img_id']) for r in csv.DictReader(f)}
    if training_ids & set(val['img_id'].tolist()):
        raise ValueError('Training and diagnostic validation sets overlap')
    # Only validation background rows enter this diagnostic; training/test rows are skipped.
    with (manifest / 'diagnostic_groups.csv').open(newline='', encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if int(r['split']) == 1]
    backgrounds = torch.tensor(align_backgrounds(rows, val['img_id'].tolist(), val['y'].tolist()))
    expected_counts = {(0, 0): 467, (0, 1): 466, (1, 0): 133, (1, 1): 133}
    for (label, place), expected in expected_counts.items():
        if int(((val['y'] == label) & (backgrounds == place)).sum()) != expected:
            raise ValueError('Unexpected official validation group counts')
    start = time.perf_counter()
    reports, diagnostic_tensors = {}, {}
    table = ['# Validation background alignment, seed ' + str(prep['seed']), '',
             '| Class | Squared projection | Random mean | Random 2.5%--97.5% |',
             '| --- | ---: | ---: | ---: |']
    for label in (0, 1):
        key = str(label)
        space, recorded = spaces[key], prep['classes'][key]
        basis = space['basis']
        if (basis.dtype != torch.float64 or basis.shape != (512, recorded['actual_rank'])
                or space['valid'] != recorded['valid'] or space['client_ids'] != recorded['client_ids']
                or space['counts'] != recorded['counts']):
            raise ValueError('Saved basis metadata mismatch')
        land = val['features'][(val['y'] == label) & (backgrounds == 0)].double()
        water = val['features'][(val['y'] == label) & (backgrounds == 1)].double()
        delta = water.mean(0) - land.mean(0)
        seed = derived_seed(prep['seed'], 'subspace-alignment-random', label)
        row = {'class': label, 'land_n': len(land), 'water_n': len(water),
               'delta_norm': float(delta.norm()), 'rank': basis.shape[1], 'random_seed': seed,
               'training_explained_scatter_ratio': recorded.get('explained_scatter_ratio'),
               'training_relative_eigengap': recorded.get('relative_eigengap')}
        if not space['valid'] or float(delta.square().sum()) <= 1e-24:
            row.update(status='NOT_EVALUABLE', reason='missing_subspace' if not space['valid'] else 'zero_background_difference')
            diagnostic_tensors[key] = {'background_difference': delta}
            table.append(f'| {label} | N/A | N/A | N/A |')
            print(f"class {label}: NOT_EVALUABLE ({row['reason']})", flush=True)
        else:
            ratio = projection_ratio(basis, delta)
            random = random_ratios(delta, seed)
            quantiles = torch.quantile(random, torch.tensor([.025, .975], dtype=torch.float64)).tolist()
            row.update(status='PASS', squared_projection_ratio=ratio,
                       random_reference={'draws': 1000, 'rank': 1, 'mean': float(random.mean()),
                                         'q025': quantiles[0], 'q975': quantiles[1],
                                         'isotropic_expected_mean': 1/512})
            diagnostic_tensors[key] = {'background_difference': delta, 'random_squared_projection_ratios': random}
            table.append(f'| {label} | {ratio:.6f} | {float(random.mean()):.6f} | {quantiles[0]:.6f}--{quantiles[1]:.6f} |')
            print(f'class {label}: alignment={ratio:.6f}, random_mean={float(random.mean()):.6f}, random_95_range={quantiles}', flush=True)
        reports[key] = row
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(diagnostic_tensors, args.output / 'diagnostic_tensors.pt')
    table += ['', 'Class 0 = landbird; class 1 = waterbird. Ratios are in [0,1].',
              'Random interval describes the distribution of random directions, not a confidence interval of method performance.',
              'Background alignment does not establish a pure background direction or successful debiasing.']
    (args.output / 'alignment_table.md').write_text('\n'.join(table) + '\n', encoding='utf-8')
    report = {'status': 'PASS', 'protocol': 'thesis-subspace-validation-alignment-v1',
              'seed': prep['seed'], 'diagnostic_split': 'official_validation', 'n': len(val['y']),
              'classes': reports, 'all_classes_evaluable': all(r['status'] == 'PASS' for r in reports.values()),
              'metric': 'squared projection norm / squared background-difference norm; rank1 equals squared cosine',
              'background_labels_used_for': 'independent validation diagnosis only; no parameter selection',
              'training_features_read': False, 'test_features_read': False, 'source_subspaces_modified': False,
              'random_reference': '1000 independent normalized isotropic FP64 Gaussian vectors per class; CPU torch.Generator',
              'interval_definition': 'empirical random-direction 2.5% and 97.5% quantiles; not a performance confidence interval',
              'diagnosis_and_save_seconds': time.perf_counter() - start,
              'source_summary_sha256': digest(source / 'summary.json'),
              'source_subspaces_sha256': prep['subspaces_sha256'],
              'cache_meta_sha256': prep['cache_meta_sha256'], 'source_protocol_sha256': prep['source_protocol_sha256'],
              'validation_features_sha256': meta['splits']['val']['sha256'],
              'validation_manifest_sha256': digest(manifest / 'val.csv'),
              'diagnostic_groups_sha256': digest(manifest / 'diagnostic_groups.csv'),
              'diagnostic_tensors_sha256': digest(args.output / 'diagnostic_tensors.pt'),
              'alignment_table_sha256': digest(args.output / 'alignment_table.md'),
              'torch_version': torch.__version__, 'device': 'cpu', 'script_sha256': digest(Path(__file__)),
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                              cwd=Path(__file__).resolve().parents[1]).strip()}
    (args.output / 'alignment_results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('PASS: independent validation background alignment diagnosis complete')


if __name__ == '__main__':
    main()
