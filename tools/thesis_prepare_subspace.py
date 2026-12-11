"""Estimate fixed rank-one class subspaces from training client means, without backgrounds."""
import argparse
import json
import subprocess
import time
from pathlib import Path

from thesis_train_fedavg import digest, load_split


def estimate_class(features, labels, clients, label, min_count=5):
    import torch
    ids, counts, means = [], [], []
    excluded = []
    for client in sorted(clients.unique().tolist()):
        selected = (clients == client) & (labels == label)
        count = int(selected.sum())
        if count < min_count:
            excluded.append({'client_id': client, 'n': count})
            continue
        ids.append(client); counts.append(count)
        means.append(features[selected].double().mean(0))
    d = features.shape[1]
    means = torch.stack(means) if means else torch.empty((0, d), dtype=torch.float64)
    result = {'client_ids': ids, 'counts': counts, 'client_means': means,
              'excluded_clients': excluded, 'basis': torch.empty((d, 0), dtype=torch.float64),
              'reference_center': means.mean(0) if ids else torch.zeros(d, dtype=torch.float64),
              'eigenvalues': torch.empty(0, dtype=torch.float64), 'valid': False,
              'numerical_rank': 0, 'reason': 'fewer_than_two_effective_clients'}
    if len(ids) < 2:
        return result
    offsets = means - result['reference_center']
    gram = offsets @ offsets.T / len(ids)
    values, vectors = torch.linalg.eigh(gram)
    values, vectors = values.flip(0).clamp_min(0), vectors.flip(1)
    # Relative tolerance plus an absolute variance floor; fixed before diagnosis.
    tolerance = max(float(values[0]) * 1e-10, 1e-12)
    rank = int((values > tolerance).sum())
    result.update(eigenvalues=values, numerical_rank=rank, eigenvalue_tolerance=tolerance)
    if rank == 0:
        result['reason'] = 'zero_numerical_scatter'
        return result
    basis = offsets.T @ vectors[:, :1] / (len(ids) * values[:1]).sqrt()
    # Resolve eigenvector sign deterministically; projections are sign invariant.
    if basis[basis[:, 0].abs().argmax(), 0] < 0:
        basis = -basis
    if not torch.isfinite(basis).all() or not torch.allclose(basis.T @ basis, torch.eye(1, dtype=torch.float64), atol=1e-9, rtol=0):
        raise ValueError('Invalid orthonormal subspace')
    result.update(basis=basis, valid=True, reason='rank_one_equal_client_pca',
                  explained_scatter_ratio=float(values[0] / values.sum()),
                  relative_eigengap=float((values[0] - values[1]) / values[0]))
    return result


def self_test():
    import torch
    torch.set_num_threads(1)
    h, y, c = [], [], []
    for client, shift in enumerate((-3., -1., 1., 3.)):
        for label in (0, 1):
            for _ in range(5):
                h.append([shift, label * 2., 1., 0.]); y.append(label); c.append(client)
    h, y, c = torch.tensor(h), torch.tensor(y), torch.tensor(c)
    expected = torch.diag(torch.tensor([1., 0., 0., 0.], dtype=torch.float64))
    for label in (0, 1):
        out = estimate_class(h, y, c, label)
        assert out['valid'] and out['numerical_rank'] == 1
        assert torch.allclose(out['basis'] @ out['basis'].T, expected, atol=1e-10)
        shifted = estimate_class(h.flip(0) + torch.tensor([10., -4., 2., 8.]), y.flip(0), c.flip(0), label)
        assert torch.allclose(shifted['basis'] @ shifted['basis'].T, expected, atol=1e-10)
        assert not estimate_class(h, y, c, label, min_count=6)['valid']
    same = h.clone(); same[:, 0] = 0
    assert estimate_class(same, y, c, 0)['reason'] == 'zero_numerical_scatter'
    one = c == 0
    assert estimate_class(h[one], y[one], c[one], 0)['reason'] == 'fewer_than_two_effective_clients'
    print('PASS: known direction recovered; translation/order invariance; small/zero-scatter cases skipped', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache-dir', 'manifest-dir', 'output'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if not all((args.cache_dir, args.manifest_dir, args.output)):
        parser.error('cache-dir, manifest-dir and output are required')
    if args.output.exists():
        raise FileExistsError(f'Output exists: {args.output}')
    cache, manifest = args.cache_dir, args.manifest_dir
    meta = json.loads((cache / 'cache_meta.json').read_text(encoding='utf-8-sig'))
    protocol = json.loads((manifest / 'protocol.json').read_text(encoding='utf-8-sig'))
    if (meta['protocol'] != 'thesis-clip-openai-vitb16-fp32-raw-v1'
            or meta['complete'] is not True or meta['smoke_only'] is not False
            or protocol['protocol'] != 'thesis-waterbirds-membership-v1'
            or protocol['num_clients'] != 30
            or digest(manifest / 'protocol.json') != meta['source_protocol_sha256']):
        raise ValueError('Complete matching CLIP cache and membership protocol required')
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = load_split(cache, manifest, 'train', meta, protocol)
    if set(train['client_id'].tolist()) != set(range(30)):
        raise ValueError('Expected all 30 clients')
    start = time.perf_counter()
    classes, reports = {}, {}
    for label in (0, 1):
        out = estimate_class(train['features'], train['y'], train['client_id'], label)
        classes[str(label)] = out
        reports[str(label)] = {key: value for key, value in out.items()
                               if key not in ('client_means', 'basis', 'reference_center', 'eigenvalues')}
        reports[str(label)]['eigenvalues'] = out['eigenvalues'].tolist()
        reports[str(label)]['effective_clients'] = len(out['client_ids'])
        reports[str(label)]['actual_rank'] = out['basis'].shape[1]
        print(f"class {label}: clients={len(out['client_ids'])}, rank={out['basis'].shape[1]}, reason={out['reason']}", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(classes, args.output / 'subspaces.pt')
    restored = torch.load(args.output / 'subspaces.pt', map_location='cpu', weights_only=True)
    for label in ('0', '1'):
        for key in ('client_means', 'basis', 'reference_center', 'eigenvalues'):
            if not torch.equal(classes[label][key], restored[label][key]):
                raise ValueError('Subspace artifact readback mismatch')
    effective_pairs = sum(len(c['client_ids']) for c in classes.values())
    total_rank = sum(c['basis'].shape[1] for c in classes.values())
    report = {'status': 'PASS', 'complete': True, 'protocol': 'thesis-class-subspace-equal-rank1-v1',
              'seed': protocol['partition_seed'], 'estimator': 'equal-client centered PCA via Gram eigendecomposition',
              'requested_rank_per_class': 1, 'min_class_samples_per_client': 5,
              'input_features': 'frozen raw CLIP 512-d; no per-sample normalization or trained adapter',
              'statistics_dtype': 'float64', 'rank_selection': 'fixed before background diagnosis; no tuning',
              'background_labels_read': False, 'validation_data_read': False, 'test_data_read': False,
              'classes': reports, 'valid_classes': [k for k, c in classes.items() if c['valid']],
              'estimation_and_save_seconds': time.perf_counter() - start,
              'cache_meta_sha256': digest(cache / 'cache_meta.json'),
              'source_protocol_sha256': digest(manifest / 'protocol.json'),
              'train_manifest_sha256': digest(manifest / 'train.csv'),
              'train_features_sha256': digest(cache / 'train.pt'),
              'subspaces_sha256': digest(args.output / 'subspaces.pt'),
              'statistics_upload_bytes_fp64_plus_int64_counts': effective_pairs * (512 * 8 + 8),
              'basis_broadcast_bytes_fp64_per_recipient': total_rank * 512 * 8,
              'communication_note': 'Logical statistics/basis tensors in current FP64 representation; excludes identifiers/control/transport; later FP32 casts must be accounted separately',
              'torch_version': torch.__version__, 'device': 'cpu', 'script_sha256': digest(Path(__file__)),
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                              cwd=Path(__file__).resolve().parents[1]).strip()}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('PASS: candidate subspaces saved; independent background alignment diagnosis pending')


if __name__ == '__main__':
    main()
