"""Rebuild the common first round and estimate legacy FedDiverse DHT on CLIP features."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from thesis_train_fedavg import aggregate, build_model, derived_seed, digest, evaluate, load_split, snapshot
from thesis_train_local import train_block


class FeatureDataset:
    """Legacy loader interface. Attribute slot is a constant, never real background."""
    def __init__(self, h, y):
        self.h, self.y = h, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return i, self.h[i], (self.y[i], 0)


def featurize(model, h):
    import torch
    return model.norm(h + model.up(torch.nn.functional.gelu(model.down(h))))


def class_weights(labels):
    import torch
    weights = torch.zeros(len(labels))
    for label, count in zip(*torch.unique(labels, return_counts=True)):
        weights[labels == label] = len(labels) / count
    return weights / weights.max()


def gce(logits, targets, q=.3):
    import torch
    probs = torch.softmax(logits, dim=1)[torch.arange(len(targets), device=targets.device), targets]
    return ((1 - probs.pow(q)) / q).mean()


def legacy_modules():
    # Import the existing inference implementation, not the old image/model pipeline.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.optimizers import matrix_inference as inference
    from src.optimizers.dataloaders import InfiniteDataLoader
    from src.baseline_validation import choose_pivot
    from src import corr
    return inference, InfiniteDataLoader, choose_pivot, corr


def self_test():
    import torch
    from torch.utils.data import TensorDataset
    inference, _, choose_pivot, corr = legacy_modules()
    torch.manual_seed(42)
    model = build_model({'input_dim': 512, 'rank': 32, 'classes': 2, 'layer_norm_affine': False})
    h = torch.randn(6, 512)
    assert torch.equal(model(h), model.head(featurize(model, h)))
    labels = torch.tensor([0, 0, 0, 0, 1, 1])
    weights = class_weights(labels)
    assert weights[labels == 0].sum() == weights[labels == 1].sum()
    logits = torch.zeros(2, 2, requires_grad=True)
    loss = gce(logits, torch.tensor([0, 1]))
    assert abs(loss.item() - (1 - .5**.3) / .3) < 1e-6
    loss.backward(); assert torch.isfinite(logits.grad).all()
    # Legacy pivot uses max-normalized weights: the first class wins this tie.
    ds = TensorDataset(h, torch.tensor([0, 0, 0, 1, 0, 1]), labels, torch.zeros(6, dtype=torch.long))
    splits = inference.split_by_class(ds)
    pivot = choose_pivot(splits, 'legacy'); assert int(pivot) == 0
    classifier = torch.nn.Linear(512, 2)
    matrix = inference.estimate_interaction_matrix(2, 2, splits, pivot, classifier,
                                                 {'batch_size': 4}, 'cpu', verbose=0)
    assert torch.equal(matrix.sum(1), torch.tensor([4, 2]))
    assert matrix[0].tolist() == [3, 1]
    assert all(__import__('math').isfinite(float(f(matrix.numpy()))) for f in (corr.SC, corr.AI, corr.CI))
    print('PASS: adapter feature interface, class reweighting, GCE, legacy pivot and matrix counts', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', type=Path)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--manifest-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Estimate clients 0,1,2 only; not usable for formal selection')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        import torch
        torch.set_num_threads(1)
        print('Starting CPU FedDiverse component self-test...', flush=True)
        self_test(); return
    if not all((args.reference_dir, args.cache_dir, args.manifest_dir, args.output)):
        parser.error('reference-dir, cache-dir, manifest-dir and output are required')
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}')
    def read_json(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))
    ref, cache, manifest = args.reference_dir, args.cache_dir, args.manifest_dir
    summary, cfg = read_json(ref / 'summary.json'), read_json(ref / 'config.json')
    meta, protocol = read_json(cache / 'cache_meta.json'), read_json(manifest / 'protocol.json')
    if (summary['method'] != 'FedAvg_random' or summary['status'] != 'PASS'
            or summary['smoke_only'] is not False or summary['rounds_completed'] != cfg['rounds']
            or cfg['protocol'] != 'thesis-baseline-v1' or not cfg['first_round_all_clients']
            or cfg['num_clients'] != 30 or cfg['sampling'] != 'uniform_with_replacement'):
        raise ValueError('Unsupported reference training protocol')
    for name, field in [('config.json', 'config_sha256'), ('initial.pt', 'initial_sha256')]:
        if digest(ref / name) != summary[field]:
            raise ValueError(f'Reference hash mismatch: {name}')
    if (digest(cache / 'cache_meta.json') != summary['cache_meta_sha256']
            or digest(manifest / 'protocol.json') != summary['source_protocol_sha256']
            or digest(manifest / 'protocol.json') != meta['source_protocol_sha256']
            or meta['complete'] is not True or meta['smoke_only'] is not False):
        raise ValueError('Reference cache/manifest mismatch')
    history = [json.loads(line) for line in (ref / 'metrics.jsonl').read_text().splitlines()]
    first_round = [r for r in history if r['round'] == 1]
    if len(first_round) != 1 or first_round[0]['clients'] != list(range(30)):
        raise ValueError('Expected the recorded all-client first round')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import numpy as np
    import torch
    from torch.utils.data import TensorDataset
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    inference, InfiniteDataLoader, choose_pivot, corr = legacy_modules()
    train = load_split(cache, manifest, 'train', meta, protocol)
    val = load_split(cache, manifest, 'val', meta, protocol)
    if set(train['img_id'].tolist()) & set(val['img_id'].tolist()):
        raise ValueError('Train/validation overlap')
    initial = torch.load(ref / 'initial.pt', map_location='cpu', weights_only=True)
    model = build_model(cfg['model']).to('cuda')
    h, y = train['features'].to('cuda'), train['y'].to('cuda')
    states, sizes = [], []
    start = time.perf_counter()
    print('Rebuilding the common first-round FedAvg model...', flush=True)
    for client in range(30):
        ids = torch.where(train['client_id'] == client)[0]
        if not len(ids):
            raise ValueError('Missing training client')
        model.load_state_dict(initial)
        train_block(model, h, y, ids, cfg, 1, client)
        states.append(snapshot(model)); sizes.append(len(ids))
    warmup = aggregate(states, sizes)
    model.load_state_dict(warmup)
    warmup_validation = evaluate(model, val, 'cuda')
    if warmup_validation != first_round[0]['validation']:
        raise ValueError('Reconstructed first round does not reproduce FedAvg validation')
    # Reconstructing this round verifies the protocol; it is not an extra model update.
    warmup_seconds = time.perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=False)
    torch.save(warmup, args.output / 'warmup.pt')
    print('PASS: common first-round validation reproduced', flush=True)
    clients = list(range(3)) if args.smoke else list(range(30))
    records = []
    start = time.perf_counter()
    for client in clients:
        ids = torch.where(train['client_id'] == client)[0]
        ch, cy = train['features'][ids], train['y'][ids]
        if set(cy.tolist()) != {0, 1}:
            raise ValueError('Both classes required by this binary DHT protocol')
        model.load_state_dict(warmup)
        torch.manual_seed(derived_seed(cfg['seed'], 'dht-bias', client))
        loader = iter(InfiniteDataLoader(FeatureDataset(ch, cy), weights=class_weights(cy),
                                         batch_size=cfg['batch_size']))
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg['learning_rate'],
                                    momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
        # Legacy loop is range(steps + 1): 50 means 51 actual optimization steps.
        inference.training(model, loader, optimizer, 50, gce, 'cuda', verbose=0)
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('Nonfinite biased-model parameters')
        model.eval()
        features, errors = [], []
        with torch.inference_mode():
            for offset in range(0, len(ch), cfg['batch_size']):
                z = featurize(model, ch[offset:offset + cfg['batch_size']].to('cuda'))
                pred = model.head(z).argmax(1).cpu()
                if not torch.isfinite(z).all():
                    raise RuntimeError('Nonfinite biased-model feature')
                features.append(z.cpu())
                errors.append((pred != cy[offset:offset + len(pred)]).long())
        error_labels = torch.cat(errors)
        # Last tensor is solely a constant placeholder for the legacy interface.
        error_dataset = TensorDataset(torch.cat(features), error_labels, cy, torch.zeros_like(cy))
        splits = inference.split_by_class(error_dataset)
        pivot = choose_pivot(splits, 'legacy')
        pivot_dataset, pivot_weights, _ = splits[pivot]
        torch.manual_seed(derived_seed(cfg['seed'], 'dht-attribute', client))
        classifier = torch.nn.Linear(512, 2).to('cuda')
        lr_loader = iter(InfiniteDataLoader(pivot_dataset, weights=pivot_weights, batch_size=cfg['batch_size']))
        optimizer = torch.optim.SGD(classifier.parameters(), lr=cfg['learning_rate'],
                                    momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
        # Legacy 10 means 11 actual optimization steps.
        inference.train_left_right(lr_loader, classifier, optimizer, 10, 'cuda', verbose=0)
        if any(not torch.isfinite(p).all() for p in classifier.parameters()):
            raise RuntimeError('Nonfinite attribute classifier')
        matrix = inference.estimate_interaction_matrix(2, 2, splits, pivot, classifier,
                                                      {'batch_size': cfg['batch_size']}, 'cuda', verbose=0)
        if not torch.equal(matrix.sum(1), torch.bincount(cy, minlength=2)):
            raise ValueError('Estimated interaction matrix does not preserve class counts')
        triplet = [float(f(matrix.numpy())) for f in (corr.SC, corr.AI, corr.CI)]
        if not np.isfinite(triplet).all() or (np.array(triplet) < 0).any():
            raise ValueError('Nonfinite or negative DHT triplet')
        pseudo_counts = {str(c): torch.bincount(error_labels[cy == c], minlength=2).tolist() for c in (0, 1)}
        records.append({'client_id': client, 'n_train': len(cy), 'pivot_class': int(pivot),
                        'correct_error_counts_by_class': pseudo_counts,
                        'pivot_has_both_pseudo_labels': all(n > 0 for n in pseudo_counts[str(int(pivot))]),
                        'estimated_matrix': matrix.tolist(), 'dht_SC_AI_CI': triplet})
        print(f'client {client:02d}: pivot={int(pivot)}, pseudo_counts={pseudo_counts}, N={matrix.tolist()}', flush=True)
    dht_seconds = time.perf_counter() - start
    (args.output / 'client_dht.json').write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    repo = Path(__file__).resolve().parents[1]
    original_sources = ['src/optimizers/matrix_inference.py', 'src/optimizers/dataloaders.py',
                        'src/baseline_validation.py', 'src/corr.py']
    report = {'status': 'PASS', 'stage': 'FedDiverse_CLIP_legacy_DHT_preparation',
              'complete': not args.smoke, 'smoke_only': args.smoke, 'clients_estimated': len(records),
              'seed': cfg['seed'], 'warmup_validation': warmup_validation,
              'warmup_reconstruction_seconds': warmup_seconds, 'dht_estimation_seconds': dht_seconds,
              'biased_steps_per_client_actual': 51, 'attribute_steps_per_client_actual': 11,
              'extra_estimator_optimizer_steps': len(records) * 62,
              'pivot_mode': 'legacy', 'gce_q': .3, 'pseudo_attribute': 'biased model correct/error, not named land/water',
              'degenerate_pivot_client_ids': [r['client_id'] for r in records if not r['pivot_has_both_pseudo_labels']],
              'dht_row_sums_SC_AI_CI': np.array([r['dht_SC_AI_CI'] for r in records]).sum(0).tolist(),
              'background_labels_read': False, 'test_evaluated': False,
              'warmup_sha256': digest(args.output / 'warmup.pt'),
              'client_dht_sha256': digest(args.output / 'client_dht.json'),
              'reference_dir': str(ref.resolve()), 'reference_summary_sha256': digest(ref / 'summary.json'),
              'reference_history_sha256': digest(ref / 'metrics.jsonl'),
              'initial_sha256': summary['initial_sha256'], 'config_sha256': summary['config_sha256'],
              'cache_meta_sha256': summary['cache_meta_sha256'],
              'source_protocol_sha256': summary['source_protocol_sha256'],
              'legacy_source_sha256': {p: digest(repo / p) for p in original_sources},
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=repo).strip()}
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    print('PASS: FedDiverse DHT smoke, 3 clients (not a complete selection input)' if args.smoke else
          'PASS: FedDiverse DHT prepared for all 30 clients; selection/training pending')


if __name__ == '__main__':
    main()
