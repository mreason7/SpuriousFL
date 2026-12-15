"""Audit validation-only model selection, then evaluate the fixed best checkpoint."""
import argparse
import csv
import json
import math
import os
import subprocess
from pathlib import Path

from thesis_train_fedavg import build_model, digest, evaluate, load_split, make_schedule


def group_metrics(rows):
    if not rows or len({r['img_id'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicated evaluation samples')
    groups = {}
    for y in (0, 1):
        for p in (0, 1):
            selected = [r for r in rows if (r['y'], r['place']) == (y, p)]
            if not selected:
                raise ValueError('Missing evaluation group')
            correct = sum(r['prediction'] == y for r in selected)
            groups[f'y{y}_p{p}'] = {'n': len(selected), 'correct': correct,
                                    'accuracy': correct / len(selected)}
    if sum(g['n'] for g in groups.values()) != len(rows):
        raise ValueError('Invalid group labels')
    if any(r['prediction'] not in (0, 1) for r in rows):
        raise ValueError('Invalid prediction label')
    recalls = []
    for y in (0, 1):
        g = [groups[f'y{y}_p{p}'] for p in (0, 1)]
        recalls.append(sum(x['correct'] for x in g) / sum(x['n'] for x in g))
    return {'n': len(rows), 'avg_acc': sum(g['correct'] for g in groups.values()) / len(rows),
            'balanced_acc': sum(recalls) / 2, 'class_recalls': recalls,
            'wga': min(g['accuracy'] for g in groups.values()), 'groups': groups}


def audit_history(history, schedule, summary):
    rounds = summary['rounds_completed']
    if [row['round'] for row in history] != list(range(rounds + 1)):
        raise ValueError('Missing, duplicated or reordered training rounds')
    earliest_best, best_score = 0, -1.0
    for row in history:
        score = row['validation']['balanced_acc']
        recalls = row['validation']['class_recalls']
        if (len(recalls) != 2 or not all(math.isfinite(x) and 0 <= x <= 1 for x in recalls)
                or not math.isclose(score, sum(recalls) / 2, abs_tol=1e-12)):
            raise ValueError('Invalid validation record')
        if score > best_score:
            best_score, earliest_best = score, row['round']
        if row['round']:
            if row['clients'] != schedule[row['round'] - 1]['clients']:
                raise ValueError('Executed client selection differs from saved schedule')
            if row['best_round'] != earliest_best:
                raise ValueError('Running best-round record violates earliest-tie rule')
    if earliest_best != summary['best_round']:
        raise ValueError('Selected checkpoint is not the earliest validation maximum')
    if history[earliest_best]['validation'] != summary['best_validation']:
        raise ValueError('Selected validation score differs from training summary')


def main(expected_method='FedAvg_random', schedule_auditor=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--manifest-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    if expected_method == 'FedAvg_random_invariance':
        parser.add_argument('--reference-dir', type=Path, required=True)
    args = parser.parse_args()
    return evaluate_run(args, expected_method, schedule_auditor)


def evaluate_run(args, expected_method, schedule_auditor, *, comparison=None, device='cuda'):
    if args.output.exists():
        raise FileExistsError(f'Output exists: {args.output}')
    run, cache, manifest = args.run_dir, args.cache_dir, args.manifest_dir
    def read_json(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))
    summary = read_json(run / 'summary.json')
    cfg = read_json(run / 'config.json')
    meta = read_json(cache / 'cache_meta.json')
    protocol = read_json(manifest / 'protocol.json')
    if (summary['status'] != 'PASS' or summary['smoke_only'] is not False
            or summary['formal_result'] is not True or summary['method'] != expected_method
            or summary['test_evaluated'] is not False):
        raise ValueError(f'Expected a completed formal {expected_method} training run')
    if summary['rounds_completed'] != cfg['rounds'] or cfg['protocol'] != 'thesis-baseline-v1':
        raise ValueError('Incomplete or unsupported training protocol')
    if cfg['selection_metric'] != 'validation_class_balanced_accuracy' or not cfg['include_initial_model_in_selection']:
        raise ValueError('Unsupported model selection rule')
    for filename, field in [('config.json', 'config_sha256'), ('schedule.json', 'schedule_sha256'),
                            ('initial.pt', 'initial_sha256'), ('best.pt', 'best_sha256')]:
        if digest(run / filename) != summary[field]:
            raise ValueError(f'Training artifact hash mismatch: {filename}')
    if digest(cache / 'cache_meta.json') != summary['cache_meta_sha256']:
        raise ValueError('Feature cache differs from training')
    if (digest(manifest / 'protocol.json') != summary['source_protocol_sha256']
            or digest(manifest / 'protocol.json') != meta['source_protocol_sha256']):
        raise ValueError('Manifest protocol differs from training/cache')
    if meta['complete'] is not True or meta['smoke_only'] is not False:
        raise ValueError('Incomplete feature cache')
    schedule = read_json(run / 'schedule.json')
    extra_report = {}
    if expected_method == 'FedAvg_random':
        if schedule != make_schedule(cfg):
            raise ValueError('Saved schedule differs from the frozen selection algorithm')
    elif expected_method == 'FedAvg_random_invariance' and schedule_auditor is not None:
        extra_report = schedule_auditor(run, cfg, summary, schedule, args.reference_dir)
    elif expected_method in ('FedDiverse_CLIP_legacy', 'FedAvg_random_invariance_head',
                            'FedAvg_random_head_only') and schedule_auditor is not None:
        extra_report = schedule_auditor(run, cfg, summary, schedule)
    else:
        raise ValueError('Unsupported method or missing schedule auditor')
    history = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    audit_history(history, schedule, summary)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA required to reproduce training validation evaluation')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = build_model(cfg['model']).to(device)
    model.load_state_dict(torch.load(run / 'best.pt', map_location='cpu', weights_only=True))
    model.eval().requires_grad_(False)
    val = load_split(cache, manifest, 'val', meta, protocol)
    val_score = evaluate(model, val, device)
    if val_score != summary['best_validation']:
        raise ValueError('Checkpoint does not reproduce its recorded validation scores')
    print(f"PASS: selected round {summary['best_round']} is the earliest validation maximum; checkpoint verified.", flush=True)
    # Only after the checkpoint and its validation score are fixed do we read test data.
    for filename in ('test.csv', 'diagnostic_groups.csv'):
        if digest(manifest / filename) != protocol['files_sha256'][filename]:
            raise ValueError(f'Evaluation manifest hash mismatch: {filename}')
    if digest(manifest / 'test.csv') != meta['source_manifest_sha256']['test.csv']:
        raise ValueError('Test manifest and cache differ')
    if digest(cache / 'test.pt') != meta['splits']['test']['sha256']:
        raise ValueError('Test feature hash mismatch')
    with (manifest / 'test.csv').open(newline='', encoding='utf-8') as f:
        test_rows = list(csv.DictReader(f))
    with (manifest / 'diagnostic_groups.csv').open(newline='', encoding='utf-8') as f:
        group_rows = [r for r in csv.DictReader(f) if int(r['split']) == 2]
    by_id = {int(r['img_id']): r for r in group_rows}
    if len(by_id) != len(group_rows) or set(by_id) != {int(r['img_id']) for r in test_rows}:
        raise ValueError('Diagnostic test IDs do not exactly match the test set')
    data = torch.load(cache / 'test.pt', map_location='cpu', weights_only=True)
    if set(data) != {'features', 'img_id', 'y', 'client_id'}:
        raise ValueError('Unexpected test cache fields')
    for key in ('img_id', 'y', 'client_id'):
        expected = torch.tensor([int(r[key]) if r[key] else -1 for r in test_rows])
        if data[key].dtype != torch.int64 or not torch.equal(data[key], expected):
            raise ValueError(f'Test {key} alignment mismatch')
    if (data['features'].shape != (5794, 512) or data['features'].dtype != torch.float32
            or not torch.isfinite(data['features']).all() or not (data['client_id'] == -1).all()):
        raise ValueError('Invalid test tensors')
    predictions = []
    with torch.inference_mode():
        for h in data['features'].split(512):
            logits = model(h.to(device))
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite test predictions')
            predictions.extend(logits.argmax(1).cpu().tolist())
    results = []
    for row, pred in zip(test_rows, predictions):
        i, y = int(row['img_id']), int(row['y'])
        group = by_id[i]
        if int(group['y']) != y:
            raise ValueError('Diagnostic class label mismatch')
        results.append({'img_id': i, 'y': y, 'place': int(group['place']),
                        'prediction': pred, 'correct': int(pred == y)})
    metrics = group_metrics(results)
    if {k: g['n'] for k, g in metrics['groups'].items()} != {
            'y0_p0': 2255, 'y0_p1': 2255, 'y1_p0': 642, 'y1_p1': 642}:
        raise ValueError('Unexpected WaterBirds test group counts')
    report = {'status': 'PASS', 'method': summary['method'], 'seed': cfg['seed'],
              'selected_round': summary['best_round'], 'validation_reproduced': val_score,
              'test': metrics, 'single_seed_only': True,
              'group_definition': 'y=bird class, place=background; 0=land, 1=water',
              'selection_rule': 'earliest maximum validation class-balanced accuracy; no test selection',
              'run_dir': str(run.resolve()), 'best_sha256': summary['best_sha256'],
              'training_git_commit': summary['git_commit'],
              'evaluation_git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                       cwd=Path(__file__).resolve().parents[1]).strip(),
              'evaluation_script_sha256': digest(Path(__file__)),
              'training_summary_sha256': digest(run / 'summary.json'),
              'metrics_history_sha256': digest(run / 'metrics.jsonl'),
              'cache_meta_sha256': summary['cache_meta_sha256'],
              'diagnostic_groups_sha256': digest(manifest / 'diagnostic_groups.csv'),
              'training_validation_checkpoint_wall_seconds': summary['training_validation_checkpoint_wall_seconds'],
              'uplink_payload_bytes': summary['uplink_payload_bytes'],
              'downlink_payload_bytes': summary['downlink_payload_bytes']}
    if report.keys() & extra_report.keys():
        raise ValueError('Method-specific report cannot overwrite shared evaluation fields')
    report.update(extra_report)
    if comparison is not None:
        report['paired_test'] = comparison(results, report)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader(); writer.writerows(results)
    report['predictions_sha256'] = digest(args.output / 'predictions.csv')
    (args.output / 'test_results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f"Test AvgAcc={metrics['avg_acc'] * 100:.2f}%, WGA={metrics['wga'] * 100:.2f}%")
    print('PASS: fixed-checkpoint test evaluation complete')


if __name__ == '__main__':
    main()
