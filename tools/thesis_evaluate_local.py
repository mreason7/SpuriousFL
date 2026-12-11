"""Audit and evaluate all 30 independently selected Local Only checkpoints."""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
from pathlib import Path

from thesis_train_fedavg import build_model, digest, evaluate, load_split, make_schedule
from thesis_train_local import client_rounds
from thesis_evaluate_fedavg import group_metrics


def audit_client(record, history, rounds, local_steps):
    if (record['source_rounds'] != rounds or record['blocks'] != len(rounds)
            or record['local_optimizer_steps'] != len(rounds) * local_steps):
        raise ValueError('Client training budget differs from reference schedule')
    if [r['block'] for r in history] != list(range(len(rounds) + 1)):
        raise ValueError('Missing or reordered local update blocks')
    if [r['source_round'] for r in history] != [0] + rounds:
        raise ValueError('Local history source-round mismatch')
    best_block, best_score = 0, -1.
    for row in history:
        score, recalls = row['validation']['balanced_acc'], row['validation']['class_recalls']
        if (len(recalls) != 2 or not all(math.isfinite(x) and 0 <= x <= 1 for x in recalls)
                or not math.isclose(score, sum(recalls) / 2, abs_tol=1e-12)):
            raise ValueError('Invalid local validation score')
        if score > best_score:
            best_block, best_score = row['block'], score
        if row['best_block'] != best_block:
            raise ValueError('Local running best violates earliest-tie selection rule')
    if (record['best_block'] != best_block
            or record['best_source_round'] != history[best_block]['source_round']
            or record['best_validation'] != history[best_block]['validation']):
        raise ValueError('Saved Local Only model is not the earliest validation maximum')


def aggregate_clients(records):
    if sorted(r['client_id'] for r in records) != list(range(30)):
        raise ValueError('Must evaluate each of the 30 clients exactly once')
    def stats(values):
        return {'mean': statistics.mean(values), 'std_across_clients_population': statistics.pstdev(values),
                'min': min(values), 'max': max(values)}
    result = {metric: stats([r['test'][metric] for r in records])
              for metric in ('avg_acc', 'balanced_acc', 'wga')}
    result['group_accuracy'] = {g: stats([r['test']['groups'][g]['accuracy'] for r in records])
                                for g in ('y0_p0', 'y0_p1', 'y1_p0', 'y1_p1')}
    result['min_of_mean_group_accuracy_diagnostic_only'] = min(
        g['mean'] for g in result['group_accuracy'].values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--cache-dir', type=Path, required=True)
    parser.add_argument('--manifest-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Output exists: {args.output}')
    run, cache, manifest = args.run_dir, args.cache_dir, args.manifest_dir
    def read_json(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))
    summary, cfg = read_json(run / 'summary.json'), read_json(run / 'config.json')
    schedule, clients = read_json(run / 'schedule.json'), read_json(run / 'clients.json')
    meta, protocol = read_json(cache / 'cache_meta.json'), read_json(manifest / 'protocol.json')
    if (summary['status'] != 'PASS' or summary['method'] != 'Local_Only_compute_matched'
            or summary['smoke_only'] is not False or summary['formal_training_completed'] is not True
            or summary['clients_completed'] != 30 or summary['test_evaluated'] is not False
            or summary['reference_schedule_rounds_used'] != cfg['rounds']):
        raise ValueError('Expected completed formal Local Only training for all clients')
    for filename, field in [('config.json', 'config_sha256'), ('schedule.json', 'schedule_sha256'),
                            ('initial.pt', 'initial_sha256'), ('clients.json', 'clients_sha256')]:
        if digest(run / filename) != summary[field]:
            raise ValueError(f'Training artifact hash mismatch: {filename}')
    if (cfg['protocol'] != 'thesis-baseline-v1' or cfg['num_clients'] != 30
            or cfg['selection_metric'] != 'validation_class_balanced_accuracy'
            or not cfg['include_initial_model_in_selection'] or schedule != make_schedule(cfg)):
        raise ValueError('Unsupported or inconsistent selection protocol')
    if sorted(r['client_id'] for r in clients) != list(range(30)):
        raise ValueError('Missing or duplicate client records')
    if digest(cache / 'cache_meta.json') != summary['cache_meta_sha256']:
        raise ValueError('Feature cache differs from training')
    protocol_hash = digest(manifest / 'protocol.json')
    if (protocol_hash != summary['source_protocol_sha256'] or protocol_hash != meta['source_protocol_sha256']
            or meta['complete'] is not True or meta['smoke_only'] is not False):
        raise ValueError('Invalid membership protocol or incomplete cache')
    budgets = client_rounds(schedule, 30)
    if sum(len(v) * cfg['local_steps'] for v in budgets.values()) != summary['local_optimizer_steps']:
        raise ValueError('Local training step total mismatch')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for matching validation evaluation')
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = build_model(cfg['model']).to('cuda').eval().requires_grad_(False)
    val = load_split(cache, manifest, 'val', meta, protocol)
    states = {}
    for record in sorted(clients, key=lambda r: r['client_id']):
        client = record['client_id']; directory = run / f'client_{client:02d}'
        for filename, field in [('best.pt', 'best_sha256'), ('history.json', 'history_sha256')]:
            if digest(directory / filename) != record[field]:
                raise ValueError(f'Client {client} artifact hash mismatch: {filename}')
        audit_client(record, read_json(directory / 'history.json'), budgets[client], cfg['local_steps'])
        state = torch.load(directory / 'best.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(state)
        if evaluate(model, val, 'cuda') != record['best_validation']:
            raise ValueError(f'Client {client} validation score does not reproduce')
        states[client] = state
        print(f'audit client {client:02d}: checkpoint and validation selection verified', flush=True)
    scores = [r['best_validation']['balanced_acc'] for r in clients]
    if not math.isclose(statistics.mean(scores), summary['mean_best_validation_balanced_acc'], abs_tol=1e-12):
        raise ValueError('Aggregate validation score mismatch')
    # Read test features and attribute labels only after every checkpoint passes validation audit.
    for filename in ('test.csv', 'diagnostic_groups.csv'):
        if digest(manifest / filename) != protocol['files_sha256'][filename]:
            raise ValueError(f'Evaluation manifest mismatch: {filename}')
    if (digest(manifest / 'test.csv') != meta['source_manifest_sha256']['test.csv']
            or digest(cache / 'test.pt') != meta['splits']['test']['sha256']):
        raise ValueError('Test feature/manifest hash mismatch')
    with (manifest / 'test.csv').open(newline='', encoding='utf-8') as f:
        test_rows = list(csv.DictReader(f))
    with (manifest / 'diagnostic_groups.csv').open(newline='', encoding='utf-8') as f:
        group_rows = [r for r in csv.DictReader(f) if int(r['split']) == 2]
    by_id = {int(r['img_id']): r for r in group_rows}
    if len(by_id) != len(group_rows) or set(by_id) != {int(r['img_id']) for r in test_rows}:
        raise ValueError('Test diagnostic sample IDs mismatch')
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
    base_rows = []
    for row in test_rows:
        i, y = int(row['img_id']), int(row['y'])
        if int(by_id[i]['y']) != y:
            raise ValueError('Diagnostic label mismatch')
        base_rows.append({'img_id': i, 'y': y, 'place': int(by_id[i]['place'])})
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for record in sorted(clients, key=lambda r: r['client_id']):
        client = record['client_id']; model.load_state_dict(states[client])
        predictions = []
        with torch.inference_mode():
            for h in data['features'].split(512):
                logits = model(h.to('cuda'))
                if not torch.isfinite(logits).all():
                    raise RuntimeError('Nonfinite test predictions')
                predictions.extend(logits.argmax(1).cpu().tolist())
        rows = [dict(row, prediction=pred, correct=int(pred == row['y']))
                for row, pred in zip(base_rows, predictions)]
        metrics = group_metrics(rows)
        if {k: v['n'] for k, v in metrics['groups'].items()} != {
                'y0_p0': 2255, 'y0_p1': 2255, 'y1_p0': 642, 'y1_p1': 642}:
            raise ValueError('Unexpected test group counts')
        prediction_path = args.output / f'client_{client:02d}_predictions.csv'
        with prediction_path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        results.append({'client_id': client, 'selected_block': record['best_block'],
                        'selected_source_round': record['best_source_round'], 'test': metrics,
                        'best_sha256': record['best_sha256'], 'history_sha256': record['history_sha256'],
                        'predictions_sha256': digest(prediction_path)})
        print(f"test client {client:02d}: AvgAcc={metrics['avg_acc'] * 100:.2f}%, WGA={metrics['wga'] * 100:.2f}%", flush=True)
    aggregate = aggregate_clients(results)
    def write_json(path, value):
        path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    write_json(args.output / 'client_test_results.json', results)
    report = {'status': 'PASS', 'method': summary['method'], 'seed': summary['seed'],
              'clients_evaluated': 30, 'test_samples_per_model': 5794, 'single_seed_only': True,
              'aggregate': aggregate,
              'aggregation_definition': 'unweighted mean across all 30 client models; WGA computed per model before averaging',
              'std_definition': 'population standard deviation across clients, not across random seeds',
              'selection_rule': 'independent earliest validation maximum for each client; no test selection',
              'training_git_commit': summary['git_commit'],
              'evaluation_git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                       cwd=Path(__file__).resolve().parents[1]).strip(),
              'evaluation_script_sha256': digest(Path(__file__)),
              'training_summary_sha256': digest(run / 'summary.json'),
              'clients_sha256': summary['clients_sha256'],
              'client_test_results_sha256': digest(args.output / 'client_test_results.json'),
              'cache_meta_sha256': summary['cache_meta_sha256'],
              'diagnostic_groups_sha256': digest(manifest / 'diagnostic_groups.csv'),
              'initial_sha256': summary['initial_sha256'], 'config_sha256': summary['config_sha256'],
              'schedule_sha256': summary['schedule_sha256'],
              'training_validation_checkpoint_wall_seconds': summary['training_validation_checkpoint_wall_seconds'],
              'uplink_training_payload_bytes': summary['uplink_training_payload_bytes'],
              'downlink_training_payload_bytes': summary['downlink_training_payload_bytes']}
    write_json(args.output / 'test_results.json', report)
    print(json.dumps(report, indent=2))
    print(f"Local Only mean AvgAcc={aggregate['avg_acc']['mean'] * 100:.2f}%, "
          f"mean WGA={aggregate['wga']['mean'] * 100:.2f}%")
    print('PASS: all 30 Local Only models evaluated; no client excluded')


if __name__ == '__main__':
    main()
