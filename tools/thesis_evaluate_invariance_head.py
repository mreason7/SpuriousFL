"""Audit paired head training, evaluate only best.pt and compare archived predictions."""
import argparse
import json
import math
from pathlib import Path

from thesis_evaluate_fedavg import audit_history, evaluate_run
from thesis_run_paired import BASE, REPS, ROOT, SEEDS, compare, predictions, read
from thesis_train_fedavg import digest, make_schedule

METHOD = 'FedAvg_random_invariance_head'


def history(folder):
    return [json.loads(s) for s in (folder / 'metrics.jsonl').read_text().splitlines()]


def references(seed):
    if seed == 42:
        return BASE / 'invariance_seed42_v1', BASE / 'fedavg_seed42_v1'
    folder = REPS / f'seed{seed}'
    return folder / 'invariance', folder / 'fedavg'


def audit_head(run, cfg, summary, schedule):
    seed = cfg['seed']
    inv, avg = references(seed)
    original = read(inv / 'summary.json')
    sources = summary['reference_sha256']
    if (seed not in SEEDS or seed != summary['seed']
            or cfg != dict(read(ROOT / 'conf/thesis_baseline_v1.json'), seed=seed)
            or schedule != make_schedule(cfg) or cfg['rounds'] != 200
            or original['method'] != 'FedAvg_random_invariance' or original['seed'] != seed
            or original['status'] != 'PASS' or original['formal_result'] is not True
            or digest(inv / 'summary.json') != sources['inv_summary']
            or digest(avg / 'summary.json') != sources['fedavg_summary']
            or digest(inv / 'metrics.jsonl') != summary['reference_history_sha256']
            or original['metrics_history_sha256'] != summary['reference_history_sha256']):
        raise ValueError('Head/reference pairing or frozen configuration changed')
    for name, key in [('metrics.jsonl', 'metrics_history'), ('control_prefix.json', 'control_prefix'),
                      ('method_config.json', 'method_config'), ('subspaces.pt', 'subspaces'),
                      ('subspace_summary.json', 'subspace_summary')]:
        if digest(run / name) != summary[key + '_sha256']:
            raise ValueError(f'Changed head artifact: {name}')
    for key in ('config_sha256', 'initial_sha256', 'schedule_sha256', 'subspaces_sha256',
                'subspace_summary_sha256', 'valid_subspace_classes', 'cache_meta_sha256',
                'source_protocol_sha256', 'trainable_parameters', 'model_payload_bytes',
                'uplink_payload_bytes', 'downlink_payload_bytes', 'local_optimizer_steps',
                'statistics_upload_bytes_fp64_plus_int64_counts', 'basis_downlink_bytes_fp32_all_30_clients'):
        if summary[key] != original[key]:
            raise ValueError(f'Unpaired {key}')
    method = read(run / 'method_config.json')
    expected = dict(read(ROOT / 'conf/thesis_invariance_v1.json'), protocol='thesis-invariance-head-v1',
                    lambda_head_regularization=1., head_regularizer='mean class-wise squared cosine of '
                    'head row with detached within-minibatch mean residual z - z_perp')
    if (method != expected or method != summary['method_config']
            or summary['valid_subspace_classes'] != [0, 1] or summary['local_optimizer_steps'] != 9105
            or summary['control_replay_steps'] != 330 or summary['reference_best_round'] != original['best_round']
            or summary['reference_best_validation'] != original['best_validation']
            or any(summary[key] is not False for key in ('background_labels_read',
                   'alignment_diagnostics_read', 'inference_uses_labels_or_subspaces'))):
        raise ValueError('Invalid head objective, reference or training budget')
    old, new = history(inv), history(run)
    audit_history(old, schedule, original)
    audit_history(new, schedule, summary)
    control = read(run / 'control_prefix.json')
    if len(control) != 5 or old[0]['validation'] != new[0]['validation']:
        raise ValueError('Unpaired initialization or control length')
    for i, row in enumerate(control, 1):
        if (row['round'] != i or row['clients'] != old[i]['clients']
                or row['validation'] != old[i]['validation'] or any(
                    not math.isclose(row['losses'][k], old[i][field], rel_tol=1e-5, abs_tol=1e-7)
                    for k, field in [('ce', 'mean_ce'), ('inv', 'mean_invariance')])):
            raise ValueError(f'Invalid reference replay at round {i}')
    for row in new[1:]:
        loss = row['losses']
        if (not all(math.isfinite(v) and v >= 0 for v in loss.values()) or loss['head'] > 1.00001
                or not math.isclose(loss['ce'] + loss['inv'] + loss['head'], loss['total'],
                                    rel_tol=1e-6, abs_tol=1e-7)):
            raise ValueError('Inconsistent training losses')
    print('PASS: head objective, 5 control rounds and paired 200-round schedule verified', flush=True)
    fields = ('config_sha256', 'schedule_sha256', 'initial_sha256', 'subspaces_sha256',
              'method_config', 'method_config_sha256', 'local_optimizer_steps', 'control_replay_steps',
              'statistics_upload_bytes_fp64_plus_int64_counts', 'basis_downlink_bytes_fp32_all_30_clients')
    return {**{k: summary[k] for k in fields}, 'evaluation_entrypoint_sha256': digest(Path(__file__))}


def paired_test(rows, report):
    current = {row['img_id']: row for row in rows}
    result = {}
    for name, folder in zip(('invariance', 'fedavg'), references(report['seed'])):
        test_dir = folder.with_name(folder.name + '_test')
        prior = read(test_dir / 'test_results.json')
        train = read(folder / 'summary.json')
        if (prior['status'] != 'PASS' or prior['seed'] != report['seed']
                or prior['method'] != {'invariance': 'FedAvg_random_invariance',
                                      'fedavg': 'FedAvg_random'}[name]
                or prior['training_summary_sha256'] != digest(folder / 'summary.json')
                or prior['best_sha256'] != train['best_sha256'] or prior['selected_round'] != train['best_round']
                or prior['cache_meta_sha256'] != report['cache_meta_sha256']
                or prior['diagnostic_groups_sha256'] != report['diagnostic_groups_sha256']):
            raise ValueError(f'Mismatched archived evaluation: {name}')
        baseline = predictions(test_dir / 'predictions.csv', prior)
        flips = compare(baseline, current)
        a, b = prior['test'], report['test']
        for group, changes in flips.items():
            if (b['groups'][group]['correct'] - a['groups'][group]['correct']
                    != changes['wrong_to_right'] - changes['right_to_wrong']):
                raise ValueError(f'Inconsistent paired predictions: {group}')
        result[name] = {'reference_round': prior['selected_round'],
                        'reference_predictions_sha256': prior['predictions_sha256'],
                        'delta_pp': {k: 100 * (b[k] - a[k]) for k in ('avg_acc', 'balanced_acc', 'wga')},
                        'flips': flips}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    args.run_dir = args.run_dir or BASE / f'invariance_head_seed{args.seed}_v1'
    args.output = args.output or args.run_dir.with_name(args.run_dir.name + '_test')
    if read(args.run_dir / 'config.json')['seed'] != args.seed:
        raise ValueError('Requested seed differs from training')
    if args.seed == 42:
        args.cache_dir, args.manifest_dir = BASE / 'clip_features_seed42', BASE / 'waterbirds_seed42'
    else:
        folder = REPS / f'seed{args.seed}'
        args.cache_dir, args.manifest_dir = folder / 'cache', folder / 'manifest'
    evaluate_run(args, METHOD, audit_head, comparison=paired_test)


if __name__ == '__main__':
    main()
