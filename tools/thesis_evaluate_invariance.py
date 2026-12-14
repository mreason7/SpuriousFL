"""Audit the paired invariance run before scoring its validation-selected checkpoint."""
import json
import math
from pathlib import Path

from thesis_evaluate_fedavg import audit_history, main as evaluate_checkpoint
from thesis_train_fedavg import digest, make_schedule


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def audit_invariance(run, cfg, summary, schedule, ref):
    reference = read_json(ref / 'summary.json')
    if (reference['status'] != 'PASS' or reference['method'] != 'FedAvg_random'
            or reference['formal_result'] is not True or reference['smoke_only'] is not False
            or reference['rounds_completed'] != 200 or cfg['rounds'] != 200
            or cfg['num_clients'] != 30 or cfg['clients_per_round'] != 9
            or cfg['first_round_all_clients'] is not True or cfg['local_steps'] != 5
            or cfg['batch_size'] != 32 or summary['seed'] != cfg['seed']):
        raise ValueError('Expected a paired 200-round FedAvg reference')
    for name, field in [('summary.json', 'reference_summary_sha256'),
                        ('metrics.jsonl', 'reference_history_sha256')]:
        if digest(ref / name) != summary[field]:
            raise ValueError(f'FedAvg source changed: {name}')
    for name, field in [('config.json', 'config_sha256'), ('initial.pt', 'initial_sha256'),
                        ('schedule.json', 'schedule_sha256')]:
        if not digest(ref / name) == reference[field] == summary[field]:
            raise ValueError(f'Unpaired FedAvg artifact: {name}')
    if schedule != make_schedule(cfg):
        raise ValueError('Expected the frozen random schedule')
    for field in ('cache_meta_sha256', 'source_protocol_sha256', 'local_optimizer_steps',
                  'trainable_parameters', 'model_payload_bytes', 'uplink_payload_bytes',
                  'downlink_payload_bytes'):
        if summary[field] != reference[field]:
            raise ValueError(f'FedAvg pairing mismatch: {field}')
    if any(summary[k] is not False for k in ('background_labels_read', 'alignment_diagnostics_read',
                                             'inference_uses_labels_or_subspaces')):
        raise ValueError('Unexpected training or inference inputs')
    for name, field in [('method_config.json', 'method_config_sha256'),
                        ('subspace_summary.json', 'subspace_summary_sha256'),
                        ('subspaces.pt', 'subspaces_sha256'), ('metrics.jsonl', 'metrics_history_sha256')]:
        if digest(run / name) != summary[field]:
            raise ValueError(f'Invariance artifact changed: {name}')
    method = read_json(run / 'method_config.json')
    prep = read_json(run / 'subspace_summary.json')
    if (method != summary['method_config'] or method['protocol'] != 'thesis-invariance-v1'
            or method['lambda_invariance'] != 1.0 or method['lambda_head_regularization'] != 0.
            or method['normalization_epsilon'] != 1e-8
            or method['subspace_protocol'] != 'thesis-class-subspace-equal-rank1-v1'
            or prep['protocol'] != method['subspace_protocol'] or prep['seed'] != cfg['seed']
            or prep['complete'] is not True or prep['status'] != 'PASS'
            or prep['requested_rank_per_class'] != 1 or prep['min_class_samples_per_client'] != 5
            or any(prep[k] is not False for k in ('background_labels_read', 'validation_data_read', 'test_data_read'))):
        raise ValueError('Unexpected method or subspace preparation')
    for field in ('subspaces_sha256', 'cache_meta_sha256', 'source_protocol_sha256',
                  'statistics_upload_bytes_fp64_plus_int64_counts'):
        if prep[field] != summary[field]:
            raise ValueError(f'Inconsistent subspace provenance: {field}')
    valid = sorted(int(k) for k in prep['valid_classes'])
    if (not valid or valid != summary['valid_subspace_classes']
            or summary['basis_downlink_bytes_fp32_all_30_clients'] != len(valid) * 512 * 4 * 30):
        raise ValueError('Subspace coverage or broadcast payload mismatch')
    history = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    ref_history = [json.loads(line) for line in (ref / 'metrics.jsonl').read_text().splitlines()]
    audit_history(ref_history, schedule, reference)
    if history[0]['validation'] != ref_history[0]['validation']:
        raise ValueError('Initial validation differs from reference')
    projected = 0
    for row in history[1:]:
        ce, inv = row['mean_ce'], row['mean_invariance']
        if (not all(math.isfinite(x) and x >= 0 for x in (ce, inv))
                or not math.isclose(ce + inv, row['mean_local_step_loss'], rel_tol=1e-6, abs_tol=1e-8)):
            raise ValueError('Recorded loss inconsistent with the fixed objective')
        n = row['invariance_valid_samples']
        maximum = len(row['clients']) * cfg['local_steps'] * cfg['batch_size']
        if type(n) is not int or not 0 <= n <= maximum or (valid == [0, 1] and n != maximum):
            raise ValueError('Unexpected projected-branch coverage')
        projected += n
    if projected != summary['projected_branch_samples'] or projected == 0:
        raise ValueError('Projection sample count mismatch')
    print('PASS: paired FedAvg initialization, schedule, subspace and invariance budget verified', flush=True)
    fields = ('reference_summary_sha256', 'reference_history_sha256', 'config_sha256',
              'initial_sha256', 'schedule_sha256', 'method_config', 'method_config_sha256',
              'subspace_summary_sha256', 'subspaces_sha256', 'valid_subspace_classes',
              'local_optimizer_steps', 'projected_branch_samples', 'communication_definition',
              'statistics_upload_bytes_fp64_plus_int64_counts', 'basis_downlink_bytes_fp32_all_30_clients',
              'projection_precompute_seconds', 'subspace_estimation_seconds_reported',
              'zero_weight_audit_seconds', 'zero_weight_audit_optimizer_steps')
    return {**{k: summary[k] for k in fields}, 'evaluation_entrypoint_sha256': digest(Path(__file__))}


if __name__ == '__main__':
    evaluate_checkpoint(expected_method='FedAvg_random_invariance', schedule_auditor=audit_invariance)
