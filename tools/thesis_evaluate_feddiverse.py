"""Verify FedDiverse provenance and evaluate only the validation-selected checkpoint."""
from pathlib import Path

from thesis_evaluate_fedavg import main as evaluate_checkpoint
from thesis_train_fedavg import digest
from thesis_train_feddiverse import read_json, validate_schedule


def audit_feddiverse(run, cfg, summary, schedule):
    if (cfg['rounds'] != 200 or cfg['num_clients'] != 30 or cfg['clients_per_round'] != 9
            or cfg['first_round_all_clients'] is not True
            or summary['common_warmup_tensor_match'] is not True
            or summary['fallback_used'] is not False or summary['background_labels_read'] is not False):
        raise ValueError('Unsupported or unverified FedDiverse training protocol')
    for filename, field in [('selection_summary.json', 'selection_summary_sha256'),
                            ('dht_summary.json', 'dht_summary_sha256'),
                            ('metrics.jsonl', 'metrics_history_sha256')]:
        if digest(run / filename) != summary[field]:
            raise ValueError(f'FedDiverse provenance hash mismatch: {filename}')
    selection = read_json(run / 'selection_summary.json')
    prep = read_json(run / 'dht_summary.json')
    if (selection['status'] != 'PASS' or selection['complete'] is not True
            or selection['method'] != 'FedDiverse_CLIP_legacy'
            or selection['selector'] != 'original_select_noreplacement'
            or selection['rounds_checked'] != 199 or selection['failed_rounds']
            or selection['fallback_used'] is not False or selection['seed'] != cfg['seed']
            or prep['status'] != 'PASS' or prep['complete'] is not True
            or prep['smoke_only'] is not False or prep['clients_estimated'] != 30
            or prep['seed'] != cfg['seed'] or summary['seed'] != cfg['seed']):
        raise ValueError('Incomplete or mismatched DHT/selection audit')
    for field in ('reference_summary_sha256', 'initial_sha256', 'config_sha256', 'warmup_sha256'):
        if not summary[field] == selection[field] == prep[field]:
            raise ValueError(f'FedDiverse source chain mismatch: {field}')
    if (selection['dht_summary_sha256'] != summary['dht_summary_sha256']
            or selection['schedule_sha256'] != summary['schedule_sha256']
            or digest(run / 'schedule.json') != selection['schedule_sha256']
            or selection['client_dht_sha256'] != prep['client_dht_sha256']):
        raise ValueError('Schedule/DHT does not match the passing selection audit')
    for field in ('cache_meta_sha256', 'source_protocol_sha256', 'extra_estimator_optimizer_steps'):
        if summary[field] != prep[field]:
            raise ValueError(f'DHT/training mismatch: {field}')
    if not summary['degenerate_pivot_client_ids'] == prep['degenerate_pivot_client_ids'] == selection['degenerate_pivot_client_ids']:
        raise ValueError('DHT diagnostics differ across stages')
    validate_schedule(schedule, cfg)
    counts = {str(c): sum(c in entry['clients'] for entry in schedule) for c in range(30)}
    if counts != selection['client_participation_counts_including_warmup']:
        raise ValueError('Executed participation counts differ from selection audit')
    participations = sum(counts.values())
    if (summary['local_optimizer_steps'] != participations * cfg['local_steps']
            or summary['total_algorithm_optimizer_steps'] != summary['local_optimizer_steps'] + prep['extra_estimator_optimizer_steps']
            or summary['uplink_payload_bytes'] != participations * summary['model_payload_bytes']
            or summary['downlink_payload_bytes'] != participations * summary['model_payload_bytes']
            or summary['dht_triplet_uplink_payload_bytes_fp64'] != 30 * 3 * 8):
        raise ValueError('Training budget/communication accounting mismatch')
    print('PASS: frozen FedDiverse selection, DHT provenance and training budget verified.', flush=True)
    fields = ('initial_sha256', 'config_sha256', 'schedule_sha256', 'selection_summary_sha256',
              'dht_summary_sha256', 'warmup_sha256', 'reference_summary_sha256',
              'common_warmup_tensor_match', 'fallback_used', 'degenerate_pivot_client_ids',
              'local_optimizer_steps', 'extra_estimator_optimizer_steps', 'total_algorithm_optimizer_steps',
              'dht_triplet_uplink_payload_bytes_fp64', 'dht_estimation_seconds_reported',
              'preparation_warmup_reconstruction_seconds_reported', 'communication_definition', 'cost_note')
    return {**{field: summary[field] for field in fields},
            'evaluation_entrypoint_sha256': digest(Path(__file__)),
            'client_participation_counts_including_warmup': counts}


if __name__ == '__main__':
    evaluate_checkpoint(expected_method='FedDiverse_CLIP_legacy', schedule_auditor=audit_feddiverse)
