"""Train the CLIP FedDiverse adaptation using the audited legacy client schedule."""
import argparse
import copy
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from thesis_train_fedavg import aggregate, build_model, derived_seed, digest, evaluate, load_split, snapshot
from thesis_train_local import train_block
from thesis_check_feddiverse_selection import validate_selection
from thesis_evaluate_fedavg import audit_history


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def validate_schedule(schedule, cfg):
    if len(schedule) != cfg['rounds']:
        raise ValueError('Incomplete selection schedule')
    for rnd, entry in enumerate(schedule, 1):
        if type(entry['round']) is not int or entry['round'] != rnd:
            raise ValueError('Missing or reordered selection round')
        selected = validate_selection(entry['clients'], 30 if rnd == 1 else 9, 30)
        if selected != sorted(selected):
            raise ValueError('Aggregation must use sorted client IDs')
        if rnd == 1:
            if selected != list(range(30)):
                raise ValueError('Common first round must contain all clients')
        else:
            raw = validate_selection(entry['raw_selection_order'], 9, 30)
            if sorted(raw) != selected:
                raise ValueError('Raw selection order differs from executed clients')
            if entry['selection_seed'] != derived_seed(cfg['seed'], 'feddiverse-selection', rnd) % (2**32):
                raise ValueError('Selection RNG seed mismatch')


def self_test():
    cfg = {'seed': 42, 'rounds': 200}
    schedule = [{'round': 1, 'clients': list(range(30))}]
    for rnd in range(2, 201):
        schedule.append({'round': rnd, 'clients': list(range(9)),
                         'raw_selection_order': list(reversed(range(9))),
                         'selection_seed': derived_seed(42, 'feddiverse-selection', rnd) % (2**32)})
    validate_schedule(schedule, cfg)
    mutations = [lambda s: s.pop(), lambda s: s[1].update(round=3),
                 lambda s: s[1]['clients'].__setitem__(0, 1),
                 lambda s: s[1]['clients'].__setitem__(0, True),
                 lambda s: s[1]['clients'].__setitem__(0, -1),
                 lambda s: s[1]['raw_selection_order'].__setitem__(0, 29),
                 lambda s: s[1].update(selection_seed=0)]
    for mutation in mutations:
        bad = copy.deepcopy(schedule); mutation(bad)
        try:
            validate_schedule(bad, cfg)
        except ValueError:
            continue
        raise AssertionError('Corrupted schedule was accepted')
    scores = [{'balanced_acc': x, 'class_recalls': [x, x]} for x in (.5, .7, .7)]
    history = [{'round': 0, 'validation': scores[0]}]
    history += [{'round': r, 'validation': scores[r], 'clients': schedule[r - 1]['clients'],
                 'best_round': 1} for r in (1, 2)]
    summary = {'rounds_completed': 2, 'best_round': 1, 'best_validation': scores[1]}
    audit_history(history, schedule, summary)
    try:
        audit_history(history, schedule, dict(summary, best_round=2))
    except ValueError:
        pass
    else:
        raise AssertionError('Late tie checkpoint accepted')
    print('PASS: schedule corruption rejected; earliest validation tie enforced', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference-dir', 'dht-dir', 'selection-dir', 'cache-dir', 'manifest-dir', 'output'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if not all((args.reference_dir, args.dht_dir, args.selection_dir, args.cache_dir, args.manifest_dir, args.output)):
        parser.error('reference-dir, dht-dir, selection-dir, cache-dir, manifest-dir and output are required')
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}')
    ref, dht, selection = args.reference_dir, args.dht_dir, args.selection_dir
    cache, manifest = args.cache_dir, args.manifest_dir
    repo = Path(__file__).resolve().parents[1]
    reference, cfg = read_json(ref / 'summary.json'), read_json(ref / 'config.json')
    prep, audit = read_json(dht / 'summary.json'), read_json(selection / 'summary.json')
    schedule = read_json(selection / 'schedule.json')
    meta, protocol = read_json(cache / 'cache_meta.json'), read_json(manifest / 'protocol.json')
    if (reference['status'] != 'PASS' or reference['method'] != 'FedAvg_random'
            or reference['smoke_only'] is not False or reference['formal_result'] is not True
            or reference['rounds_completed'] != 200 or cfg['rounds'] != 200
            or cfg['num_clients'] != 30 or cfg['clients_per_round'] != 9
            or cfg['first_round_all_clients'] is not True or cfg['protocol'] != 'thesis-baseline-v1'
            or cfg['sampling'] != 'uniform_with_replacement' or cfg['aggregation'] != 'sample_weighted_fedavg'
            or cfg['selection_metric'] != 'validation_class_balanced_accuracy'
            or cfg['include_initial_model_in_selection'] is not True):
        raise ValueError('Unsupported FedAvg reference protocol')
    if (prep['status'] != 'PASS' or prep['complete'] is not True or prep['smoke_only'] is not False
            or prep['clients_estimated'] != 30 or prep['seed'] != cfg['seed']
            or audit['status'] != 'PASS' or audit['complete'] is not True
            or audit['method'] != 'FedDiverse_CLIP_legacy' or audit['seed'] != cfg['seed']
            or audit['rounds_checked'] != 199 or audit['failed_rounds'] or audit['fallback_used'] is not False):
        raise ValueError('Complete DHT and passing legacy selection audit required')
    for path, field in [(ref / 'summary.json', 'reference_summary_sha256'),
                        (ref / 'config.json', 'config_sha256'), (ref / 'initial.pt', 'initial_sha256'),
                        (dht / 'warmup.pt', 'warmup_sha256'), (dht / 'client_dht.json', 'client_dht_sha256')]:
        if digest(path) != prep[field] or digest(path) != audit[field]:
            raise ValueError(f'Preparation/selection provenance mismatch: {path.name}')
    for path, expected in [(ref / 'config.json', reference['config_sha256']),
                           (ref / 'initial.pt', reference['initial_sha256']),
                           (ref / 'metrics.jsonl', prep['reference_history_sha256']),
                           (dht / 'summary.json', audit['dht_summary_sha256']),
                           (selection / 'schedule.json', audit['schedule_sha256']),
                           (selection / 'round_audit.json', audit['round_audit_sha256']),
                           (repo / 'src/optimizers/weighting_strategy.py', audit['legacy_selector_source_sha256'])]:
        if digest(path) != expected:
            raise ValueError(f'Input hash mismatch: {path.name}')
    for path, field in [(cache / 'cache_meta.json', 'cache_meta_sha256'),
                        (manifest / 'protocol.json', 'source_protocol_sha256')]:
        if digest(path) != reference[field] or digest(path) != prep[field]:
            raise ValueError('Reference/cache/membership mismatch')
    if (meta['complete'] is not True or meta['smoke_only'] is not False
            or meta['protocol'] != 'thesis-clip-openai-vitb16-fp32-raw-v1'
            or meta['source_protocol_sha256'] != digest(manifest / 'protocol.json')
            or protocol['partition_seed'] != cfg['seed']):
        raise ValueError('Complete matching CLIP cache required')
    validate_schedule(schedule, cfg)
    reference_history = [json.loads(line) for line in (ref / 'metrics.jsonl').read_text().splitlines()]
    if [row['round'] for row in reference_history] != list(range(201)):
        raise ValueError('Incomplete reference history')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.manual_seed(cfg['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    train = load_split(cache, manifest, 'train', meta, protocol)
    val = load_split(cache, manifest, 'val', meta, protocol)
    if (set(train['img_id'].tolist()) & set(val['img_id'].tolist())
            or set(train['client_id'].tolist()) != set(range(30)) or not (val['client_id'] == -1).all()):
        raise ValueError('Invalid split or client membership')
    model, local = build_model(cfg['model']).to('cuda'), build_model(cfg['model']).to('cuda')
    model.load_state_dict(torch.load(ref / 'initial.pt', map_location='cpu', weights_only=True))
    warmup = torch.load(dht / 'warmup.pt', map_location='cpu', weights_only=True)
    indices = {c: torch.where(train['client_id'] == c)[0] for c in range(30)}
    h, y = train['features'].to('cuda'), train['y'].to('cuda')
    best = evaluate(model, val, 'cuda')
    if best != reference_history[0]['validation']:
        raise ValueError('Initial reference validation not reproduced')
    rounds = 5 if args.smoke else cfg['rounds']
    args.output.mkdir(parents=True, exist_ok=False)
    for source, name in [(ref / 'config.json', 'config.json'), (ref / 'initial.pt', 'initial.pt'),
                         (selection / 'schedule.json', 'schedule.json'),
                         (selection / 'summary.json', 'selection_summary.json'), (dht / 'summary.json', 'dht_summary.json')]:
        shutil.copyfile(source, args.output / name)
    def write_json(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    best_round = 0
    torch.save(snapshot(model), args.output / 'best.pt')
    parameter_count = sum(p.numel() for p in model.parameters())
    payload_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    steps = participations = 0
    history = [{'round': 0, 'validation': best}]
    start = time.perf_counter()
    with (args.output / 'metrics.jsonl').open('w', encoding='utf-8') as log:
        log.write(json.dumps(history[0]) + '\n'); log.flush()
        for entry in schedule[:rounds]:
            rnd = entry['round']
            global_state = snapshot(model)
            states, sizes, losses = [], [], []
            for client in entry['clients']:
                local.load_state_dict(global_state)
                losses.append(train_block(local, h, y, indices[client], cfg, rnd, client))
                states.append(snapshot(local)); sizes.append(len(indices[client]))
            state = aggregate(states, sizes)
            if rnd == 1 and (state.keys() != warmup.keys()
                             or any(not torch.equal(value, warmup[key]) for key, value in state.items())):
                raise ValueError('First-round tensors differ from saved DHT warmup')
            model.load_state_dict(state)
            score = evaluate(model, val, 'cuda')
            if rnd == 1:
                if score != prep['warmup_validation'] or score != reference_history[1]['validation']:
                    raise ValueError('First-round reference validation not reproduced')
                print('PASS: common first-round tensors and validation reproduced', flush=True)
            if score['balanced_acc'] > best['balanced_acc']:
                best, best_round = score, rnd
                torch.save(snapshot(model), args.output / 'best.pt')
            participations += len(entry['clients'])
            steps += len(entry['clients']) * cfg['local_steps']
            row = {'round': rnd, 'clients': entry['clients'], 'validation': score,
                   'mean_local_step_loss': sum(losses) / len(losses), 'best_round': best_round}
            history.append(row); log.write(json.dumps(row) + '\n'); log.flush()
            print(f"round {rnd}/{rounds}: loss={row['mean_local_step_loss']:.4f}, "
                  f"val_bal_acc={score['balanced_acc']:.4f}, best_round={best_round}", flush=True)
    torch.save(snapshot(model), args.output / 'last.pt')
    model.load_state_dict(torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True))
    if evaluate(model, val, 'cuda') != best:
        raise ValueError('Selected checkpoint readback validation mismatch')
    report = {'status': 'PASS', 'method': 'FedDiverse_CLIP_legacy', 'seed': cfg['seed'],
              'smoke_only': args.smoke, 'formal_result': not args.smoke,
              'rounds_completed': rounds, 'best_round': best_round, 'best_validation': best,
              'common_warmup_tensor_match': True, 'fallback_used': False,
              'trainable_parameters': parameter_count, 'model_payload_bytes': payload_bytes,
              'local_optimizer_steps': steps, 'extra_estimator_optimizer_steps': prep['extra_estimator_optimizer_steps'],
              'total_algorithm_optimizer_steps': steps + prep['extra_estimator_optimizer_steps'],
              'uplink_payload_bytes': participations * payload_bytes,
              'downlink_payload_bytes': participations * payload_bytes,
              'dht_triplet_uplink_payload_bytes_fp64': 30 * 3 * 8,
              'communication_definition': 'logical unicast FP32 model tensors; DHT triplets separately as FP64; excludes control/transport overhead',
              'training_validation_checkpoint_wall_seconds': time.perf_counter() - start,
              'dht_estimation_seconds_reported': prep['dht_estimation_seconds'],
              'preparation_warmup_reconstruction_seconds_reported': prep['warmup_reconstruction_seconds'],
              'cost_note': 'Main training executes round 1 once; earlier audit reconstruction is separately reported, not an extra algorithm round. Timings are not end-to-end distributed runtime.',
              'test_evaluated': False, 'background_labels_read': False,
              'reference_dir': str(ref.resolve()), 'dht_dir': str(dht.resolve()), 'selection_dir': str(selection.resolve()),
              'reference_summary_sha256': digest(ref / 'summary.json'),
              'cache_meta_sha256': digest(cache / 'cache_meta.json'),
              'source_protocol_sha256': digest(manifest / 'protocol.json'),
              'config_sha256': digest(args.output / 'config.json'),
              'initial_sha256': digest(args.output / 'initial.pt'), 'best_sha256': digest(args.output / 'best.pt'),
              'schedule_sha256': digest(args.output / 'schedule.json'),
              'selection_summary_sha256': digest(args.output / 'selection_summary.json'),
              'dht_summary_sha256': digest(args.output / 'dht_summary.json'),
              'metrics_history_sha256': digest(args.output / 'metrics.jsonl'),
              'warmup_sha256': prep['warmup_sha256'], 'degenerate_pivot_client_ids': prep['degenerate_pivot_client_ids'],
              'script_sha256': digest(Path(__file__)),
              'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=repo).strip()}
    audit_history(history, schedule, report)
    if not args.smoke and (steps != reference['local_optimizer_steps']
                          or report['uplink_payload_bytes'] != reference['uplink_payload_bytes']
                          or report['downlink_payload_bytes'] != reference['downlink_payload_bytes']):
        raise ValueError('Main-training budget differs from FedAvg reference')
    write_json('summary.json', report)
    print(json.dumps(report, indent=2))
    print('PASS: FedDiverse training smoke (not a formal result)' if args.smoke else
          'PASS: FedDiverse training complete; test evaluation pending')


if __name__ == '__main__':
    main()
