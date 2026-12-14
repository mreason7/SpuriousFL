"""Train the paired V3 head-regularized model. Select on validation only."""
import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path

import torch

import thesis_smoke_invariance_head as smoke
from thesis_diagnose_invariance import BASE, ROOT, SEEDS, first_batches, inputs, load, read
from thesis_evaluate_fedavg import audit_history
from thesis_train_fedavg import aggregate, build_model, digest, evaluate, load_split, snapshot
from thesis_train_invariance import featurize, project_training_features


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def one_round(model, local, cfg, entry, data, val, coefficient):
    h, hp, y, indices = data
    start = snapshot(model)
    states, sizes, losses = [], [], []
    for client in entry['clients']:
        local.load_state_dict(start)
        losses.append(smoke.head_block(local, h, hp, y, indices[client], cfg,
                                       entry['round'], client, coefficient=coefficient))
        states.append(snapshot(local))
        sizes.append(len(indices[client]))
    model.load_state_dict(aggregate(states, sizes))
    means = {k: sum(item[k] for item in losses) / len(losses) for k in losses[0]}
    expected = means['ce'] + means['inv'] + coefficient * means['head']
    if (not 0 <= means['head'] <= 1.00001 or not all(math.isfinite(v) for v in means.values())
            or not math.isclose(means['total'], expected, rel_tol=1e-6, abs_tol=1e-7)):
        raise ValueError('Invalid paired objective')
    return dict(entry, losses=means, validation=evaluate(model, val, h.device))


@torch.no_grad()
def probe(model, data, batches):
    # Evaluate both final models on identical train-only inputs without updating them.
    h, hp, y, _ = data
    model.eval()
    z, zp = featurize(model, h), featurize(model, hp)
    w = model.head.weight
    diff = (w[1] - w[0]).expand_as(w)
    penalties = []
    for weight in (w, diff):
        penalties.append(torch.stack([smoke.head_penalty(weight, z[i], zp[i], y[i])
                                      for i in batches]).mean().item())
    logits, projected = model.head(z), model.head(zp)
    shift = ((logits[:, 1] - logits[:, 0]) - (projected[:, 1] - projected[:, 0])).abs()
    return {'head_penalty': penalties[0], 'margin_direction_penalty': penalties[1],
            'mean_abs_margin_shift': {str(k): shift[y == k].mean().item() for k in (0, 1)}}


def check_smoke(path, hashes):
    record = read(path)
    if (record['protocol'] != 'thesis-invariance-head-smoke-v1' or record['status'] != 'PASS'
            or record['seed'] != 42 or record['reference_sha256'] != hashes
            or record['script_sha256'] != digest(smoke.__file__) or record['steps'] != 330
            or record['lambda_head'] != 1 or record['lambda_invariance'] != 1
            or record['projection'] != 'raw' or len(record['rounds']) != 5
            or record['test_evaluated'] is not False or record['background_labels_read'] is not False):
        raise ValueError('Seed 42 smoke report does not match the paired inputs or code')
    return record['rounds']


def run(seed, out, device, commit):
    if out.exists():
        raise FileExistsError(f'Preserving existing output {out}. Use a fresh --output path.')
    if smoke.HEAD_WEIGHT != 1.0 or smoke.EPS != 1e-8:
        raise ValueError('Unexpected loss configuration')
    cfg, train, bases, paths, hashes = inputs(seed)
    ref = paths['inv_200'].parent
    original = read(ref / 'summary.json')
    history_path = ref / 'metrics.jsonl'
    if digest(history_path) != original['metrics_history_sha256']:
        raise ValueError('Changed reference history')
    schedule = read(ref / 'schedule.json')
    history = [json.loads(line) for line in history_path.read_text().splitlines()]
    audit_history(history, schedule, original)
    smoke_path = BASE / 'invariance_head_smoke_seed42_v1.json'
    if seed == 42:
        cache, manifest = BASE / 'clip_features_seed42', BASE / 'waterbirds_seed42'
        smoke_rows = check_smoke(smoke_path, hashes)
    else:
        cache, manifest = ref.parent / 'cache', ref.parent / 'manifest'
        smoke_rows = None
    val = load_split(cache, manifest, 'val', read(cache / 'cache_meta.json'), read(manifest / 'protocol.json'))
    if set(train['img_id'].tolist()) & set(val['img_id'].tolist()) or not (val['client_id'] == -1).all():
        raise ValueError('Invalid validation membership')
    h, y = train['features'].to(device), train['y'].to(device)
    hp, valid = project_training_features(h, y, {k: b.to(device) for k, b in bases.items()})
    if not valid.all():
        raise ValueError('Incomplete subspace coverage')
    indices = {i: torch.where(train['client_id'] == i)[0] for i in range(cfg['num_clients'])}
    data = h, hp, y, indices
    model, local = (build_model(cfg['model']).to(device) for _ in range(2))
    initial = load(paths['initial'])
    model.load_state_dict(initial)
    best = evaluate(model, val, device)
    if best != history[0]['validation']:
        raise ValueError('Initial validation mismatch')
    print('Replaying five reference rounds with head coefficient 0...', flush=True)
    control = []
    for entry in schedule[:5]:
        row = one_round(model, local, cfg, entry, data, val, 0.)
        prev = history[entry['round']]
        if (row['validation'] != prev['validation'] or any(
                not math.isclose(row['losses'][key], prev[field], rel_tol=1e-5, abs_tol=1e-7)
                for key, field in [('ce', 'mean_ce'), ('inv', 'mean_invariance')])):
            raise ValueError(f"Reference validation or loss mismatch at round {entry['round']}")
        control.append(row)
    print('PASS: reference prefix verified. Starting from common initialization.', flush=True)
    model.load_state_dict(initial)
    out.mkdir(parents=True, exist_ok=False)
    for name in ('config.json', 'schedule.json', 'initial.pt', 'subspaces.pt', 'subspace_summary.json'):
        shutil.copyfile(ref / name, out / name)
    method = dict(original['method_config'], protocol='thesis-invariance-head-v1',
                  lambda_head_regularization=1., head_regularizer='mean class-wise squared cosine of '
                  'head row with detached within-minibatch mean residual z - z_perp')
    save(out / 'method_config.json', method)
    save(out / 'control_prefix.json', control)
    torch.save(initial, out / 'best.pt')
    best_round = steps = participants = 0
    records = [dict(round=0, validation=best)]
    start = time.perf_counter()
    with (out / 'metrics.jsonl').open('x', encoding='utf-8') as log:
        print(json.dumps(records[0]), file=log, flush=True)
        for entry in schedule:
            rnd = entry['round']
            row = one_round(model, local, cfg, entry, data, val, 1.)
            if smoke_rows is not None and rnd <= 5 and row != smoke_rows[rnd - 1]:
                raise ValueError(f'Smoke replay mismatch at round {rnd}')
            score = row['validation']
            if score['balanced_acc'] > best['balanced_acc']:
                best, best_round = score, rnd
                torch.save(snapshot(model), out / 'best.pt')
            row['best_round'] = best_round
            participants += len(entry['clients'])
            steps += len(entry['clients']) * cfg['local_steps']
            records.append(row)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            if rnd <= 5 or rnd % 10 == 0:
                pair = f"control_head={control[rnd-1]['losses']['head']:.6f}, " if rnd <= 5 else ''
                print(f"round {rnd}/200: {pair}head={row['losses']['head']:.6f}, "
                      f"val_bal_acc={score['balanced_acc']:.4f}, best_round={best_round}", flush=True)
    torch.save(snapshot(model), out / 'last.pt')
    model.load_state_dict(load(out / 'best.pt'))
    if evaluate(model, val, device) != best:
        raise ValueError('Best checkpoint validation mismatch')
    elapsed = time.perf_counter() - start
    if steps != 9105 or steps != original['local_optimizer_steps'] or len(records) != 201:
        raise ValueError('Incorrect training budget')
    batches = [b.to(device) for b in first_batches(cfg, train['client_id'])]
    paired = {}
    for label, path in [('inv_only', paths['inv_200']), ('inv_head', out / 'last.pt')]:
        model.load_state_dict(load(path))
        if evaluate(model, val, device) != (history if label == 'inv_only' else records)[-1]['validation']:
            raise ValueError(f'{label} last checkpoint validation mismatch')
        paired[label] = probe(model, data, batches)
    payload = sum(p.numel() * p.element_size() for p in model.state_dict().values())
    report = dict(status='PASS', method='FedAvg_random_invariance_head', seed=seed, method_config=method,
                  smoke_only=False, formal_result=True, test_evaluated=False, background_labels_read=False,
                  inference_uses_labels_or_subspaces=False, alignment_diagnostics_read=False,
                  rounds_completed=len(schedule), best_round=best_round, best_validation=best,
                  reference_best_round=original['best_round'], reference_best_validation=original['best_validation'],
                  validation_delta_pp=100 * (best['balanced_acc'] - original['best_validation']['balanced_acc']),
                  paired_train_probe_round200=paired, local_optimizer_steps=steps, control_replay_steps=330,
                  trainable_parameters=sum(p.numel() for p in model.parameters()), model_payload_bytes=payload,
                  uplink_payload_bytes=payload * participants, downlink_payload_bytes=payload * participants,
                  training_validation_checkpoint_wall_seconds=elapsed, reference_sha256=hashes,
                  reference_history_sha256=digest(history_path), reference_dir=str(ref),
                  script_sha256=digest(Path(__file__)), head_code_sha256=digest(smoke.__file__),
                  smoke_sha256=digest(smoke_path) if seed == 42 else None,
                  git_commit=commit, torch_version=str(torch.__version__), device=str(device))
    for k in ('source_protocol_sha256', 'cache_meta_sha256', 'statistics_upload_bytes_fp64_plus_int64_counts',
              'basis_downlink_bytes_fp32_all_30_clients', 'valid_subspace_classes'):
        report[k] = original[k]
    for name, key in [('config.json', 'config'), ('schedule.json', 'schedule'), ('initial.pt', 'initial'),
                      ('subspaces.pt', 'subspaces'), ('subspace_summary.json', 'subspace_summary'),
                      ('best.pt', 'best'), ('last.pt', 'last'), ('metrics.jsonl', 'metrics_history'),
                      ('control_prefix.json', 'control_prefix'), ('method_config.json', 'method_config')]:
        report[key + '_sha256'] = digest(out / name)
    for k in ('schedule_sha256', 'initial_sha256', 'config_sha256', 'subspaces_sha256',
              'subspace_summary_sha256', 'trainable_parameters', 'model_payload_bytes',
              'uplink_payload_bytes', 'downlink_payload_bytes'):
        if report[k] != original[k]:
            raise ValueError(f'Paired training mismatch: {k}')
    audit_history(records, schedule, report)
    save(out / 'summary.json', report)
    keys = ('seed', 'rounds_completed', 'local_optimizer_steps', 'best_round', 'best_validation',
            'reference_best_round', 'reference_best_validation', 'validation_delta_pp',
            'paired_train_probe_round200', 'training_validation_checkpoint_wall_seconds', 'test_evaluated')
    print(json.dumps({k: report[k] for k in keys}, indent=2))
    print('PASS: paired head training and validation complete, no test evaluation. Saved', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=SEEDS, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    print(f'Checking seed {args.seed}, commit {commit[:7]}...', flush=True)
    run(args.seed, args.output or BASE / f'invariance_head_seed{args.seed}_v1', 'cuda', commit)


if __name__ == '__main__':
    main()
