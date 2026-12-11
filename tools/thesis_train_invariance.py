"""Train a minimal invariance baseline paired with the frozen random FedAvg run."""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from thesis_train_fedavg import aggregate, build_model, derived_seed, digest, evaluate, load_split, make_schedule, snapshot
from thesis_evaluate_fedavg import audit_history


def featurize(model, h):
    import torch
    return model.norm(h + model.up(torch.nn.functional.gelu(model.down(h))))


def project_training_features(h, y, bases):
    import torch
    projected, valid = h.clone(), torch.zeros(len(y), dtype=torch.bool, device=y.device)
    for label, basis in bases.items():
        selected = y == label
        projected[selected] = h[selected] - (h[selected] @ basis) @ basis.T
        valid[selected] = True
    return projected, valid


def invariance_loss(z, z_perp, epsilon):
    if len(z) == 0:
        return z.sum() * 0
    z_unit = z / (z.norm(dim=1, keepdim=True) + epsilon)
    perp_unit = z_perp / (z_perp.norm(dim=1, keepdim=True) + epsilon)
    return (z_unit - perp_unit).square().sum(1).mean()


def train_block(model, h, h_perp, valid, y, ids, cfg, rnd, client, weight, epsilon):
    import torch
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg['learning_rate'],
                                momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    generator = torch.Generator().manual_seed(derived_seed(cfg['seed'], 'batch', rnd, client))
    totals = {'ce': 0., 'invariance': 0., 'total': 0., 'valid_samples': 0, 'projected_branch_samples': 0}
    for _ in range(cfg['local_steps']):
        batch = ids[torch.randint(len(ids), (cfg['batch_size'],), generator=generator)].to(h.device)
        optimizer.zero_grad(set_to_none=True)
        z = featurize(model, h[batch])
        ce = torch.nn.functional.cross_entropy(model.head(z), y[batch])
        mask = valid[batch]
        inv = ce.new_zeros(())
        if weight > 0 and mask.any():
            z_perp = featurize(model, h_perp[batch[mask]])
            inv = invariance_loss(z[mask], z_perp, epsilon)
            totals['projected_branch_samples'] += int(mask.sum())
        loss = ce + weight * inv if weight > 0 else ce
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite training loss')
        loss.backward(); optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('Nonfinite trained parameters')
        totals['ce'] += ce.item(); totals['invariance'] += inv.item(); totals['total'] += loss.item()
        totals['valid_samples'] += int(mask.sum())
    for key in ('ce', 'invariance', 'total'):
        totals[key] /= cfg['local_steps']
    return totals


def self_test():
    import torch
    from thesis_train_local import train_block as reference_block
    torch.set_num_threads(1); torch.manual_seed(42)
    cfg = {'seed': 42, 'local_steps': 5, 'batch_size': 8, 'learning_rate': .01,
           'momentum': 0., 'weight_decay': 0.}
    model_cfg = {'input_dim': 512, 'rank': 32, 'classes': 2, 'layer_norm_affine': False}
    model, reference = build_model(model_cfg), build_model(model_cfg)
    initial = snapshot(model); reference.load_state_dict(initial)
    h, y = torch.randn(24, 512), torch.tensor([0, 1] * 12)
    bases = {0: torch.eye(512)[:, :1], 1: torch.eye(512)[:, 1:2]}
    hp, valid = project_training_features(h, y, bases)
    for label, basis in bases.items():
        assert torch.allclose(hp[y == label] @ basis, torch.zeros(12, 1), atol=1e-6)
    assert torch.equal(model(h), model.head(featurize(model, h)))
    reference_block(reference, h, y, torch.arange(24), cfg, 2, 7)
    train_block(model, h, hp, valid, y, torch.arange(24), cfg, 2, 7, 0., 1e-8)
    assert all(torch.equal(value, reference.state_dict()[key]) for key, value in model.state_dict().items())
    model.load_state_dict(initial); model.zero_grad(set_to_none=True)
    z, zp = featurize(model, h), featurize(model, hp)
    z.retain_grad(); zp.retain_grad()
    inv = invariance_loss(z, zp, 1e-8)
    assert inv.item() > 0 and invariance_loss(z, z, 1e-8).item() == 0
    inv.backward()
    assert z.grad.abs().sum() > 0 and zp.grad.abs().sum() > 0
    assert model.up.weight.grad.abs().sum() > 0 and model.head.weight.grad is None
    # Without any effective subspace the objective must reduce exactly to CE.
    model.load_state_dict(initial); reference.load_state_dict(initial)
    empty_hp, empty_valid = project_training_features(h, y, {})
    train_block(model, h, empty_hp, empty_valid, y, torch.arange(24), cfg, 2, 7, 1., 1e-8)
    reference_block(reference, h, y, torch.arange(24), cfg, 2, 7)
    assert all(torch.equal(value, reference.state_dict()[key]) for key, value in model.state_dict().items())
    print('PASS: projection geometry; zero-weight/reference updates identical; both-branch gradients; missing-subspace CE fallback', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference-dir', 'subspace-dir', 'cache-dir', 'manifest-dir', 'output'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--method-config', type=Path, default=Path('conf/thesis_invariance_v1.json'))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if not all((args.reference_dir, args.subspace_dir, args.cache_dir, args.manifest_dir, args.output)):
        parser.error('reference-dir, subspace-dir, cache-dir, manifest-dir and output are required')
    if args.output.exists():
        raise FileExistsError(f'Output exists: {args.output}')
    def read_json(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))
    ref, source, cache, manifest = args.reference_dir, args.subspace_dir, args.cache_dir, args.manifest_dir
    cfg, reference = read_json(ref / 'config.json'), read_json(ref / 'summary.json')
    method, prep = read_json(args.method_config), read_json(source / 'summary.json')
    meta, protocol = read_json(cache / 'cache_meta.json'), read_json(manifest / 'protocol.json')
    if (method['protocol'] != 'thesis-invariance-v1' or method['lambda_invariance'] != 1.
            or method['lambda_head_regularization'] != 0. or method['normalization_epsilon'] != 1e-8
            or method['subspace_protocol'] != 'thesis-class-subspace-equal-rank1-v1'):
        raise ValueError('This pilot freezes unit invariance weight, no head regularizer and epsilon=1e-8')
    if (reference['status'] != 'PASS' or reference['method'] != 'FedAvg_random'
            or reference['formal_result'] is not True or reference['smoke_only'] is not False
            or reference['rounds_completed'] != 200 or cfg['rounds'] != 200
            or cfg['protocol'] != 'thesis-baseline-v1' or cfg['num_clients'] != 30
            or cfg['clients_per_round'] != 9 or cfg['first_round_all_clients'] is not True
            or cfg['sampling'] != 'uniform_with_replacement' or cfg['aggregation'] != 'sample_weighted_fedavg'
            or cfg['selection_metric'] != 'validation_class_balanced_accuracy'
            or cfg['include_initial_model_in_selection'] is not True):
        raise ValueError('Completed paired random FedAvg reference required')
    for name, field in [('config.json', 'config_sha256'), ('initial.pt', 'initial_sha256'),
                        ('schedule.json', 'schedule_sha256')]:
        if digest(ref / name) != reference[field]:
            raise ValueError(f'Reference hash mismatch: {name}')
    schedule = read_json(ref / 'schedule.json')
    if schedule != make_schedule(cfg):
        raise ValueError('Reference schedule differs from frozen random selection')
    history_ref = [json.loads(line) for line in (ref / 'metrics.jsonl').read_text().splitlines()]
    audit_history(history_ref, schedule, reference)
    if (prep['protocol'] != method['subspace_protocol'] or prep['status'] != 'PASS'
            or prep['complete'] is not True or prep['requested_rank_per_class'] != 1
            or prep['min_class_samples_per_client'] != 5 or prep['seed'] != cfg['seed']
            or prep['background_labels_read'] is not False or prep['validation_data_read'] is not False
            or prep['test_data_read'] is not False or protocol['partition_seed'] != cfg['seed']):
        raise ValueError('Matching label-free subspace preparation required')
    for path, field in [(cache / 'cache_meta.json', 'cache_meta_sha256'),
                        (manifest / 'protocol.json', 'source_protocol_sha256')]:
        if digest(path) != reference[field] or digest(path) != prep[field]:
            raise ValueError('Paired cache/membership mismatch')
    if (digest(source / 'subspaces.pt') != prep['subspaces_sha256']
            or meta['complete'] is not True or meta['smoke_only'] is not False
            or meta['protocol'] != 'thesis-clip-openai-vitb16-fp32-raw-v1'
            or meta['source_protocol_sha256'] != prep['source_protocol_sha256']
            or meta['splits']['train']['sha256'] != prep['train_features_sha256']
            or digest(manifest / 'train.csv') != prep['train_manifest_sha256']):
        raise ValueError('Subspace/cache source mismatch')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(1)
    torch.manual_seed(cfg['seed']); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    train = load_split(cache, manifest, 'train', meta, protocol)
    val = load_split(cache, manifest, 'val', meta, protocol)
    if (set(train['img_id'].tolist()) & set(val['img_id'].tolist())
            or set(train['client_id'].tolist()) != set(range(30)) or not (val['client_id'] == -1).all()):
        raise ValueError('Invalid split/client membership')
    spaces = torch.load(source / 'subspaces.pt', map_location='cpu', weights_only=True)
    if set(spaces) != {'0', '1'}:
        raise ValueError('Expected two class subspace records')
    bases = {}
    for key, space in spaces.items():
        label, basis = int(key), space['basis']
        recorded = prep['classes'][key]
        if (space['valid'] != recorded['valid'] or space['client_ids'] != recorded['client_ids']
                or space['counts'] != recorded['counts'] or basis.dtype != torch.float64
                or basis.shape != (512, 1 if space['valid'] else 0)
                or space['client_means'].shape != (len(space['client_ids']), 512)
                or len(space['counts']) != len(space['client_ids'])):
            raise ValueError('Subspace metadata mismatch')
        for client, count, mean in zip(space['client_ids'], space['counts'], space['client_means']):
            mask = (train['client_id'] == client) & (train['y'] == label)
            if int(mask.sum()) != count or not torch.equal(train['features'][mask].double().mean(0), mean):
                raise ValueError('Class statistics do not match training features')
        if space['valid']:
            if not torch.isfinite(basis).all() or not torch.allclose(basis.T @ basis, torch.eye(1, dtype=torch.float64), atol=1e-9, rtol=0):
                raise ValueError('Invalid candidate basis')
            bases[label] = basis.float().to('cuda')
    if not bases:
        raise ValueError('No valid subspace; cannot run this invariance pilot')
    h, y = train['features'].to('cuda'), train['y'].to('cuda')
    projection_start = time.perf_counter()
    hp, valid = project_training_features(h, y, bases)
    torch.cuda.synchronize()
    projection_seconds = time.perf_counter() - projection_start
    indices = {c: torch.where(train['client_id'] == c)[0] for c in range(30)}
    model, local = build_model(cfg['model']).to('cuda'), build_model(cfg['model']).to('cuda')
    initial = torch.load(ref / 'initial.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(initial)
    best = evaluate(model, val, 'cuda')
    if best != history_ref[0]['validation']:
        raise ValueError('Initial validation not reproduced')
    # A zero-weight first round checks the paired real-data path, then is discarded.
    audit_start = time.perf_counter()
    states, sizes = [], []
    for client in schedule[0]['clients']:
        local.load_state_dict(initial)
        train_block(local, h, hp, valid, y, indices[client], cfg, 1, client, 0., 1e-8)
        states.append(snapshot(local)); sizes.append(len(indices[client]))
    model.load_state_dict(aggregate(states, sizes))
    if evaluate(model, val, 'cuda') != history_ref[1]['validation']:
        raise ValueError('Zero-weight first round failed to reproduce reference validation')
    audit_seconds = time.perf_counter() - audit_start
    print('PASS: zero-weight first-round reference validation reproduced; resetting to common initialization', flush=True)
    model.load_state_dict(initial)
    rounds = 5 if args.smoke else cfg['rounds']
    args.output.mkdir(parents=True, exist_ok=False)
    for path, name in [(ref / 'config.json', 'config.json'), (ref / 'schedule.json', 'schedule.json'),
                       (ref / 'initial.pt', 'initial.pt'), (args.method_config, 'method_config.json'),
                       (source / 'summary.json', 'subspace_summary.json'), (source / 'subspaces.pt', 'subspaces.pt')]:
        shutil.copyfile(path, args.output / name)
    def write_json(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    torch.save(snapshot(model), args.output / 'best.pt')
    best_round = steps = participations = projected_samples = 0
    payload = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    history = [{'round': 0, 'validation': best}]
    start = time.perf_counter()
    with (args.output / 'metrics.jsonl').open('w', encoding='utf-8') as log:
        log.write(json.dumps(history[0]) + '\n'); log.flush()
        for entry in schedule[:rounds]:
            rnd = entry['round']; state = snapshot(model)
            states, sizes, losses = [], [], []
            for client in entry['clients']:
                local.load_state_dict(state)
                losses.append(train_block(local, h, hp, valid, y, indices[client], cfg, rnd, client,
                                          method['lambda_invariance'], method['normalization_epsilon']))
                states.append(snapshot(local)); sizes.append(len(indices[client]))
            model.load_state_dict(aggregate(states, sizes))
            score = evaluate(model, val, 'cuda')
            if score['balanced_acc'] > best['balanced_acc']:
                best, best_round = score, rnd
                torch.save(snapshot(model), args.output / 'best.pt')
            participations += len(entry['clients']); steps += len(entry['clients']) * cfg['local_steps']
            projected_samples += sum(r['projected_branch_samples'] for r in losses)
            row = {'round': rnd, 'clients': entry['clients'], 'validation': score, 'best_round': best_round,
                   'mean_local_step_loss': sum(r['total'] for r in losses)/len(losses),
                   'mean_ce': sum(r['ce'] for r in losses)/len(losses),
                   'mean_invariance': sum(r['invariance'] for r in losses)/len(losses),
                   'invariance_valid_samples': sum(r['valid_samples'] for r in losses)}
            history.append(row); log.write(json.dumps(row)+'\n'); log.flush()
            print(f"round {rnd}/{rounds}: CE={row['mean_ce']:.4f}, inv={row['mean_invariance']:.4f}, "
                  f"val_bal_acc={score['balanced_acc']:.4f}, best_round={best_round}", flush=True)
    torch.save(snapshot(model), args.output / 'last.pt')
    model.load_state_dict(torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True))
    if evaluate(model, val, 'cuda') != best:
        raise ValueError('Selected checkpoint readback validation mismatch')
    report = {'status': 'PASS', 'method': 'FedAvg_random_invariance', 'seed': cfg['seed'],
              'smoke_only': args.smoke, 'formal_result': not args.smoke, 'rounds_completed': rounds,
              'best_round': best_round, 'best_validation': best, 'method_config': method,
              'trainable_parameters': sum(p.numel() for p in model.parameters()), 'model_payload_bytes': payload,
              'local_optimizer_steps': steps, 'projected_branch_samples': projected_samples,
              'uplink_payload_bytes': participations * payload, 'downlink_payload_bytes': participations * payload,
              'statistics_upload_bytes_fp64_plus_int64_counts': prep['statistics_upload_bytes_fp64_plus_int64_counts'],
              'basis_downlink_bytes_fp32_all_30_clients': sum(b.numel() * b.element_size() for b in bases.values()) * 30,
              'communication_definition': 'logical FP32 model unicast; setup statistics FP64 and counts INT64, bases cast FP32 to all 30 clients, separately reported; excludes control/transport',
              'training_validation_checkpoint_wall_seconds': time.perf_counter() - start,
              'projection_precompute_seconds': projection_seconds,
              'subspace_estimation_seconds_reported': prep['estimation_and_save_seconds'],
              'zero_weight_reference_check': 'first-round validation exactly reproduced; audit model discarded',
              'zero_weight_audit_optimizer_steps': 30 * cfg['local_steps'], 'zero_weight_audit_seconds': audit_seconds,
              'test_evaluated': False, 'background_labels_read': False, 'alignment_diagnostics_read': False,
              'inference_uses_labels_or_subspaces': False, 'valid_subspace_classes': sorted(bases),
              'reference_summary_sha256': digest(ref / 'summary.json'),
              'reference_history_sha256': digest(ref / 'metrics.jsonl'),
              'cache_meta_sha256': digest(cache / 'cache_meta.json'),
              'source_protocol_sha256': digest(manifest / 'protocol.json'),
              'config_sha256': digest(args.output / 'config.json'),
              'method_config_sha256': digest(args.output / 'method_config.json'),
              'schedule_sha256': digest(args.output / 'schedule.json'),
              'initial_sha256': digest(args.output / 'initial.pt'), 'best_sha256': digest(args.output / 'best.pt'),
              'subspace_summary_sha256': digest(args.output / 'subspace_summary.json'),
              'subspaces_sha256': digest(args.output / 'subspaces.pt'),
              'metrics_history_sha256': digest(args.output / 'metrics.jsonl'),
              'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
              'script_sha256': digest(Path(__file__)),
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                              cwd=Path(__file__).resolve().parents[1]).strip()}
    audit_history(history, schedule, report)
    if not args.smoke and (steps != reference['local_optimizer_steps']
                          or report['uplink_payload_bytes'] != reference['uplink_payload_bytes']
                          or report['downlink_payload_bytes'] != reference['downlink_payload_bytes']):
        raise ValueError('Main training budget differs from reference')
    write_json('summary.json', report)
    print(json.dumps(report, indent=2))
    print('PASS: invariance training smoke (not a formal result)' if args.smoke else
          'PASS: invariance training complete; test evaluation pending')


if __name__ == '__main__':
    main()
