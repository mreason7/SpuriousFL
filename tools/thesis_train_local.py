"""Train all Local Only models with per-client SGD budgets matched to FedAvg."""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path

from thesis_train_fedavg import build_model, derived_seed, digest, evaluate, load_split, make_schedule, snapshot


def client_rounds(schedule, num_clients):
    budgets = {c: [] for c in range(num_clients)}
    for entry in schedule:
        chosen = entry['clients']
        if len(set(chosen)) != len(chosen) or any(c not in budgets for c in chosen):
            raise ValueError('Invalid schedule client list')
        for c in chosen:
            budgets[c].append(entry['round'])
    return budgets


def train_block(model, h, y, ids, cfg, source_round, client):
    import torch
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg['learning_rate'],
                                momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
    generator = torch.Generator().manual_seed(derived_seed(cfg['seed'], 'batch', source_round, client))
    losses = []
    for _ in range(cfg['local_steps']):
        batch = ids[torch.randint(len(ids), (cfg['batch_size'],), generator=generator)].to(h.device)
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(h[batch]), y[batch])
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite local training loss')
        loss.backward(); optimizer.step()
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            raise RuntimeError('Nonfinite local model parameters')
        losses.append(loss.item())
    return sum(losses) / len(losses)


def self_test():
    import torch
    torch.manual_seed(42)
    cfg = {'model': {'input_dim': 512, 'rank': 32, 'classes': 2, 'layer_norm_affine': False},
           'seed': 42, 'local_steps': 5, 'batch_size': 8,
           'learning_rate': .001, 'momentum': 0., 'weight_decay': 0.}
    first, second = build_model(cfg['model']), build_model(cfg['model'])
    initial = snapshot(first); second.load_state_dict(initial)
    h = torch.randn(32, 512); y = torch.arange(32) % 2; ids = torch.arange(32)
    train_block(first, h, y, ids, cfg, 1, 0)
    train_block(second, h, y, ids, cfg, 1, 0)
    assert all(torch.equal(v, second.state_dict()[k]) for k, v in first.state_dict().items())
    train_block(first, h, y, ids, cfg, 2, 0)  # continue the client's own state
    second.load_state_dict(initial)
    train_block(second, h, y, ids, cfg, 2, 0)  # deliberately reset as a negative control
    assert any(not torch.equal(v, second.state_dict()[k]) for k, v in first.state_dict().items())
    print('PASS: identical initialization/batches reproduce updates; local state persists across blocks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir', type=Path)
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--manifest-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if not all((args.reference_dir, args.cache_dir, args.manifest_dir, args.output)):
        parser.error('reference-dir, cache-dir, manifest-dir and output are required')
    if args.output.exists():
        raise FileExistsError(f'Output exists: {args.output}')
    ref, cache, manifest = args.reference_dir, args.cache_dir, args.manifest_dir
    def read_json(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))
    reference = read_json(ref / 'summary.json')
    cfg = read_json(ref / 'config.json')
    schedule = read_json(ref / 'schedule.json')
    if (reference['status'] != 'PASS' or reference['method'] != 'FedAvg_random'
            or reference['smoke_only'] is not False or reference['formal_result'] is not True
            or reference['rounds_completed'] != cfg['rounds']):
        raise ValueError('Reference must be a completed formal FedAvg training run')
    for filename, key in [('initial.pt', 'initial_sha256'), ('config.json', 'config_sha256'),
                          ('schedule.json', 'schedule_sha256')]:
        if digest(ref / filename) != reference[key]:
            raise ValueError(f'Reference artifact hash mismatch: {filename}')
    if (cfg['protocol'] != 'thesis-baseline-v1' or cfg['sampling'] != 'uniform_with_replacement'
            or cfg['num_clients'] != 30 or cfg['selection_metric'] != 'validation_class_balanced_accuracy'
            or not cfg['include_initial_model_in_selection'] or schedule != make_schedule(cfg)):
        raise ValueError('Unsupported reference protocol')
    meta, protocol = read_json(cache / 'cache_meta.json'), read_json(manifest / 'protocol.json')
    if digest(cache / 'cache_meta.json') != reference['cache_meta_sha256']:
        raise ValueError('Cache differs from FedAvg reference')
    protocol_hash = digest(manifest / 'protocol.json')
    if (protocol_hash != reference['source_protocol_sha256'] or protocol_hash != meta['source_protocol_sha256']
            or protocol['partition_seed'] != cfg['seed'] or meta['complete'] is not True
            or meta['smoke_only'] is not False):
        raise ValueError('Membership or cache protocol mismatch')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.manual_seed(cfg['seed']); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    train = load_split(cache, manifest, 'train', meta, protocol)
    val = load_split(cache, manifest, 'val', meta, protocol)
    if set(train['img_id'].tolist()) & set(val['img_id'].tolist()):
        raise ValueError('Train/validation overlap')
    if set(train['client_id'].tolist()) != set(range(30)) or not (val['client_id'] == -1).all():
        raise ValueError('Unexpected client assignment')
    used_schedule = schedule[:5] if args.smoke else schedule
    budgets = client_rounds(used_schedule, cfg['num_clients'])
    if any(not blocks for blocks in budgets.values()):
        raise ValueError('Every client must have a positive training budget')
    args.output.mkdir(parents=True, exist_ok=False)
    for filename in ('config.json', 'schedule.json', 'initial.pt'):
        shutil.copyfile(ref / filename, args.output / filename)
    def write_json(path, value):
        path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    initial = torch.load(ref / 'initial.pt', map_location='cpu', weights_only=True)
    model = build_model(cfg['model']).to('cuda')
    model.load_state_dict(initial)
    initial_validation = evaluate(model, val, 'cuda')
    h, y = train['features'].to('cuda'), train['y'].to('cuda')
    client_records = []
    start = time.perf_counter()
    for client, source_rounds in budgets.items():
        client_dir = args.output / f'client_{client:02d}'
        client_dir.mkdir()
        model.load_state_dict(initial)
        if any(not torch.equal(v.cpu(), initial[k]) for k, v in model.state_dict().items()):
            raise RuntimeError('Client initialization differs from common reference')
        ids = torch.where(train['client_id'] == client)[0]
        best, best_source_round, best_block = initial_validation, 0, 0
        shutil.copyfile(ref / 'initial.pt', client_dir / 'best.pt')
        history = [{'block': 0, 'source_round': 0, 'validation': best, 'best_block': 0}]
        for block, source_round in enumerate(source_rounds, start=1):
            # No server update or reset here: each model continues its own history.
            loss = train_block(model, h, y, ids, cfg, source_round, client)
            score = evaluate(model, val, 'cuda')
            if score['balanced_acc'] > best['balanced_acc']:
                best, best_source_round, best_block = score, source_round, block
                torch.save(snapshot(model), client_dir / 'best.pt')
            history.append({'block': block, 'source_round': source_round, 'validation': score,
                            'mean_local_step_loss': loss, 'best_block': best_block})
        torch.save(snapshot(model), client_dir / 'last.pt')
        model.load_state_dict(torch.load(client_dir / 'best.pt', map_location='cpu', weights_only=True))
        if evaluate(model, val, 'cuda') != best:
            raise RuntimeError(f'Client {client} selected checkpoint readback mismatch')
        write_json(client_dir / 'history.json', history)
        record = {'client_id': client, 'n_train': len(ids), 'blocks': len(source_rounds),
                  'local_optimizer_steps': len(source_rounds) * cfg['local_steps'],
                  'source_rounds': source_rounds, 'best_block': best_block,
                  'best_source_round': best_source_round, 'best_validation': best,
                  'best_sha256': digest(client_dir / 'best.pt'),
                  'history_sha256': digest(client_dir / 'history.json')}
        client_records.append(record)
        print(f"client {client:02d}: blocks={len(source_rounds)}, best_block={best_block}, "
              f"val_bal_acc={best['balanced_acc']:.4f}", flush=True)
    steps = sum(r['local_optimizer_steps'] for r in client_records)
    if not args.smoke and steps != reference['local_optimizer_steps']:
        raise RuntimeError('Total Local Only SGD budget differs from FedAvg')
    write_json(args.output / 'clients.json', client_records)
    scores = [r['best_validation']['balanced_acc'] for r in client_records]
    report = {'status': 'PASS', 'method': 'Local_Only_compute_matched', 'seed': cfg['seed'],
              'smoke_only': args.smoke, 'formal_training_completed': not args.smoke,
              'clients_completed': len(client_records), 'reference_schedule_rounds_used': len(used_schedule),
              'local_optimizer_steps': steps,
              'per_client_step_range': [min(r['local_optimizer_steps'] for r in client_records),
                                        max(r['local_optimizer_steps'] for r in client_records)],
              'mean_best_validation_balanced_acc': statistics.mean(scores),
              'std_across_clients_validation_balanced_acc_population': statistics.pstdev(scores),
              'validation_protocol': 'same shared validation set; independently select every client model',
              'training_validation_checkpoint_wall_seconds': time.perf_counter() - start,
              'trainable_parameters_per_model': sum(p.numel() for p in model.parameters()),
              'uplink_training_payload_bytes': 0, 'downlink_training_payload_bytes': 0,
              'communication_definition': 'no model exchange during local training; common initial setup excluded',
              'test_evaluated': False, 'background_labels_read': False,
              'reference_dir': str(ref.resolve()), 'reference_training_summary_sha256': digest(ref / 'summary.json'),
              'initial_sha256': digest(args.output / 'initial.pt'),
              'config_sha256': digest(args.output / 'config.json'),
              'schedule_sha256': digest(args.output / 'schedule.json'),
              'clients_sha256': digest(args.output / 'clients.json'),
              'cache_meta_sha256': reference['cache_meta_sha256'],
              'source_protocol_sha256': protocol_hash,
              'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                              cwd=Path(__file__).resolve().parents[1]).strip()}
    write_json(args.output / 'summary.json', report)
    print(json.dumps(report, indent=2))
    print('PASS: Local Only smoke, all 30 clients (not formal results)' if args.smoke else
          'PASS: Local Only training complete, all 30 clients; test evaluation pending')


if __name__ == '__main__':
    main()
