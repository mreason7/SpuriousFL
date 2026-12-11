"""Train the frozen-feature FedAvg reference; never load test data or attributes."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def derived_seed(seed, *parts):
    key = '/'.join(map(str, ('thesis-v1', seed, *parts)))
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') % (2**63 - 1)


def make_schedule(cfg):
    schedule = []
    for rnd in range(1, cfg['rounds'] + 1):
        clients = list(range(cfg['num_clients']))
        if not (rnd == 1 and cfg['first_round_all_clients']):
            clients.sort(key=lambda c: (derived_seed(cfg['seed'], 'selection', rnd, c), c))
            clients = sorted(clients[:cfg['clients_per_round']])
        schedule.append({'round': rnd, 'clients': clients})
    return schedule


def build_model(cfg):
    import torch
    from torch import nn
    class AdapterClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            d, r = cfg['input_dim'], cfg['rank']
            self.down = nn.Linear(d, r)
            self.up = nn.Linear(r, d)
            self.norm = nn.LayerNorm(d, elementwise_affine=cfg['layer_norm_affine'])
            self.head = nn.Linear(d, cfg['classes'])
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

        def forward(self, h):
            z = self.norm(h + self.up(torch.nn.functional.gelu(self.down(h))))
            return self.head(z)
    return AdapterClassifier()


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def aggregate(states, sizes):
    import torch
    if len(states) != len(sizes) or not states or any(n <= 0 for n in sizes):
        raise ValueError('Invalid aggregation inputs')
    total = sum(sizes)
    return {k: sum((s[k].double() * (n / total) for s, n in zip(states, sizes)),
                   torch.zeros_like(states[0][k], dtype=torch.float64)).to(states[0][k].dtype)
            for k in states[0]}


def load_split(cache, manifest, name, meta, protocol):
    import torch
    if name not in ('train', 'val'):
        raise ValueError('Training entry only accepts train and val')
    path = cache / f'{name}.pt'
    csv_path = manifest / f'{name}.csv'
    if digest(path) != meta['splits'][name]['sha256']:
        raise ValueError(f'Cache hash mismatch: {name}')
    if digest(csv_path) != protocol['files_sha256'][csv_path.name]:
        raise ValueError(f'Manifest hash mismatch: {name}')
    if digest(csv_path) != meta['source_manifest_sha256'][csv_path.name]:
        raise ValueError('Cache and manifest refer to different sample membership')
    with csv_path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['img_id', 'img_filename', 'y', 'client_id']:
            raise ValueError('Unexpected manifest fields')
        rows = list(reader)
    data = torch.load(path, map_location='cpu', weights_only=True)
    if set(data) != {'features', 'img_id', 'y', 'client_id'}:
        raise ValueError('Unexpected cache fields')
    for key in ('img_id', 'y', 'client_id'):
        wanted = torch.tensor([int(r[key]) if r[key] else -1 for r in rows])
        if data[key].dtype != torch.int64 or not torch.equal(data[key], wanted):
            raise ValueError(f'Cache/manifest {key} mismatch')
    h = data['features']
    expected_n = 4795 if name == 'train' else 1199
    if h.shape != (expected_n, 512) or h.dtype != torch.float32 or not torch.isfinite(h).all():
        raise ValueError('Invalid cached features')
    if len(set(data['img_id'].tolist())) != expected_n or not torch.isin(data['y'], torch.tensor([0, 1])).all():
        raise ValueError('Invalid sample IDs or labels')
    return data


def evaluate(model, data, device):
    import torch
    model.eval()
    predictions = []
    with torch.inference_mode():
        for h in data['features'].split(512):
            logits = model(h.to(device))
            if not torch.isfinite(logits).all():
                raise RuntimeError('Nonfinite validation logits')
            predictions.append(logits.argmax(1).cpu())
    correct = torch.cat(predictions).eq(data['y'])
    recalls = [correct[data['y'] == c].double().mean().item() for c in (0, 1)]
    return {'avg_acc': correct.double().mean().item(),
            'balanced_acc': sum(recalls) / 2, 'class_recalls': recalls}


def self_test():
    import torch
    torch.manual_seed(42)
    cfg = {'input_dim': 512, 'rank': 32, 'classes': 2, 'layer_norm_affine': False}
    model = build_model(cfg)
    assert sum(p.numel() for p in model.parameters()) == 34338
    a = aggregate([{'x': torch.tensor([1., 3.])}, {'x': torch.tensor([5., 7.])}], [1, 3])
    assert torch.equal(a['x'], torch.tensor([4., 6.]))
    initial = snapshot(model)
    x = torch.zeros(32, 512); x[:16, 0] = 1; x[16:, 0] = -1
    y = torch.tensor([0] * 16 + [1] * 16)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = torch.nn.functional.cross_entropy(model(x), y).item()
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward(); optimizer.step()
    assert torch.nn.functional.cross_entropy(model(x), y).item() < before
    assert not torch.equal(model.up.weight.detach(), initial['up.weight'])
    model.load_state_dict(initial)
    assert all(torch.equal(v, initial[k]) for k, v in model.state_dict().items())
    print('PASS: parameter count, unequal-weight FedAvg, synthetic learning, state restore')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('conf/thesis_baseline_v1.json'))
    parser.add_argument('--cache-dir', type=Path)
    parser.add_argument('--manifest-dir', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test(); return
    if not all((args.cache_dir, args.manifest_dir, args.output)):
        parser.error('cache-dir, manifest-dir and output are required')
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}')
    cfg = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if (cfg['protocol'] != 'thesis-baseline-v1' or cfg['sampling'] != 'uniform_with_replacement'
            or cfg['aggregation'] != 'sample_weighted_fedavg'
            or cfg['selection_metric'] != 'validation_class_balanced_accuracy'
            or not cfg['include_initial_model_in_selection']):
        raise ValueError('Unsupported protocol options')
    if cfg['model'] != {'input_dim': 512, 'rank': 32, 'classes': 2, 'layer_norm_affine': False}:
        raise ValueError('Unsupported model structure')
    if cfg['num_clients'] != 30 or not 1 <= cfg['clients_per_round'] <= 30:
        raise ValueError('Invalid client configuration')
    if min(cfg['rounds'], cfg['batch_size'], cfg['local_steps'], cfg['learning_rate']) <= 0:
        raise ValueError('Invalid training budget')
    meta = json.loads((args.cache_dir / 'cache_meta.json').read_text())
    protocol = json.loads((args.manifest_dir / 'protocol.json').read_text())
    if (meta['protocol'] != 'thesis-clip-openai-vitb16-fp32-raw-v1'
            or meta['complete'] is not True or meta['smoke_only'] is not False):
        raise ValueError('A complete raw CLIP cache is required')
    if digest(args.manifest_dir / 'protocol.json') != meta['source_protocol_sha256']:
        raise ValueError('Cache membership protocol mismatch')
    if protocol['partition_seed'] != cfg['seed']:
        raise ValueError('Use the matching paired partition seed')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this run')
    torch.manual_seed(cfg['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    train = load_split(args.cache_dir, args.manifest_dir, 'train', meta, protocol)
    val = load_split(args.cache_dir, args.manifest_dir, 'val', meta, protocol)
    if set(train['img_id'].tolist()) & set(val['img_id'].tolist()):
        raise ValueError('Train/validation overlap')
    if set(train['client_id'].tolist()) != set(range(30)) or not (val['client_id'] == -1).all():
        raise ValueError('Unexpected client assignments')
    device = 'cuda'
    model = build_model(cfg['model']).to(device)
    local = build_model(cfg['model']).to(device)
    indices = {c: torch.where(train['client_id'] == c)[0] for c in range(30)}
    h, y = train['features'].to(device), train['y'].to(device)
    schedule = make_schedule(cfg)
    rounds = min(5, cfg['rounds']) if args.smoke else cfg['rounds']
    args.output.mkdir(parents=True, exist_ok=False)
    def write_json(name, value):
        (args.output / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    write_json('config.json', cfg)
    write_json('schedule.json', schedule)
    torch.save(snapshot(model), args.output / 'initial.pt')
    best = evaluate(model, val, device)
    best_round = 0
    torch.save(snapshot(model), args.output / 'best.pt')
    parameter_count = sum(p.numel() for p in model.parameters())
    payload_bytes = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    uploaded = downloaded = local_updates = 0
    start = time.perf_counter()
    with (args.output / 'metrics.jsonl').open('w', encoding='utf-8') as log:
        log.write(json.dumps({'round': 0, 'validation': best}) + '\n'); log.flush()
        for entry in schedule[:rounds]:
            rnd = entry['round']
            states, sizes, losses = [], [], []
            global_state = snapshot(model)
            for client in entry['clients']:
                local.load_state_dict(global_state); local.train()
                optimizer = torch.optim.SGD(local.parameters(), lr=cfg['learning_rate'],
                                            momentum=cfg['momentum'], weight_decay=cfg['weight_decay'])
                generator = torch.Generator().manual_seed(derived_seed(cfg['seed'], 'batch', rnd, client))
                client_ids = indices[client]
                for _ in range(cfg['local_steps']):
                    batch = client_ids[torch.randint(len(client_ids), (cfg['batch_size'],), generator=generator)].to(device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = torch.nn.functional.cross_entropy(local(h[batch]), y[batch])
                    if not torch.isfinite(loss):
                        raise RuntimeError('Nonfinite training loss')
                    loss.backward(); optimizer.step()
                    if any(not torch.isfinite(p).all() for p in local.parameters()):
                        raise RuntimeError('Nonfinite trained parameters')
                    losses.append(loss.item())
                states.append(snapshot(local)); sizes.append(len(client_ids))
            model.load_state_dict(aggregate(states, sizes))
            score = evaluate(model, val, device)
            if score['balanced_acc'] > best['balanced_acc']:
                best, best_round = score, rnd
                torch.save(snapshot(model), args.output / 'best.pt')
            n = len(entry['clients'])
            uploaded += n * payload_bytes; downloaded += n * payload_bytes
            local_updates += n * cfg['local_steps']
            row = {'round': rnd, 'clients': entry['clients'], 'validation': score,
                   'mean_local_step_loss': sum(losses) / len(losses), 'best_round': best_round}
            log.write(json.dumps(row) + '\n'); log.flush()
            print(f"round {rnd}/{rounds}: loss={row['mean_local_step_loss']:.4f}, "
                  f"val_bal_acc={score['balanced_acc']:.4f}, best_round={best_round}", flush=True)
    torch.save(snapshot(model), args.output / 'last.pt')
    best_state = torch.load(args.output / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(best_state)
    if evaluate(model, val, device) != best:
        raise RuntimeError('Selected model readback validation mismatch')
    report = {'status': 'PASS', 'smoke_only': args.smoke, 'formal_result': not args.smoke,
              'method': 'FedAvg_random', 'rounds_completed': rounds,
              'best_round': best_round, 'best_validation': best,
              'trainable_parameters': parameter_count, 'model_payload_bytes': payload_bytes,
              'uplink_payload_bytes': uploaded, 'downlink_payload_bytes': downloaded,
              'communication_definition': 'logical unicast FP32 model tensors; excludes transport overhead',
              'local_optimizer_steps': local_updates,
              'training_validation_checkpoint_wall_seconds': time.perf_counter() - start,
              'test_evaluated': False, 'background_labels_read': False,
              'cache_meta_sha256': digest(args.cache_dir / 'cache_meta.json'),
              'source_protocol_sha256': digest(args.manifest_dir / 'protocol.json'),
              'config_sha256': digest(args.output / 'config.json'),
              'schedule_sha256': digest(args.output / 'schedule.json'),
              'initial_sha256': digest(args.output / 'initial.pt'),
              'best_sha256': digest(args.output / 'best.pt'),
              'torch_version': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                             cwd=Path(__file__).resolve().parents[1]).strip()}
    write_json('summary.json', report)
    print(json.dumps(report, indent=2))
    print('PASS: FedAvg training smoke (not a formal result)' if args.smoke else
          'PASS: FedAvg training complete; test evaluation pending')


if __name__ == '__main__':
    main()
