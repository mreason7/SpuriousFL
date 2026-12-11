"""Cache frozen OpenAI CLIP image features using the fixed thesis manifests."""
import argparse
import csv
import hashlib
import json
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

WEIGHT_SHA256 = '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f'
SPLIT_SIZES = {'train': 4795, 'val': 1199, 'test': 5794}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_manifests(directory):
    protocol = json.loads((directory / 'protocol.json').read_text(encoding='utf-8'))
    if protocol['protocol'] != 'thesis-waterbirds-membership-v1':
        raise ValueError('Unsupported membership protocol')
    manifests, seen_ids, seen_paths = {}, set(), set()
    for split, count in SPLIT_SIZES.items():
        path = directory / f'{split}.csv'
        if sha256(path) != protocol['files_sha256'][path.name]:
            raise ValueError(f'Manifest hash mismatch: {path.name}')
        with path.open(newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ['img_id', 'img_filename', 'y', 'client_id']:
                raise ValueError('Unexpected fields, including possible attribute leakage')
            rows = list(reader)
        if len(rows) != count:
            raise ValueError(f'Wrong split size: {split}')
        for row in rows:
            row['img_id'], row['y'] = int(row['img_id']), int(row['y'])
            row['client_id'] = int(row['client_id']) if row['client_id'] else -1
            if row['y'] not in (0, 1):
                raise ValueError('Invalid class label')
            if split == 'train' and row['client_id'] not in range(30):
                raise ValueError('Invalid training client')
            if split != 'train' and row['client_id'] != -1:
                raise ValueError('Evaluation sample assigned to a training client')
            if row['img_id'] in seen_ids or row['img_filename'] in seen_paths:
                raise ValueError('Duplicate sample within or across splits')
            seen_ids.add(row['img_id'])
            seen_paths.add(row['img_filename'])
        manifests[split] = rows
    return protocol, manifests


class Images:
    def __init__(self, root, rows, preprocess):
        self.root, self.rows, self.preprocess = root, rows, preprocess

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        from PIL import Image
        row = self.rows[index]
        path = (self.root / row['img_filename']).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Image path outside dataset root')
        try:
            with Image.open(path) as img:
                tensor = self.preprocess(img.convert('RGB'))
        except Exception as exc:
            raise RuntimeError(f'Cannot decode/preprocess image {path}') from exc
        return tensor, row['img_id']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest-dir', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weight-cache', type=Path, default=Path('model_cache/openai'))
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--smoke', action='store_true', help='Only 16 images per split; not a training cache')
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error('batch-size must be positive; workers must be nonnegative')
    if args.output.exists():
        raise FileExistsError(f'Output exists; choose a new directory: {args.output}')
    protocol, manifests = read_manifests(args.manifest_dir)
    root = args.data_root.resolve(strict=True)
    if sha256(root / 'metadata.csv') != protocol['metadata_sha256']:
        raise ValueError('Dataset metadata differs from the frozen protocol')
    expected = {'torch': '2.3.0', 'torchvision': '0.18.0', 'numpy': '1.26.4',
                'open_clip_torch': '2.24.0', 'timm': '1.0.3', 'huggingface_hub': '0.23.4'}
    packages = {name: version(name) for name in expected}
    for name, wanted in expected.items():
        if packages[name].split('+')[0] != wanted:
            raise RuntimeError(f'{name}: expected {wanted}, got {packages[name]}')
    import torch
    import open_clip
    from torch.utils.data import DataLoader
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this protocol')
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Use the OpenAI weight loader, preserving its model architecture/QuickGELU.
    # The third returned transform is deterministic validation preprocessing.
    print('Loading OpenAI CLIP ViT-B/16; first run may download weights.', flush=True)
    start = time.perf_counter()
    model, _, preprocess = open_clip.create_model_and_transforms(
        'ViT-B-16', pretrained='openai', precision='fp32', device='cuda',
        cache_dir=str(args.weight_cache.resolve()))
    model.eval().requires_grad_(False)
    weight = args.weight_cache / 'ViT-B-16.pt'
    if sha256(weight) != WEIGHT_SHA256:
        raise ValueError('OpenAI checkpoint SHA256 mismatch')
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('Backbone is not frozen')
    load_seconds = time.perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=False)
    cache_info = {}
    for split, all_rows in manifests.items():
        rows = all_rows[:16] if args.smoke else all_rows
        loader = DataLoader(Images(root, rows, preprocess), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=True,
                            drop_last=False)
        features, sample_ids = [], []
        start = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for batch, (images, ids) in enumerate(loader):
                images = images.to('cuda', non_blocking=True)
                h = model.encode_image(images, normalize=False).float()
                if h.shape != (len(ids), 512) or not torch.isfinite(h).all():
                    raise RuntimeError('Invalid image feature shape or nonfinite features')
                if not (h.norm(dim=1) > 0).all():
                    raise RuntimeError('Zero-norm image feature')
                if batch == 0:
                    repeated = model.encode_image(images, normalize=False).float()
                    if not torch.allclose(h, repeated, rtol=1e-5, atol=1e-6):
                        raise RuntimeError('Repeated frozen forward does not match')
                features.append(h.cpu())
                sample_ids.extend(ids.tolist())
                if batch % 20 == 0:
                    print(f'{split}: {len(sample_ids)}/{len(rows)}', flush=True)
        if sample_ids != [r['img_id'] for r in rows]:
            raise RuntimeError('Feature/sample ordering mismatch')
        h = torch.cat(features)
        payload = {'features': h, 'img_id': torch.tensor(sample_ids, dtype=torch.long),
                   'y': torch.tensor([r['y'] for r in rows], dtype=torch.long),
                   'client_id': torch.tensor([r['client_id'] for r in rows], dtype=torch.long)}
        path = args.output / f'{split}.pt'
        torch.save(payload, path)
        restored = torch.load(path, map_location='cpu', weights_only=True)
        if set(restored) != set(payload) or any(not torch.equal(payload[k], restored[k]) for k in payload):
            raise RuntimeError('Cache readback differs from extracted tensors')
        cache_info[split] = {
            'n': len(rows), 'shape': list(h.shape), 'sha256': sha256(path),
            'feature_norm_min': h.norm(dim=1).min().item(),
            'feature_norm_max': h.norm(dim=1).max().item(),
            'seconds_including_checks': time.perf_counter() - start,
            'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated(),
        }
        print(f'{split}: saved and verified {list(h.shape)}', flush=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True,
                                     cwd=Path(__file__).resolve().parents[1]).strip()
    report = {
        'protocol': 'thesis-clip-openai-vitb16-fp32-raw-v1',
        'complete': not args.smoke, 'smoke_only': args.smoke,
        'model': 'ViT-B-16', 'pretrained': 'openai', 'weight_sha256': WEIGHT_SHA256,
        'feature_representation': 'encode_image(normalize=False); projected 512-d raw features',
        'dtype': 'float32', 'autocast': False, 'tf32': False,
        'preprocess': repr(preprocess), 'preprocess_config': model.visual.preprocess_cfg,
        'frozen': True, 'eval_mode': True, 'background_labels_read': False,
        'source_manifest_dir': str(args.manifest_dir.resolve()),
        'source_protocol_sha256': sha256(args.manifest_dir / 'protocol.json'),
        'source_manifest_sha256': {f'{s}.csv': protocol['files_sha256'][f'{s}.csv'] for s in manifests},
        'data_root': str(root), 'git_commit': commit, 'script_sha256': sha256(Path(__file__)),
        'packages': {**packages, 'pillow': version('Pillow')},
        'gpu': torch.cuda.get_device_name(0), 'torch_cuda_build': torch.version.cuda,
        'batch_size': args.batch_size, 'workers': args.workers,
        'weight_load_seconds': load_seconds, 'splits': cache_info,
    }
    # Only this final marker declares that every split and readback check passed.
    (args.output / 'cache_meta.json').write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print('PASS: CLIP smoke test (not a full cache)' if args.smoke else
          'PASS: full CLIP cache, 11788 image features verified')


if __name__ == '__main__':
    main()
