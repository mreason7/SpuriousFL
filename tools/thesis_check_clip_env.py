"""Check CLIP dependencies and CUDA without downloading weights or training."""
import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    expected = {'torch': '2.3.0', 'torchvision': '0.18.0',
                'numpy': '1.26.4', 'pandas': '2.2.2',
                'open_clip_torch': '2.24.0', 'timm': '1.0.3',
                'huggingface_hub': '0.23.4'}
    versions = {name: version(name) for name in expected}
    for name, want in expected.items():
        if versions[name].split('+')[0] != want:
            raise RuntimeError(f'{name}: expected {want}, found {versions[name]}')
    import torch
    import open_clip
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    with torch.inference_mode():
        x = torch.eye(4, device='cuda')
        if not torch.equal(x @ x, x):
            raise RuntimeError('CUDA matrix operation failed')
    cfg = open_clip.get_model_config('ViT-B-16')
    if cfg is None or cfg['embed_dim'] != 512:
        raise RuntimeError('Unexpected ViT-B-16 configuration')
    if ('ViT-B-16', 'openai') not in open_clip.list_pretrained():
        raise RuntimeError('OpenAI ViT-B-16 pretrained tag missing')
    report = {
        'checked_at_utc': datetime.now(timezone.utc).isoformat(),
        'python': platform.python_version(), 'packages': versions,
        'gpu': torch.cuda.get_device_name(0), 'torch_cuda_build': torch.version.cuda,
        'model': 'ViT-B-16', 'pretrained': 'openai', 'feature_dim': 512,
        'status': 'PASS: imports, model registry and CUDA operation',
        'weights_downloaded': False, 'image_forward_tested': False,
        'training_started': False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create preserves previous environment checks.
    with args.output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write('\n')
    freeze = subprocess.check_output(
        [__import__('sys').executable, '-m', 'pip', 'freeze'], text=True)
    with args.output.with_suffix('.pip-freeze.txt').open('x', encoding='utf-8') as f:
        f.write(freeze)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
