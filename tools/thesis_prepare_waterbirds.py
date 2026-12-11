"""Freeze WaterBirds sample membership without importing the training stack."""
import argparse
import csv
import hashlib
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path


EXPECTED = {
    0: {(0, 0): 3498, (0, 1): 184, (1, 0): 56, (1, 1): 1057},
    1: {(0, 0): 467, (0, 1): 466, (1, 0): 133, (1, 1): 133},
    2: {(0, 0): 2255, (0, 1): 2255, (1, 0): 642, (1, 1): 642},
}
# Same counts as the legacy waterbirds_dist matrix: axes = client, y, place.
CLIENT_COUNTS = [
    [[23, 23], [10, 110]], [[110, 23], [10, 23]],
    [[89, 39], [1, 29]], [[29, 39], [1, 89]], [[81, 35], [9, 31]],
] + [[[126, 1], [1, 31]] for _ in range(9)] + [
    [[127, 1], [1, 31]] for _ in range(16)
]


def validate_rows(rows):
    if len({r['img_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate img_id')
    if len({r['img_filename'] for r in rows}) != len(rows):
        raise ValueError('Duplicate image path across metadata rows/splits')
    actual = Counter((r['split'], r['y'], r['place']) for r in rows)
    expected = Counter({(s, y, p): n for s, groups in EXPECTED.items()
                        for (y, p), n in groups.items()})
    if actual != expected:
        raise ValueError(f'Unexpected split/group counts: {actual}')


def assign_clients(rows, seed):
    """Stable SHA256 ordering; deliberately not legacy NumPy RNG membership."""
    membership = {}
    for y in (0, 1):
        for place in (0, 1):
            group = [r for r in rows if (r['split'], r['y'], r['place']) == (0, y, place)]
            group.sort(key=lambda r: (hashlib.sha256(
                f"thesis-waterbirds-v1/{seed}/{r['img_id']}".encode()
            ).digest(), r['img_id']))
            if sum(c[y][place] for c in CLIENT_COUNTS) != len(group):
                raise ValueError('Client counts do not cover the training group')
            offset = 0
            for client, counts in enumerate(CLIENT_COUNTS):
                count = counts[y][place]
                for row in group[offset:offset + count]:
                    if row['img_id'] in membership:
                        raise ValueError('Duplicate client assignment')
                    membership[row['img_id']] = client
                offset += count
    if len(membership) != sum(r['split'] == 0 for r in rows):
        raise ValueError('Incomplete training membership')
    return membership


def write_csv(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.data_root.resolve(strict=True)
    metadata = root / 'metadata.csv'
    with metadata.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ('img_id', 'split', 'y', 'place'):
            row[key] = int(row[key])
    validate_rows(rows)
    for row in rows:
        path = (root / row['img_filename']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing image or invalid path: {row['img_filename']}")
    rows.sort(key=lambda r: r['img_id'])
    membership = assign_clients(rows, args.seed)
    out = args.output.resolve()
    # Refuse to overwrite a previous protocol, even with an identical seed.
    out.mkdir(parents=True, exist_ok=False)
    for split, name in ((0, 'train'), (1, 'val'), (2, 'test')):
        selected = [dict(r, client_id=membership.get(r['img_id'], ''))
                    for r in rows if r['split'] == split]
        write_csv(out / f'{name}.csv',
                  ['img_id', 'img_filename', 'y', 'client_id'], selected)
    write_csv(out / 'diagnostic_groups.csv', ['img_id', 'split', 'y', 'place'], rows)
    client_rows = []
    for client, counts in enumerate(CLIENT_COUNTS):
        actual = Counter((r['y'], r['place']) for r in rows
                         if membership.get(r['img_id']) == client)
        expected = Counter({(y, p): counts[y][p] for y in (0, 1) for p in (0, 1)})
        if actual != expected:
            raise ValueError(f'Client {client} count mismatch')
        client_rows.append(dict(client_id=client, n=sum(actual.values()),
                                **{f'y{y}_p{p}': actual[y, p]
                                   for y in (0, 1) for p in (0, 1)}))
    write_csv(out / 'client_summary.csv',
              ['client_id', 'n', 'y0_p0', 'y0_p1', 'y1_p0', 'y1_p1'], client_rows)
    try:
        commit = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
            text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = 'unavailable'
    report = {
        'protocol': 'thesis-waterbirds-membership-v1', 'partition_seed': args.seed,
        'partition_algorithm': 'sha256-sort-by-seed-and-img_id',
        'legacy_compatibility': 'same group counts; not claimed identical sample membership',
        'data_root': str(root), 'metadata_sha256': sha256(metadata),
        'script_sha256': sha256(Path(__file__)), 'git_commit': commit,
        'python': platform.python_version(), 'num_clients': 30,
        'split_sizes': {'train': 4795, 'val': 1199, 'test': 5794},
        'client_sample_range': [min(r['n'] for r in client_rows), max(r['n'] for r in client_rows)],
        'background_usage': 'offline controlled partition and diagnostics/evaluation only',
        'validation_metric': 'class-balanced accuracy; earliest round on ties',
        'test_policy': 'evaluate only after validation-based model selection; no tuning',
        'training_protocol_status': 'pending; this artifact freezes data membership only',
        'image_check': 'all paths exist; image decoding will be checked during feature extraction',
        'files_sha256': {p.name: sha256(p) for p in sorted(out.glob('*.csv'))},
    }
    (out / 'protocol.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f'PASS: disjoint official splits, all training samples assigned once, 30 clients.\nSaved: {out}')


if __name__ == '__main__':
    main()
