"""Run the predeclared WaterBirds replications and summarize paired results."""
import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from thesis_cache_clip import read_manifests
from thesis_train_fedavg import digest, load_split
from thesis_evaluate_fedavg import group_metrics

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'artifacts/thesis'
REPS = BASE / 'paired_v1'
SEEDS = (42, 3407, 2026)
METHODS = {'fedavg': 'FedAvg_random', 'invariance': 'FedAvg_random_invariance',
           'local': 'Local_Only_compute_matched', 'feddiverse': 'FedDiverse_CLIP_legacy'}


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, data):
    with path.open('x', encoding='utf-8') as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write('\n')


def rebind(manifest, cache):
    """Retain raw CLIP tensors exactly, changing only training client membership."""
    import torch
    original, source = BASE / 'waterbirds_seed42', BASE / 'clip_features_seed42'
    old, before = read_manifests(original)
    new, after = read_manifests(manifest)
    meta = read(source / 'cache_meta.json')
    if (old['partition_seed'] != 42 or new['metadata_sha256'] != old['metadata_sha256']
            or meta['source_protocol_sha256'] != digest(original / 'protocol.json')
            or meta['complete'] is not True or meta['smoke_only'] is not False
            or digest(source / 'cache_meta.json') != read(BASE / 'fedavg_seed42_v1/summary.json')['cache_meta_sha256']):
        raise ValueError('Seed 42 source cache or original data changed')
    for split in ('val', 'test'):
        name = split + '.csv'
        if (before[split] != after[split] or new['files_sha256'][name] != meta['source_manifest_sha256'][name]
                or digest(source / (split + '.pt')) != meta['splits'][split]['sha256']):
            raise ValueError(f'{split} membership or cache changed')
    def identity(rows):
        return [(r['img_id'], r['img_filename'], r['y']) for r in rows]
    if identity(before['train']) != identity(after['train']):
        raise ValueError('Training image IDs, filenames, classes or order changed')
    train = load_split(source, original, 'train', meta, old)
    mapping = {r['img_id']: r['client_id'] for r in after['train']}
    ids = torch.tensor([mapping[i] for i in train['img_id'].tolist()], dtype=torch.int64)
    if torch.equal(ids, train['client_id']) or set(ids.tolist()) != set(range(30)):
        raise ValueError('New membership must differ from seed 42 and cover all 30 clients')
    cache.mkdir()
    torch.save(dict(train, client_id=ids), cache / 'train.pt')
    for split in ('val', 'test'):
        name = split + '.pt'
        shutil.copyfile(source / name, cache / name)
        if digest(cache / name) != meta['splits'][split]['sha256']:
            raise ValueError('Held-out tensor copy mismatch')
    meta['rebind'] = {'source_cache_sha256': digest(source / 'cache_meta.json'),
                      'source_train_sha256': meta['splits']['train']['sha256'],
                      'partition_seed': new['partition_seed'], 'script_sha256': digest(Path(__file__)),
                      'note': 'Extraction metadata and timings belong to seed 42. Only training client_id changed.'}
    meta['source_manifest_dir'] = str(manifest.resolve())
    meta['source_protocol_sha256'] = digest(manifest / 'protocol.json')
    meta['source_manifest_sha256']['train.csv'] = new['files_sha256']['train.csv']
    meta['splits']['train']['sha256'] = digest(cache / 'train.pt')
    restored = load_split(cache, manifest, 'train', meta, new)
    if any(not torch.equal(restored[k], train[k]) for k in ('features', 'img_id', 'y')):
        raise ValueError('Rebinding changed features or labels')
    save(cache / 'cache_meta.json', meta)


def stages(folder, seed, data):
    common = ['--cache-dir', folder/'cache', '--manifest-dir', folder/'manifest']
    ref = ['--reference-dir', folder/'fedavg']
    sub = ['--subspace-dir', folder/'subspace']
    dht = ['--dht-dir', folder/'dht']
    yield 'manifest', 'prepare_waterbirds', ['--data-root', data, '--seed', seed]
    yield 'cache', None, []
    yield 'fedavg', 'train_fedavg', common + ['--config', folder/'baseline.json']
    yield 'subspace', 'prepare_subspace', common
    yield 'alignment', 'diagnose_subspace', common + sub
    yield 'invariance', 'train_invariance', common + ref + sub
    yield 'local', 'train_local', common + ref
    yield 'dht', 'prepare_feddiverse', common + ref
    yield 'selection', 'check_feddiverse_selection', ref + dht
    yield 'feddiverse', 'train_feddiverse', common + ref + dht + ['--selection-dir', folder/'selection']
    for name in METHODS:
        yield name+'_test', 'evaluate_'+name, common + ['--run-dir', folder/name] + (ref if name == 'invariance' else [])


def fingerprints(folder):
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob('*')) if p.is_file()}


def replicate(seed, data):
    folder = REPS / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dict(read(ROOT/'conf/thesis_baseline_v1.json'), seed=seed)
    config = folder/'baseline.json'
    if not config.exists():
        save(config, cfg)
    if read(config) != cfg:
        raise ValueError(f'Unexpected config: {config}')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    for name, script, args in stages(folder, seed, data):
        output, marker, log = folder/name, folder/(name+'.done.json'), folder/(name+'.log')
        if marker.exists():
            recorded = read(marker)
            if (not output.is_dir() or fingerprints(output) != recorded['files']
                    or recorded['config'] != digest(config)
                    or recorded['method_config'] != digest(ROOT/'conf/thesis_invariance_v1.json')):
                raise ValueError(f'Completed stage changed: {output}')
            print(f'[{seed}] verified previous {name}', flush=True)
            continue
        if output.exists():
            raise FileExistsError(f'Incomplete/untracked stage preserved: {output}. Inspect {log} before resuming.')
        print(f'[{seed}] starting {name}', flush=True)
        if script is None:
            rebind(folder/'manifest', output)
        else:
            cmd = [sys.executable, '-u', str(ROOT/'tools'/f'thesis_{script}.py'), *map(str, args), '--output', str(output)]
            with log.open('a', encoding='utf-8') as handle:
                with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, encoding='utf-8', errors='replace') as proc:
                    for line in proc.stdout:
                        handle.write(line)
                        if line.startswith(('PASS:', 'FAIL', 'Checked rounds', 'Rebuilding', 'class ')) or (
                                line.startswith('round ') and int(line.split()[1].split('/')[0]) % 25 == 0):
                            print(line.rstrip(), flush=True)
                            handle.flush()
                if proc.returncode:
                    print('\n'.join(log.read_text(encoding='utf-8').splitlines()[-18:]), flush=True)
                    raise RuntimeError(f'{name} failed. Full log: {log}')
        files = fingerprints(output)
        if not files:
            raise ValueError(f'No artifacts from {name}')
        save(marker, {'files': files, 'config': digest(config), 'git_commit': commit,
                      'method_config': digest(ROOT/'conf/thesis_invariance_v1.json')})
        print(f'[{seed}] completed {name}', flush=True)


def predictions(path, report):
    if digest(path) != report['predictions_sha256']:
        raise ValueError(f'Changed predictions: {path}')
    with path.open(encoding='utf-8', newline='') as f:
        rows = [{k: int(v) for k, v in row.items()} for row in csv.DictReader(f)]
    if group_metrics(rows) != report['test'] or len(rows) != 5794:
        raise ValueError(f'Prediction metrics differ: {path}')
    return {r['img_id']: r for r in rows}


def compare(a, b):
    if a.keys() != b.keys():
        raise ValueError('Unpaired prediction IDs')
    counts = {k: {'wrong_to_right': 0, 'right_to_wrong': 0} for k in ('y0_p0', 'y0_p1', 'y1_p0', 'y1_p1')}
    for i, first in a.items():
        second = b[i]
        if (first['y'], first['place']) != (second['y'], second['place']):
            raise ValueError('Prediction labels differ')
        if first['prediction'] != second['prediction']:
            key = f"y{first['y']}_p{first['place']}"
            counts[key]['wrong_to_right' if second['prediction'] == first['y'] else 'right_to_wrong'] += 1
    return counts


def summarize(seed):
    folder = BASE if seed == 42 else REPS/f'seed{seed}'
    suffix = '_seed42_v1' if seed == 42 else ''
    base = folder/('fedavg'+suffix)
    reference = read(base/'summary.json')
    if read(base/'config.json') != dict(read(ROOT/'conf/thesis_baseline_v1.json'), seed=seed):
        raise ValueError('Unexpected baseline configuration')
    alignment = read(folder/('subspace_alignment_seed42_v1' if seed == 42 else 'alignment')/'alignment_results.json')
    if alignment['status'] != 'PASS' or alignment['seed'] != seed or alignment['cache_meta_sha256'] != reference['cache_meta_sha256']:
        raise ValueError('Unexpected diagnostic source')
    results, paired = {}, {}
    for name, method in METHODS.items():
        train = folder/(name+suffix)
        test = folder/(name+suffix+'_test')
        ev, tr = read(test/'test_results.json'), read(train/'summary.json')
        if (ev['status'] != 'PASS' or ev['seed'] != seed or ev['method'] != method
                or ev['training_summary_sha256'] != digest(train/'summary.json')
                or ev['cache_meta_sha256'] != reference['cache_meta_sha256']
                or tr['initial_sha256'] != reference['initial_sha256']
                or tr['config_sha256'] != reference['config_sha256']
                or (name != 'feddiverse' and tr['schedule_sha256'] != reference['schedule_sha256'])):
            raise ValueError(f'Unpaired result for {seed}/{name}')
        if name == 'invariance' and (ev['subspaces_sha256'] != alignment['source_subspaces_sha256']
                or ev['reference_summary_sha256'] != digest(base/'summary.json')
                or ev['method_config'] != read(ROOT/'conf/thesis_invariance_v1.json')):
            raise ValueError('Method parameters, reference or subspace changed')
        if name in ('fedavg', 'invariance'):
            paired[name] = predictions(test/'predictions.csv', ev)
        if name == 'local':
            if ev['clients_evaluated'] != 30:
                raise ValueError('Incomplete Local Only result')
            scores = {k: ev['aggregate'][k]['mean'] for k in ('avg_acc', 'wga', 'balanced_acc')}
            groups = {k: g['mean'] for k, g in ev['aggregate']['group_accuracy'].items()}
        else:
            scores = {k: ev['test'][k] for k in ('avg_acc', 'wga', 'balanced_acc')}
            groups = {k: g['accuracy'] for k, g in ev['test']['groups'].items()}
        results[name] = dict(scores, **groups, seconds=ev['training_validation_checkpoint_wall_seconds'],
                             selected_round=ev.get('selected_round'),
                             model_upload_bytes=tr.get('uplink_payload_bytes', tr.get('uplink_training_payload_bytes')),
                             model_download_bytes=tr.get('downlink_payload_bytes', tr.get('downlink_training_payload_bytes')))
        if name == 'invariance':
            results[name].update(setup_upload_bytes=ev['statistics_upload_bytes_fp64_plus_int64_counts'],
                                 setup_download_bytes=ev['basis_downlink_bytes_fp32_all_30_clients'],
                                 projection_seconds=ev['projection_precompute_seconds'],
                                 estimation_seconds=ev['subspace_estimation_seconds_reported'])
        if name == 'feddiverse':
            results[name].update(estimation_seconds=ev['dht_estimation_seconds_reported'],
                                 setup_upload_bytes=ev['dht_triplet_uplink_payload_bytes_fp64'])
    delta = {k: 100*(results['invariance'][k]-results['fedavg'][k])
             for k in ('avg_acc', 'wga', 'balanced_acc', 'y0_p0', 'y0_p1', 'y1_p0', 'y1_p1')}
    return {'seed': seed, 'scores': results, 'delta_pp': delta,
            'flips': compare(paired['fedavg'], paired['invariance']),
            'alignment': {k: {f: r.get(f) for f in ('squared_projection_ratio', 'random_reference')}
                          for k, r in alignment['classes'].items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path('/root/SpuriousFL/datasets/waterbirds_v1.0'))
    parser.add_argument('--seed', type=int, choices=SEEDS, help='Run one seed only. Seed 42 always reads existing results.')
    args = parser.parse_args()
    rows = []
    for seed in (SEEDS if args.seed is None else [args.seed]):
        if seed != 42:
            replicate(seed, args.data_root.resolve())
        row = summarize(seed)
        rows.append(row)
        print(f"[{seed}] invariance minus FedAvg: AvgAcc {row['delta_pp']['avg_acc']:+.4f} pp, WGA {row['delta_pp']['wga']:+.4f} pp", flush=True)
    report = {'rows': rows}
    if len(rows) == 3:
        def stats(xs):
            return {'mean': statistics.mean(xs), 'sample_sd': statistics.stdev(xs)}
        report['method_percent'] = {m: {k: stats([100*r['scores'][m][k] for r in rows])
                                       for k in ('avg_acc', 'wga')} for m in METHODS}
        report['paired_delta_pp'] = {k: stats([r['delta_pp'][k] for r in rows]) for k in rows[0]['delta_pp']}
        out = REPS/'comparison.json'
        if not out.exists():
            save(out, report)
        elif read(out) != report:
            raise ValueError(f'Existing summary differs: {out}')
        print(f'Saved: {out}', flush=True)
    print(json.dumps(report, allow_nan=False))
    print('PASS: paired results verified for', [r['seed'] for r in rows])


if __name__ == '__main__':
    main()
