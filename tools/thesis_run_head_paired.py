"""Complete paired head replications using the existing trainer and locked evaluator."""
import argparse
import json
import statistics
import subprocess
import sys

from thesis_evaluate_invariance_head import METHOD, audit_head, paired_test
from thesis_run_paired import BASE, ROOT, SEEDS, predictions, read, save
from thesis_train_fedavg import digest

METRICS = ('avg_acc', 'balanced_acc', 'wga')
TRAIN = ROOT / 'tools/thesis_train_invariance_head.py'
EVALUATE = ROOT / 'tools/thesis_evaluate_invariance_head.py'


def paths(seed):
    run = BASE / f'invariance_head_seed{seed}_v1'
    return run, run.with_name(run.name + '_test')


def verify_training(seed):
    run, _ = paths(seed)
    tr = read(run / 'summary.json')
    cfg = read(run / 'config.json')
    if (cfg['seed'] != seed or tr['method'] != METHOD or tr['status'] != 'PASS'
            or tr['formal_result'] is not True or tr['smoke_only'] is not False
            or tr['rounds_completed'] != 200 or tr['test_evaluated'] is not False
            or tr['script_sha256'] != digest(TRAIN)
            or tr['head_code_sha256'] != digest(ROOT / 'tools/thesis_smoke_invariance_head.py')):
        raise ValueError(f'Unexpected training version or state: {run}')
    for name, field in [('config.json', 'config'), ('schedule.json', 'schedule'),
                        ('initial.pt', 'initial'), ('best.pt', 'best'), ('last.pt', 'last')]:
        if digest(run / name) != tr[field + '_sha256']:
            raise ValueError(f'Changed {run / name}')
    audit_head(run, cfg, tr, read(run / 'schedule.json'))
    return tr


def collect(seed, tr):
    run, test = paths(seed)
    ev = read(test / 'test_results.json')
    if (ev['seed'] != seed or ev['method'] != METHOD or ev['status'] != 'PASS'
            or ev['training_summary_sha256'] != digest(run / 'summary.json')
            or ev['selected_round'] != tr['best_round'] or ev['validation_reproduced'] != tr['best_validation']
            or ev['evaluation_entrypoint_sha256'] != digest(EVALUATE)
            # The pre-ablation evaluator used the same metric and checkpoint code.
            or ev['evaluation_script_sha256'] not in (
                '87f41e1a3306f6b9a3b08e9fde726e7f7777f126055d6897aaccc84d4be52802',
                digest(ROOT / 'tools/thesis_evaluate_fedavg.py'))
            or any(ev[k] != tr[k] for k in ('best_sha256', 'cache_meta_sha256', 'initial_sha256',
                   'schedule_sha256', 'config_sha256', 'method_config', 'subspaces_sha256'))):
        raise ValueError(f'Unexpected evaluation: {test}')
    current = predictions(test / 'predictions.csv', ev)
    paired = paired_test(list(current.values()), ev)
    if paired != ev['paired_test']:
        raise ValueError(f'Prediction comparison mismatch: {test}')
    scores = ev['test']
    return dict(seed=seed, selected_round=ev['selected_round'], val_bal_acc=tr['best_validation']['balanced_acc'],
                test={k: scores[k] for k in METRICS}, groups=scores['groups'],
                paired=paired, seconds=tr['training_validation_checkpoint_wall_seconds'],
                probe_round200=tr['paired_train_probe_round200'],
                test_results_sha256=digest(test / 'test_results.json'))


def stats(values):
    return {'mean': statistics.mean(values), 'sample_sd': statistics.stdev(values)}


def combine(rows):
    if [r['seed'] for r in rows] != list(SEEDS):
        raise ValueError('Expected all three distinct prespecified seeds')
    return {'rows': rows,
            'head_percent': {k: stats([100 * r['test'][k] for r in rows]) for k in METRICS},
            'paired_delta_pp': {name: {k: stats([r['paired'][name]['delta_pp'][k] for r in rows])
                                       for k in METRICS} for name in ('invariance', 'fedavg')}}


def launch(script, seed):
    print(f'[{seed}] starting {script.name}', flush=True)
    subprocess.run([sys.executable, '-u', str(script), '--seed', str(seed)], cwd=ROOT, check=True)


def ensure(seed, training, summary_only):
    run, test = paths(seed)
    folder = run if training else test
    record = folder / ('summary.json' if training else 'test_results.json')
    if record.is_file():
        return
    if seed == 42 or summary_only or folder.exists() or (training and test.exists()):
        raise FileNotFoundError(f'Missing or partial stage, preserved: {folder}')
    launch(TRAIN if training else EVALUATE, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-only', action='store_true', help='Verify completed artifacts without running models')
    args = parser.parse_args()
    ensure(42, True, True)
    ensure(42, False, True)
    rows = [collect(42, verify_training(42))]
    print('[42] existing training, test and paired predictions verified', flush=True)
    trained = {}
    # Finish both model selections before opening either new test result.
    for seed in SEEDS[1:]:
        ensure(seed, True, args.summary_only)
        trained[seed] = verify_training(seed)
    for seed in SEEDS[1:]:
        ensure(seed, False, args.summary_only)
        rows.append(collect(seed, trained[seed]))
    report = combine(rows)
    out = BASE / 'invariance_head_paired_v1.json'
    if out.exists():
        if read(out) != report:
            raise ValueError(f'Preserving a different summary: {out}')
    else:
        save(out, report)
    print(f'Saved: {out}')
    print(json.dumps(report, allow_nan=False))
    print('PASS: all three head runs and paired predictions verified')


if __name__ == '__main__':
    main()
