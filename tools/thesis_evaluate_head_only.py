"""Evaluate three validation-selected head-only checkpoints and the paired 2x2 ablation."""
import argparse
import contextlib
import io
import json

import thesis_evaluate_fedavg as core
import thesis_run_head_only as train
import thesis_run_head_paired as joint
from thesis_evaluate_invariance_head import paired_test, references
from thesis_run_paired import BASE, REPS, SEEDS, compare, predictions, read, save
from thesis_train_fedavg import digest

METRICS = joint.METRICS
CONTRASTS = ('head_minus_fedavg', 'joint_minus_head', 'interaction')


def audit(run, cfg, summary, schedule):
    seed = cfg['seed']
    tr = joint.verify_training(seed)
    train.verify(run, summary, seed, tr)
    if (schedule != core.make_schedule(cfg) or summary['control_replay_steps'] != 150
            or summary['inference_uses_labels_or_subspaces'] is not False
            or summary['alignment_diagnostics_read'] is not False):
        raise ValueError('Invalid head-only protocol')
    for k in ('valid_subspace_classes', 'statistics_upload_bytes_fp64_plus_int64_counts',
              'basis_downlink_bytes_fp32_all_30_clients'):
        if summary[k] != tr[k]:
            raise ValueError(f'Unpaired {k}')
    fields = ('config_sha256', 'initial_sha256', 'schedule_sha256', 'method_config', 'subspaces_sha256',
              'local_optimizer_steps', 'control_replay_steps', 'statistics_upload_bytes_fp64_plus_int64_counts',
              'basis_downlink_bytes_fp32_all_30_clients')
    return {**{k: summary[k] for k in fields}, 'evaluation_entrypoint_sha256': digest(__file__)}


def prepare(seed):
    run = BASE / f'head_only_seed{seed}_v1'
    out = run.with_name(run.name + '_test')
    cfg, tr = read(run / 'config.json'), read(run / 'summary.json')
    if cfg['seed'] != seed:
        raise ValueError('Seed mismatch')
    audit(run, cfg, tr, read(run / 'schedule.json'))
    if out.exists() and not all((out / name).is_file() for name in ('test_results.json', 'predictions.csv')):
        raise FileExistsError(f'Preserving incomplete evaluation: {out}')
    if seed == 42:
        cache, manifest = BASE / 'clip_features_seed42', BASE / 'waterbirds_seed42'
    else:
        root = REPS / f'seed{seed}'
        cache, manifest = root / 'cache', root / 'manifest'
    return argparse.Namespace(run_dir=run, output=out, cache_dir=cache, manifest_dir=manifest)


def contrasts(fedavg, inv, head, both):
    result = {k: {} for k in CONTRASTS}
    for k in METRICS:
        result['head_minus_fedavg'][k] = 100 * (head[k] - fedavg[k])
        result['joint_minus_head'][k] = 100 * (both[k] - head[k])
        result['interaction'][k] = 100 * ((both[k] - inv[k]) - (head[k] - fedavg[k]))
    return result


def collect(args):
    run, out = args.run_dir, args.output
    tr = read(run / 'summary.json')
    seed = tr['seed']
    ev = read(out / 'test_results.json')
    if (ev['status'] != 'PASS' or ev['method'] != train.METHOD or ev['seed'] != seed
            or ev['selected_round'] != tr['best_round'] or ev['validation_reproduced'] != tr['best_validation']
            or ev['training_summary_sha256'] != digest(run / 'summary.json')
            or ev['evaluation_script_sha256'] != digest(core.__file__)
            or ev['evaluation_entrypoint_sha256'] != digest(__file__)
            or any(ev[k] != tr[k] for k in ('best_sha256', 'metrics_history_sha256', 'cache_meta_sha256',
                   'initial_sha256', 'config_sha256', 'schedule_sha256', 'subspaces_sha256', 'method_config'))):
        raise ValueError(f'Changed evaluation: {out}')
    head = predictions(out / 'predictions.csv', ev)
    if paired_test(list(head.values()), ev) != ev['paired_test']:
        raise ValueError('Head-only paired predictions differ')
    _, test = joint.paths(seed)
    other = read(test / 'test_results.json')
    if any(other[k] != ev[k] for k in ('seed', 'cache_meta_sha256', 'diagnostic_groups_sha256',
                                       'initial_sha256', 'schedule_sha256', 'subspaces_sha256')):
        raise ValueError('Joint comparison is not paired')
    joint.collect(seed, joint.verify_training(seed))
    both = predictions(test / 'predictions.csv', other)
    flips = compare(head, both)
    for group, changes in flips.items():
        if (other['test']['groups'][group]['correct'] - ev['test']['groups'][group]['correct']
                != changes['wrong_to_right'] - changes['right_to_wrong']):
            raise ValueError('Inconsistent prediction changes')
    inv, avg = references(seed)
    def scores(folder):
        return read(folder.with_name(folder.name + '_test') / 'test_results.json')['test']
    delta = contrasts(scores(avg), scores(inv), ev['test'], other['test'])
    return dict(seed=seed, selected_round=ev['selected_round'], joint_round=other['selected_round'],
                test=ev['test'], delta_pp=delta, head_to_joint_flips=flips,
                head_test_sha256=digest(out / 'test_results.json'), joint_test_sha256=digest(test / 'test_results.json'))


def summarize(rows):
    if [r['seed'] for r in rows] != list(SEEDS):
        raise ValueError('Need three paired seeds in the planned order')
    return dict(rows=rows, head_only_percent={k: joint.stats([100 * r['test'][k] for r in rows])
                                             for k in METRICS},
                delta_pp={name: {k: joint.stats([r['delta_pp'][name][k] for r in rows])
                                 for k in METRICS} for name in CONTRASTS})


def run_all(summary_only=False, device='cuda'):
    # Verify all three selections before reading any test predictions.
    jobs = [prepare(seed) for seed in SEEDS]
    print('PASS: all three training histories and selected checkpoint hashes verified', flush=True)
    rows = []
    for seed, args in zip(SEEDS, jobs):
        print(f'[{seed}] checking fixed-checkpoint evaluation...', flush=True)
        if not args.output.exists():
            if summary_only:
                raise FileNotFoundError(args.output)
            with contextlib.redirect_stdout(io.StringIO()):
                core.evaluate_run(args, train.METHOD, audit, comparison=paired_test, device=device)
        row = collect(args)
        rows.append(row)
        print(f"[{seed}] round={row['selected_round']}, AvgAcc={row['test']['avg_acc']:.2%}, "
              f"WGA={row['test']['wga']:.2%}, joint minus head WGA="
              f"{row['delta_pp']['joint_minus_head']['wga']:+.3f} pp", flush=True)
    report = summarize(rows)
    target = BASE / 'head_only_paired_v1.json'
    if target.exists():
        if read(target) != report:
            raise ValueError(f'Preserving different summary: {target}')
    else:
        save(target, report)
    print('Saved:', target)
    print(json.dumps(report, allow_nan=False))
    print('PASS: three fixed checkpoints and paired 2x2 ablation verified')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-only', action='store_true', help='Only verify completed evaluations')
    run_all(parser.parse_args().summary_only)
