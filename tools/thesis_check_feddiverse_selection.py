"""Audit every planned legacy FedDiverse selection before starting training."""
import argparse
import ast
import json
import subprocess
import sys
import warnings
from importlib.metadata import version
from pathlib import Path

from thesis_train_fedavg import derived_seed, digest


def load_legacy_selector(source):
    """Compile the original two functions unchanged, without unrelated optional imports."""
    import numpy as np
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    names = {'select_3_clients', 'select_noreplacement'}
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {f.name for f in functions} != names or len(functions) != 2:
        raise ValueError('Legacy selector source functions not found uniquely')
    module = ast.Module(body=functions, type_ignores=[])
    namespace = {'np': np}
    exec(compile(module, str(source), 'exec'), namespace)
    return namespace['select_noreplacement']


def validate_selection(values, count, num_clients):
    import numbers
    if len(values) != count:
        raise ValueError(f'Expected {count} clients, got {len(values)}')
    if any(isinstance(c, bool) or not isinstance(c, numbers.Integral) for c in values):
        raise ValueError('Noninteger client index')
    result = [int(c) for c in values]
    if any(c < 0 or c >= num_clients for c in result):
        raise ValueError('Client index out of range')
    if len(set(result)) != count:
        raise ValueError(f'Duplicate selected clients: {result}')
    return result


def run_selector(selector, matrix, seed):
    import numpy as np
    old_state = np.random.get_state()
    try:
        np.random.seed(seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', RuntimeWarning)
            # Internal suppression in the original source is preserved.
            selected = selector(matrix.copy(), 9)
        return selected, [str(w.message) for w in caught]
    finally:
        np.random.set_state(old_state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dht-dir', type=Path, required=True)
    parser.add_argument('--reference-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}')
    import numpy as np
    if version('numpy') != '1.26.4':
        raise ValueError('Selection protocol requires numpy 1.26.4')
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from src import corr
    def read_json(path):
        return json.loads(path.read_text(encoding='utf-8-sig'))
    dht, ref = args.dht_dir, args.reference_dir
    prep, reference = read_json(dht / 'summary.json'), read_json(ref / 'summary.json')
    cfg = read_json(ref / 'config.json')
    records = read_json(dht / 'client_dht.json')
    if (prep['status'] != 'PASS' or prep['complete'] is not True or prep['smoke_only'] is not False
            or prep['clients_estimated'] != 30 or prep['seed'] != cfg['seed']):
        raise ValueError('A complete 30-client DHT preparation is required')
    if (cfg['protocol'] != 'thesis-baseline-v1' or cfg['num_clients'] != 30
            or cfg['clients_per_round'] != 9 or cfg['rounds'] != 200
            or not cfg['first_round_all_clients']):
        raise ValueError('Unsupported main-training protocol')
    if (digest(ref / 'summary.json') != prep['reference_summary_sha256']
            or digest(ref / 'config.json') != prep['config_sha256']
            or digest(ref / 'config.json') != reference['config_sha256']
            or digest(ref / 'initial.pt') != prep['initial_sha256']):
        raise ValueError('DHT and reference training provenance mismatch')
    for filename, field in [('client_dht.json', 'client_dht_sha256'), ('warmup.pt', 'warmup_sha256')]:
        if digest(dht / filename) != prep[field]:
            raise ValueError(f'DHT artifact hash mismatch: {filename}')
    if digest(repo / 'src/corr.py') != prep['legacy_source_sha256']['src/corr.py']:
        raise ValueError('DHT metric source differs from preparation')
    records.sort(key=lambda r: r['client_id'])
    if [r['client_id'] for r in records] != list(range(30)):
        raise ValueError('Missing/duplicate DHT clients')
    triplets = []
    for r in records:
        counts = np.asarray(r['estimated_matrix'])
        if (counts.shape != (2, 2) or not np.issubdtype(counts.dtype, np.integer)
                or (counts < 0).any() or counts.sum() != r['n_train'] or (counts.sum(1) == 0).any()):
            raise ValueError('Invalid estimated joint counts')
        recalculated = [float(f(counts)) for f in (corr.SC, corr.AI, corr.CI)]
        if not np.allclose(recalculated, r['dht_SC_AI_CI'], rtol=1e-12, atol=1e-12):
            raise ValueError('Saved DHT triplet does not match its estimated matrix')
        triplets.append(recalculated)
    matrix = np.asarray(triplets, dtype=np.float64).T
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError('Nonfinite or negative DHT')
    selector_path = repo / 'src/optimizers/weighting_strategy.py'
    selector = load_legacy_selector(selector_path)
    args.output.mkdir(parents=True, exist_ok=False)
    schedule = [{'round': 1, 'clients': list(range(30)), 'rule': 'common_all_client_warmup'}]
    audits, failures = [], []
    for rnd in range(2, cfg['rounds'] + 1):
        seed = derived_seed(cfg['seed'], 'feddiverse-selection', rnd) % (2**32)
        result = {'round': rnd, 'selection_seed': seed}
        try:
            raw, numerical_warnings = run_selector(selector, matrix, seed)
            result['raw_clients'] = [int(c) for c in raw]
            selected = validate_selection(raw, 9, 30)
            repeated, repeated_warnings = run_selector(selector, matrix, seed)
            if validate_selection(repeated, 9, 30) != selected or repeated_warnings != numerical_warnings:
                raise ValueError('Selector is not reproducible with fixed input and seed')
            if numerical_warnings:
                result['warnings'] = numerical_warnings
                raise ValueError('Numerical warnings in original selector require review')
            schedule.append({'round': rnd, 'clients': sorted(selected), 'raw_selection_order': selected,
                             'selection_seed': seed})
            result['status'] = 'PASS'
        except (ValueError, FloatingPointError, IndexError, ZeroDivisionError) as exc:
            result.update(status='FAIL', error_type=type(exc).__name__, error=str(exc))
            failures.append(result)
            print(f'FAIL round {rnd}: {exc}', flush=True)
        audits.append(result)
        if rnd % 25 == 0:
            print(f'Checked rounds 2..{rnd}; failures={len(failures)}', flush=True)
    def write_json(path, data):
        path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
    write_json(args.output / 'round_audit.json', audits)
    complete = len(failures) == 0 and len(schedule) == cfg['rounds']
    # Never publish a partial or silently repaired schedule as a training input.
    selection_counts = None
    if complete:
        write_json(args.output / 'schedule.json', schedule)
        selection_counts = {str(c): sum(c in e['clients'] for e in schedule) for c in range(30)}
    report = {'status': 'PASS' if complete else 'FAIL', 'complete': complete,
              'method': 'FedDiverse_CLIP_legacy', 'seed': cfg['seed'], 'selector': 'original_select_noreplacement',
              'rounds_checked': 199, 'failed_rounds': [r['round'] for r in failures],
              'failure_details': failures, 'fallback_used': False,
              'degenerate_pivot_client_ids': prep['degenerate_pivot_client_ids'],
              'dht_row_sums_SC_AI_CI': matrix.sum(1).tolist(),
              'client_participation_counts_including_warmup': selection_counts,
              'selection_rng': 'independent np.random.seed(derived_seed(seed,feddiverse-selection,round) mod 2**32)',
              'numpy_version': version('numpy'),
              'source_extraction': 'two original AST function definitions compiled unchanged; skips unrelated imports',
              'legacy_selector_source_sha256': digest(selector_path),
              'dht_summary_sha256': digest(dht / 'summary.json'),
              'client_dht_sha256': prep['client_dht_sha256'], 'warmup_sha256': prep['warmup_sha256'],
              'reference_summary_sha256': prep['reference_summary_sha256'],
              'initial_sha256': prep['initial_sha256'], 'config_sha256': prep['config_sha256'],
              'round_audit_sha256': digest(args.output / 'round_audit.json'),
              'schedule_sha256': digest(args.output / 'schedule.json') if complete else None,
              'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=repo).strip()}
    write_json(args.output / 'summary.json', report)
    print(json.dumps(report, indent=2))
    if not complete:
        print('FAIL: original selector requires review; no training schedule published')
        raise SystemExit(2)
    print('PASS: 199 legacy selection rounds verified; 9 distinct clients per round')


if __name__ == '__main__':
    main()
