"""Summarize a binary FedDiverse DHT stage audit from a training checkpoint."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean


ZERO = ((0, 0), (0, 0))


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError(f"expected a nonnegative integer count, got {value!r}")
    return value


def table(value):
    if not isinstance(value, list) or len(value) != 2 or any(
        not isinstance(row, list) or len(row) != 2 for row in value
    ):
        raise ValueError(f"expected a 2-by-2 count table, got {value!r}")
    return tuple(tuple(count(x) for x in row) for row in value)


def true_counts(stage):
    return tuple(sum(row) for row in stage)


def pseudo_counts(stage):
    return tuple(sum(column) for column in zip(*stage))


def stored_matrix(metrics, prefix, *, required=True):
    keys = [f"{prefix}_{i}" for i in range(4)]
    if not required and not any(key in metrics for key in keys):
        return None
    values = [count(metrics[key]) for key in keys]
    return tuple(values[:2]), tuple(values[2:])


def pivot_orientation(stage):
    """Choose one orientation by the sign of the pivot's balanced accuracy."""
    if not all(true_counts(stage)) or not all(pseudo_counts(stage)):
        return None
    # Compare the two conditional true-positive rates by cross-multiplying.
    diagonal_advantage = stage[0][0] * stage[1][1] - stage[0][1] * stage[1][0]
    if diagonal_advantage == 0:
        return None
    return int(diagonal_advantage < 0)


def balanced_accuracy(stage, swap=0):
    totals = true_counts(stage)
    if not all(totals):
        return None
    return mean(stage[group][group ^ swap] / totals[group] for group in range(2))


def sample_accuracy(stage, swap):
    return sum(stage[group][group ^ swap] for group in range(2)) / sum(true_counts(stage))


def joint_tv(truth, estimate):
    """One shared column order for both classes, with either order allowed."""
    distance = min(
        sum(abs(truth[y][g] - estimate[y][g ^ swap]) for y in range(2) for g in range(2))
        for swap in (0, 1)
    )
    return distance / (2 * sum(map(sum, truth)))


def dht(matrix):
    total = sum(map(sum, matrix))
    joint = tuple(tuple(cell / total for cell in row) for row in matrix)
    classes = true_counts(joint)
    groups = pseudo_counts(joint)

    # Match the entropy smoothing in src/corr.py for the hard count baseline.
    class_entropy = -sum(prob * math.log(prob + 1e-9) for prob in classes)
    group_entropy = -sum(prob * math.log(prob + 1e-9) for prob in groups)
    mutual_information = max(0.0, sum(
        prob * math.log(prob / (classes[y] * groups[g]))
        for y, row in enumerate(joint)
        for g, prob in enumerate(row)
        if prob > 0
    ))
    entropy = class_entropy + group_entropy
    return {
        "SC": 2 * mutual_information / entropy if entropy else 0.0,
        "AI": 1 - group_entropy / math.log(2),
        "CI": 1 - class_entropy / math.log(2),
    }


def audit_client(metrics, manifest_truth):
    payload = json.loads(metrics["dht_stage_audit"])
    pivot = payload["pivot"]
    if type(pivot) is not int or pivot not in (0, 1):
        raise ValueError(f"invalid pivot class {pivot!r}")
    records = payload["classes"]
    if not isinstance(records, dict) or str(pivot) not in records or set(records) - {"0", "1"}:
        raise ValueError("expected binary classes including the pivot")
    biased, assigned = {}, {}
    for label in (0, 1):
        record = records.get(str(label))
        biased[label] = table(record["biased"]) if record is not None else ZERO
        assigned[label] = table(record["assigned"]) if record is not None else ZERO
        if record is not None and not sum(true_counts(biased[label])):
            raise ValueError(f"class {label} audit has no samples")
    if biased[pivot] != assigned[pivot]:
        raise ValueError("pivot assignments differ from the biased model")
    truth = tuple(true_counts(biased[label]) for label in (0, 1))
    if truth != tuple(true_counts(assigned[label]) for label in (0, 1)):
        raise ValueError("biased and assigned tables cover different true counts")
    if truth != stored_matrix(metrics, "interaction_matrix"):
        raise ValueError("audit truth differs from interaction_matrix_* (row-major)")
    if manifest_truth is not None and truth != manifest_truth:
        raise ValueError("audit truth differs from the training manifest")
    predicted = tuple(pseudo_counts(assigned[label]) for label in (0, 1))
    stored = stored_matrix(metrics, "groupsize", required=False)
    if stored is not None and predicted != stored:
        raise ValueError("assigned counts differ from groupsize_* (row-major)")
    true_dht, predicted_dht = dht(truth), dht(predicted)
    for name, value in predicted_dht.items():
        if name in metrics and not math.isclose(metrics[name], value, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError(f"assigned counts yield {name}={value}, stored value is {metrics[name]}")
    errors = {name: abs(value - true_dht[name]) for name, value in predicted_dht.items()}
    return pivot, biased, assigned, truth, predicted, stored is not None, errors


def summarize(checkpoint, expected_clients=None):
    directory = Path(checkpoint)
    clients = json.loads((directory / "client_info.json").read_text(encoding="utf-8"))
    if not isinstance(clients, dict) or not clients or set(clients) != set(map(str, range(len(clients)))):
        raise ValueError("expected a nonempty client_info.json with contiguous client IDs starting at zero")
    if expected_clients is not None and len(clients) != expected_clients:
        raise ValueError(f"expected {expected_clients} clients, got {len(clients)}")

    manifest_path = directory / "data_manifest.json"
    manifest_truth = {}
    if manifest_path.is_file():
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))["clients"]
        manifest_truth = {str(entry["cid"]): table(entry["counts"]) for entry in entries}
        if len(manifest_truth) != len(entries) or set(manifest_truth) != set(clients):
            raise ValueError("client IDs differ from the training manifest")

    rows = []
    for cid in sorted(clients, key=int):
        try:
            pivot, biased, assigned, truth, estimate, verified_prediction, errors = audit_client(
                clients[cid], manifest_truth.get(cid)
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"client {cid}: {error}") from error
        orientation = pivot_orientation(biased[pivot])
        nonpivot = 1 - pivot
        row = {
            "cid": cid,
            "pivot": pivot,
            "orientation": orientation,
            "pivot_has_both_true_groups": all(true_counts(biased[pivot])),
            "pivot_has_both_pseudo_groups": all(pseudo_counts(biased[pivot])),
            "nonpivot_samples": sum(truth[nonpivot]),
            "nonpivot_has_both_true_groups": all(truth[nonpivot]),
            "collapse": all(pseudo_counts(truth)) and not all(pseudo_counts(estimate)),
            "biased_tv": joint_tv(truth, tuple(pseudo_counts(biased[label]) for label in (0, 1))),
            "assigned_tv": joint_tv(truth, estimate),
            "verified_prediction": verified_prediction,
            **{f"{name}_error": error for name, error in errors.items()},
        }
        for stage_name, stages in (("biased", biased), ("assigned", assigned)):
            stage = stages[nonpivot]
            balanced = balanced_accuracy(stage)
            row[f"{stage_name}_free_ba"] = max(balanced, 1 - balanced) if balanced is not None else None
            row[f"{stage_name}_fixed_ba"] = balanced_accuracy(stage, orientation) if orientation is not None else None
            row[f"{stage_name}_fixed_acc"] = (
                sample_accuracy(stage, orientation)
                if orientation is not None and row["nonpivot_samples"] else None
            )
        if orientation is not None:
            row["pivot_fixed_ba"] = balanced_accuracy(biased[pivot], orientation)
        rows.append(row)
    return rows, bool(manifest_truth)


def format_mean(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return f"{mean(values):.4f} (n={len(values)})" if values else "N/A (n=0)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="directory containing client_info.json")
    parser.add_argument("--expected-clients", type=int, help="verify that every expected client is present")
    parser.add_argument("--per-client", action="store_true", help="also print the individual client diagnostics")
    args = parser.parse_args()
    try:
        rows, manifest_verified = summarize(args.checkpoint, args.expected_clients)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"DHT audit failed: {error}\n")

    n = len(rows)
    pivots = Counter(row["pivot"] for row in rows)
    eligible = sum(row["orientation"] is not None for row in rows)
    print(f"Audited clients: {n}; manifest verified: {'yes' if manifest_verified else 'not present'}")
    print(f"Verified groupsize_* against assigned counts: {sum(row['verified_prediction'] for row in rows)}/{n}")
    print(f"Pivot class counts: y0={pivots[0]}, y1={pivots[1]}; identifiable orientation: {eligible}/{n}")
    print(f"Pivot contains both true groups: {sum(row['pivot_has_both_true_groups'] for row in rows)}/{n}")
    print(f"Pivot contains both pseudo groups: {sum(row['pivot_has_both_pseudo_groups'] for row in rows)}/{n}")
    print(f"Nonpivot contains both true groups: {sum(row['nonpivot_has_both_true_groups'] for row in rows)}/{n}")
    print(f"Pivot balanced accuracy (identifiable orientations): {format_mean(rows, 'pivot_fixed_ba')}")
    print("Nonpivot stage compared on the same clients (client macro means):")
    print("  Stage     Pivot-aligned ACC   Pivot-aligned BA    Row-aligned BA")
    for stage in ("biased", "assigned"):
        results = [format_mean(rows, f"{stage}_{key}") for key in ("fixed_acc", "fixed_ba", "free_ba")]
        print(f"  {stage:<9} " + "   ".join(f"{value:<16}" for value in results))
    print(f"Joint TV after one global column alignment: biased {format_mean(rows, 'biased_tv')}; assigned {format_mean(rows, 'assigned_tv')}")
    print("Assigned DHT absolute error: " + ", ".join(
        f"{name} {format_mean(rows, f'{name}_error')}" for name in ("SC", "AI", "CI")
    ))
    print(f"Assigned single-group collapse among all clients: {sum(row['collapse'] for row in rows)}/{n}")
    if args.per_client:
        print("Client  Pivot  Swap  Nonpivot n  Biased BA  Assigned BA  Assigned TV  Collapse")
        for row in rows:
            print(f"{row['cid']:>6}  {row['pivot']:>5}  {str(row['orientation']):>4}  {row['nonpivot_samples']:>10}  "
                  f"{format_mean([row], 'biased_fixed_ba'):>9}  {format_mean([row], 'assigned_fixed_ba'):>11}  "
                  f"{row['assigned_tv']:>11.4f}  {str(row['collapse']):>8}")


if __name__ == "__main__":
    main()
