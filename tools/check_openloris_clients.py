"""Generate and verify the paired three-client OpenLORIS pilot partitions."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.openloris_clients import SCENARIOS, split_openloris_pilot
from src.datasets.openloris_pilot import OpenLORISPilot


REPO = Path(__file__).resolve().parents[1]
GROUPS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def verify(train, plan, scenario):
    owners = {}
    counts = []
    exposures = []
    for client, subset in enumerate(split_openloris_pilot(train, plan, scenario)):
        groups = Counter()
        instances = Counter()
        for indices, _, (labels, attrs) in DataLoader(subset, batch_size=32):
            for i, y, a in zip(indices.tolist(), labels.tolist(), attrs.tolist()):
                row = train.rows[i]
                if i in owners or (y, a) != (int(row["y"]), int(row["a"])):
                    raise ValueError(f"Duplicate index or incorrect labels: {scenario}, {i}")
                owners[i] = client
                groups[y, a] += 1
                instances[row["instance"]] += 1
        four = [groups[k] for k in GROUPS]
        if min(four) == 0:
            raise ValueError(f"Empty class-light cell: {scenario}, {client}")
        counts.append(four)
        exposures.append(instances)
    if set(owners) != set(range(len(train))):
        raise ValueError(f"Training indices not fully covered: {scenario}")
    return owners, counts, exposures


def main(args):
    torch.set_num_threads(1)
    train = OpenLORISPilot(args.root, args.manifest, "train")
    with args.manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    paths = {r["relative_path"] for r in train.rows}
    objects = {r["instance"] for r in train.rows}
    holdout = [r for r in rows if r["pilot_split"] in ("val", "test")]
    if (len(paths) != len(train) or any(r["relative_path"] in paths or
            r["instance"] in objects for r in holdout)):
        raise ValueError("Duplicate paths or overlap with validation/test")
    results = {s: verify(train, args.plan, s) for s in SCENARIOS}
    base, control_counts, control_instances = results["balanced"]
    opposed, biased_counts, biased_instances = results["opposed"]
    if control_instances != biased_instances:
        raise ValueError("Per-client object exposure differs")
    for before, after in zip(control_counts, biased_counts):
        if before[0] != before[1] or before[2] != before[3]:
            raise ValueError("Control is not balanced within class")
        if any(sum(before[i] for i in group) != sum(after[i] for i in group)
               for group in ((0, 1), (2, 3), (0, 2), (1, 3))):
            raise ValueError("Per-client class or lighting totals changed")
    contrasts = [b0 / (b0 + b1) - w0 / (w0 + w1) for b0, b1, w0, w1 in biased_counts]
    if not (contrasts[0] > 0 > contrasts[1] and contrasts[2] == 0):
        raise ValueError("Expected opposing biases and a balanced client")
    changed = [r for i, r in enumerate(train.rows) if base[i] != opposed[i]]
    if any((base[i] == 2) != (opposed[i] == 2) for i in base):
        raise ValueError("Neutral client membership changed")

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "train_clients.csv",
              ("train_index", "relative_path", "balanced_client", "opposed_client"),
              ((i, r["relative_path"], base[i], opposed[i]) for i, r in enumerate(train.rows)))
    summary = []
    for scenario, (_, counts, _) in results.items():
        for cid, cells in enumerate(counts):
            summary.append((scenario, cid, *cells, sum(cells)))
    write_csv(args.output / "client_counts.csv",
              ("scenario", "client", "bottle_strong", "bottle_weak", "bowl_strong", "bowl_weak", "total"),
              summary)
    report = {"manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "training_images": len(paths), "excluded_holdout_frames": len(holdout),
              "training_instances": sorted(objects), "changed_owner_frames": len(changed),
              "changed_segments": sorted({(r["instance"], int(r["source_segment"])) for r in changed}),
              "instances_per_client_in_both_scenarios": control_instances,
              "opposed_strong_fraction_bottle_minus_bowl": contrasts,
              "global_counts_00_01_10_11": [sum(col) for col in zip(*control_counts)]}
    (args.output / "partition_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for line in summary:
        print(*line)
    print("Frames reassigned:", len(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "datasets/openloris_pilot")
    parser.add_argument("--manifest", type=Path, default=REPO / "conf/openloris/pilot_manifest.csv")
    parser.add_argument("--plan", type=Path, default=REPO / "conf/openloris/client_segments.csv")
    parser.add_argument("--output", type=Path, default=REPO / "results/openloris_pilot_clients")
    main(parser.parse_args())
