"""Apply a whole-segment client assignment to the OpenLORIS training pool."""
import csv
from collections import defaultdict

from src.datasets.dataset_utils import SubsetDataset


SCENARIOS = ("balanced", "opposed")


def split_openloris_pilot(dataset, plan, scenario):
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown client assignment: {scenario}")
    blocks = defaultdict(list)
    for index, row in enumerate(dataset.rows):
        if row["pilot_split"] != "train":
            raise ValueError("Client partitions require the training split")
        blocks[row["instance"], int(row["source_segment"])].append(index)

    clients = [[] for _ in range(3)]
    with open(plan, encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            key = row["instance"], int(row["source_segment"])
            indices = blocks.pop(key, None)
            if indices is None or len(indices) != int(row["frames"]):
                raise ValueError(f"Unexpected or repeated segment: {key}")
            client = int(row[scenario + "_client"])
            if client not in range(len(clients)):
                raise ValueError(f"Invalid client ID: {client}")
            clients[client].extend(indices)
    if blocks or any(not items for items in clients):
        raise ValueError("Incomplete client plan")
    return [SubsetDataset(dataset, sorted(items)) for items in clients]
