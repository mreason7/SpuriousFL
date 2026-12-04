"""Verify all pilot files and save the four-group batch actually read by PyTorch."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_pil_image

from src.datasets.openloris_pilot import OpenLORISPilot


REPO = Path(__file__).resolve().parents[1]
GROUPS = [(0, 0), (0, 1), (1, 0), (1, 1)]
EXPECTED = {"train": [412, 412, 618, 618], "val": [206] * 4, "test": [24] * 4}


def check_labels(split, row):
    source, factor, segment, obj, _ = row["relative_path"].split("/")
    category = obj.rsplit("_", 1)[0]
    y = {"bottle": 0, "bowl": 1}[category]
    segment_number = int(segment.removeprefix("segment"))
    a = {1: 0, 2: 0, 3: 0, 7: 1, 8: 1, 9: 1}[segment_number]
    expected = ("test" if split == "test" else "train", "illumination",
                "segment" + row["source_segment"], row["instance"], row["category"],
                int(row["y"]), int(row["a"]), row["light"])
    actual = (source, factor, segment, obj, category, y, a, ("strong", "weak")[a])
    if actual != expected:
        raise ValueError(row)
    return y, a


def run(args):
    torch.set_num_threads(1)
    groups_seen = {}
    objects = defaultdict(set)
    content = defaultdict(set)
    file_paths = set()
    pixels = Counter()
    examples = {}
    files_digest = hashlib.sha256()
    report = {"manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "splits": {}}
    for split, expected in EXPECTED.items():
        dataset = OpenLORISPilot(args.root, args.manifest, split)
        for i, row in enumerate(dataset.rows):
            group = check_labels(split, row)
            path = row["relative_path"]
            if path in file_paths:
                raise ValueError(f"Repeated file: {path}")
            file_paths.add(path)
            objects[split].add(row["instance"])
            source = args.root / path
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            files_digest.update(f"{path}\t{digest}\n".encode())
            with Image.open(source) as image:
                pixels[(image.width, image.height, image.mode)] += 1
                rgb = image.convert("RGB")
                h = hashlib.sha256(f"{rgb.size}:".encode())
                h.update(rgb.tobytes())
                content[split].add(h.digest())
            if split == "train":
                examples.setdefault(group, i)

        counts = Counter()
        read = 0
        for indices, images, (y, a) in DataLoader(dataset, batch_size=16, shuffle=False):
            if images.shape[1:] != (3, 224, 224) or images.dtype != torch.float32:
                raise ValueError(f"Invalid image batch for {split}")
            if indices.tolist() != list(range(read, read + len(indices))):
                raise ValueError(f"Unexpected indices for {split}")
            truth = [(int(dataset.rows[i]["y"]), int(dataset.rows[i]["a"])) for i in indices.tolist()]
            labels = list(zip(y.tolist(), a.tolist()))
            if labels != truth or y.dtype != torch.int64 or a.dtype != torch.int64:
                raise ValueError(f"Invalid labels for {split}")
            counts.update(labels)
            read += len(indices)
        groups_seen[split] = [counts[g] for g in GROUPS]
        if groups_seen[split] != expected or read != sum(expected):
            raise ValueError(f"Unexpected counts: {split}, {counts}")
        report["splits"][split] = {"images": read, "instances": sorted(objects[split]),
                                   "counts_00_01_10_11": groups_seen[split]}
        print(split, read, groups_seen[split], flush=True)

    overlap = {}
    for left, right in combinations(EXPECTED, 2):
        shared_objects = sorted(objects[left] & objects[right])
        shared_pixels = len(content[left] & content[right])
        overlap[f"{left}-{right}"] = {"instances": shared_objects, "identical_RGB": shared_pixels}
        if shared_objects or shared_pixels:
            raise ValueError(f"Cross-split overlap: {left}, {right}, {overlap}")
    dataset = OpenLORISPilot(args.root, args.manifest, "train")
    loader = DataLoader(dataset, batch_sampler=[[examples[g] for g in GROUPS]])
    indices, batch, (y, a) = next(iter(loader))
    labels = list(zip(y.tolist(), a.tolist()))
    if labels != GROUPS:
        raise ValueError("Preview batch labels differ from expected groups")
    sheet = Image.new("RGB", (480, 552), "white")
    draw = ImageDraw.Draw(sheet)
    sources = []
    for j, i in enumerate(indices.tolist()):
        r = dataset.rows[i]
        x0, y0 = 8 + (j % 2) * 240, 8 + (j // 2) * 276
        sheet.paste(to_pil_image(batch[j]), (x0, y0))
        draw.text((x0, y0 + 229), f"{r['instance']} | {r['light']} | y={r['y']}, a={r['a']}", fill="black")
        draw.text((x0, y0 + 245), f"segment {r['source_segment']} | index {i}", fill="black")
        sources.append(r)
    report.update({"cross_split_overlap": overlap, "ordered_path_sha256_digest": files_digest.hexdigest(),
                   "native_image_formats": {str(k): v for k, v in pixels.items()},
                   "batch": {"shape": list(batch.shape), "dtype": str(batch.dtype),
                             "split": "train", "indices": indices.tolist(), "y": y.tolist(),
                             "a": a.tolist(), "sources": sources}, "torch": str(torch.__version__)})
    args.output.mkdir(parents=True, exist_ok=True)
    sheet.save(args.output / "four_groups.jpg", quality=94)
    (args.output / "reading_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Verified", len(file_paths), "images;", tuple(batch.shape), labels, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO / "datasets/openloris_pilot")
    parser.add_argument("--manifest", type=Path, default=REPO / "conf/openloris/pilot_manifest.csv")
    parser.add_argument("--output", type=Path, default=REPO / "results/openloris_pilot_reading")
    run(parser.parse_args())
