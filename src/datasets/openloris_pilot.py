"""Read the instance-disjoint, binary-illumination OpenLORIS pilot."""
import csv
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms.functional import normalize as imagenet_normalize, to_tensor

from src.datasets.dataset_utils import SubpopDataset


class OpenLORISPilot(Dataset, SubpopDataset):
    """Return (split-local index, RGB tensor, (object class, lighting))."""

    def __init__(self, root, manifest, split, input_size=224, normalize=False):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if input_size <= 0:
            raise ValueError("input_size must be positive")
        self.root = Path(root)
        self.input_size = input_size
        self.normalize = normalize
        with Path(manifest).open(encoding="utf-8-sig", newline="") as file:
            self.rows = [r for r in csv.DictReader(file) if r["pilot_split"] == split]
        if not self.rows:
            raise ValueError(f"No samples for split {split} in {manifest}")
        for row in self.rows:
            path = Path(row["relative_path"])
            if path.is_absolute() or path.drive or ".." in path.parts or "\\" in row["relative_path"]:
                raise ValueError(f"Invalid relative image path: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["relative_path"]) as image:
            # Keep the full field of view and aspect ratio for visual inspection.
            rgb = ImageOps.pad(image.convert("RGB"), (self.input_size, self.input_size),
                               method=Image.Resampling.BILINEAR, color=(0, 0, 0))
        x = to_tensor(rgb)
        if self.normalize:
            x = imagenet_normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        return index, x, (int(row["y"]), int(row["a"]))
