"""
extra_data.py
-------------
Extra REAL training examples that grow the CRNN's vocabulary beyond the
original Kaggle word dataset:

  * crops you label with  tools/label_crops.py  (from Dataset.zip)
  * crops users choose to contribute from the app (opt-in, stored locally)

Everything lives in  data_extra/  :  crops/*.png  +  labels.csv
"""

import csv
import hashlib
import os

from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRA_DIR = os.path.join(PROJECT_ROOT, "data_extra")
CROP_DIR = os.path.join(EXTRA_DIR, "crops")
LABELS_CSV = os.path.join(EXTRA_DIR, "labels.csv")


def save_example(pil_crop, label: str, source: str = "user") -> str:
    """Store one labelled word-crop. Returns the saved image path (or '' if skipped)."""
    label = " ".join((label or "").split())
    if len(label) < 2:
        return ""
    os.makedirs(CROP_DIR, exist_ok=True)

    rgb = pil_crop.convert("RGB")
    digest = hashlib.md5(rgb.tobytes()).hexdigest()[:12]
    path = os.path.join(CROP_DIR, f"extra_{digest}.png")
    rgb.save(path)

    # one row per image: re-labelling the same crop replaces the old label
    rows = {}
    if os.path.exists(LABELS_CSV):
        with open(LABELS_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[row["image"]] = row
    rows[os.path.basename(path)] = {"image": os.path.basename(path), "medicine_name": label, "source": source}
    with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "medicine_name", "source"])
        writer.writeheader()
        writer.writerows(rows.values())
    return path


def labelled_ids() -> set:
    if not os.path.exists(LABELS_CSV):
        return set()
    with open(LABELS_CSV, newline="", encoding="utf-8") as f:
        return {row["image"] for row in csv.DictReader(f)}


def load_extra_samples():
    """[(image_path, label)] - same shape as data.load_dataset.load_split()."""
    samples = []
    if not os.path.exists(LABELS_CSV):
        return samples
    with open(LABELS_CSV, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            path = os.path.join(CROP_DIR, row["image"])
            if os.path.exists(path):
                samples.append((path, row["medicine_name"]))
    return samples


if __name__ == "__main__":
    print(f"{len(load_extra_samples())} extra labelled examples in {EXTRA_DIR}")
