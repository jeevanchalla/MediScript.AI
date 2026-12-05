"""
load_dataset.py
----------------
Loads the Kaggle "Doctor's Handwritten Prescription BD Dataset" into
(image_path, medicine_name) pairs ready for CRNN training.

Dataset:
https://www.kaggle.com/datasets/mamun1113/doctors-handwritten-prescription-bd-dataset

You do NOT need to rename or move anything. Unzip the dataset anywhere
inside the project folder (for example straight into the project root, or
into the data/ folder) and this script finds the label files and images by
itself, so it works no matter what the exact folder/file names are.

If your dataset lives OUTSIDE the project folder, set the environment
variable DATASET_DIR to its path before running, e.g. in PowerShell:
    $env:DATASET_DIR = "D:\\datasets\\Doctor's Handwritten Prescription BD Dataset"

Run a quick check from the project root with:
    python data/load_dataset.py
"""

import os
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
LABEL_EXTS = (".csv", ".xlsx", ".xls")

# Folders we never search (our own code, virtual environments, etc.)
SKIP_DIRS = {
    ".git", "venv", ".venv", "env", "__pycache__", "node_modules",
    "model", "nlp", "chatbot", "preprocessing", "sample_data",
    "detector", "detector_data", "tools", "lexicon", "data_extra", "fonts", "runs",
}

# A split is recognised by its name appearing at the START of a folder or
# file name: Training/training_words/training_labels.csv -> "train", etc.
SPLIT_KEYWORDS = {"train": "train", "val": "val", "test": "test"}

_cache = {}  # scanning the folder tree once is enough


def _split_of(relative_path: str):
    """Which split ('train'/'val'/'test') does this path belong to, if any?"""
    parts = relative_path.replace("\\", "/").lower().split("/")
    for split, keyword in SPLIT_KEYWORDS.items():
        if any(part.startswith(keyword) for part in parts):
            return split
    return None


def _scan():
    """Walk the dataset folder once and remember every label file and image."""
    if "scan" in _cache:
        return _cache["scan"]

    root = os.environ.get("DATASET_DIR") or PROJECT_ROOT
    label_files = {"train": [], "val": [], "test": []}
    images_by_split = {"train": {}, "val": {}, "test": {}}
    images_any = {}

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS]
        for name in filenames:
            full = os.path.join(dirpath, name)
            rel = os.path.relpath(full, root)
            split = _split_of(rel)
            lower = name.lower()

            if lower.endswith(LABEL_EXTS) and split:
                label_files[split].append(full)
            elif lower.endswith(IMAGE_EXTS):
                images_any.setdefault(lower, full)
                if split:
                    images_by_split[split].setdefault(lower, full)

    _cache["scan"] = (root, label_files, images_by_split, images_any)
    return _cache["scan"]


def _read_table(path: str) -> pd.DataFrame:
    if path.lower().endswith(".csv"):
        try:
            return pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin-1")
    return pd.read_excel(path)  # needs: pip install openpyxl


def _find_column(df: pd.DataFrame, keyword: str):
    """
    Find a column whose name contains `keyword`, case-insensitive
    (IMAGE vs image_filename, MEDICINE_NAME vs medicine_name, etc.).
    """
    for col in df.columns:
        if keyword.lower() in str(col).lower():
            return col
    return None


def _no_data_error(split: str, root: str, label_files: dict, images_any: dict):
    return FileNotFoundError(
        f"Could not find the '{split}' labels file.\n"
        f"  Searched in: {root}\n"
        f"  Label files found: { {k: len(v) for k, v in label_files.items()} }\n"
        f"  Image files found (all splits): {len(images_any)}\n"
        "  Fix: unzip the dataset somewhere INSIDE the project folder "
        "(or set the DATASET_DIR environment variable to its location), "
        "then run again."
    )


def load_label_table(split: str) -> pd.DataFrame:
    """
    Returns the raw labels table (a DataFrame) for one split. Picks the first
    label file for that split that actually has image + medicine columns.
    """
    root, label_files, _, images_any = _scan()
    for path in label_files[split]:
        try:
            df = _read_table(path)
        except Exception:
            continue
        if _find_column(df, "image") is not None and _find_column(df, "medicine") is not None:
            return df
    raise _no_data_error(split, root, label_files, images_any)


def load_split(split: str):
    """Returns a list of (image_path, medicine_name) tuples for one split."""
    root, label_files, images_by_split, images_any = _scan()
    df = load_label_table(split)

    image_col = _find_column(df, "image")
    medicine_col = _find_column(df, "medicine")

    samples = []
    missing = 0
    for _, row in df.iterrows():
        raw_name = os.path.basename(str(row[image_col]).strip()).lower()
        candidates = [raw_name] if raw_name.endswith(IMAGE_EXTS) else [raw_name + ext for ext in IMAGE_EXTS]

        image_path = None
        for candidate in candidates:
            image_path = images_by_split[split].get(candidate) or images_any.get(candidate)
            if image_path:
                break

        if image_path is None:
            missing += 1
            continue
        samples.append((image_path, str(row[medicine_col]).strip()))

    if not samples:
        raise FileNotFoundError(
            f"Found the '{split}' labels file, but none of its {len(df)} image "
            f"names matched an image file under {root}. "
            f"Image files found in total: {len(images_any)}."
        )
    if missing:
        print(f"[load_dataset] warning: {missing} '{split}' rows had no matching image file and were skipped.")
    return samples


if __name__ == "__main__":
    root, label_files, _, images_any = _scan()
    print("Searching in:", root)
    print("Label files found:", {k: [os.path.relpath(p, root) for p in v] for k, v in label_files.items()})
    print("Image files found:", len(images_any))

    train = load_split("train")
    val = load_split("val")
    test = load_split("test")
    print(f"train: {len(train)} samples | val: {len(val)} | test: {len(test)}")
    print("example sample:", train[0])
