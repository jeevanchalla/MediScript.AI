"""
medicine_detector.py
--------------------
The missing FIRST stage of the pipeline: finding where the medicine names
are on a FULL prescription photo, so the CRNN can read each one.

Your Dataset.zip (200 prescription photos + YOLO-format boxes, 1,086
medicine boxes) is exactly the training data for this stage.

Commands (run from the project root):
    python -m detector.medicine_detector prepare  [dataset_dir]
    python -m detector.medicine_detector train    [dataset_dir] [epochs]
    python -m detector.medicine_detector test     <prescription_image>

Training needs:  pip install ultralytics
The trained weights are copied to  detector/medicine_box.pt  and the app
picks them up automatically.
"""

import os
import random
import shutil
import sys

from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_WEIGHTS = os.path.join(PROJECT_ROOT, "detector", "medicine_box.pt")
YOLO_WORK_DIR = os.path.join(PROJECT_ROOT, "detector_data", "yolo")


# ----------------------------------------------------------------------
# Reading the dataset's YOLO labels
# ----------------------------------------------------------------------

def find_dataset(dataset_dir=None):
    """Locate the folder that contains both  images/  and  labels/ ."""
    roots = [dataset_dir] if dataset_dir else [os.path.join(PROJECT_ROOT, "detector_data"), PROJECT_ROOT]
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, _ in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in (".git", "venv", ".venv", "__pycache__", "yolo", "runs")]
            if "images" in dirnames and "labels" in dirnames:
                return dirpath
    raise FileNotFoundError(
        "Could not find a folder containing 'images' and 'labels'. "
        "Unzip Dataset.zip inside the project (e.g. into detector_data/) "
        "or pass the folder path as an argument."
    )


def yolo_to_boxes(label_path, width, height):
    """YOLO lines 'cls xc yc w h' (normalised) -> [(x1, y1, x2, y2)] in pixels."""
    boxes = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                _, xc, yc, w, h = (float(p) for p in parts)
            except ValueError:
                continue
            x1 = max(0, int((xc - w / 2) * width))
            y1 = max(0, int((yc - h / 2) * height))
            x2 = min(width, int((xc + w / 2) * width))
            y2 = min(height, int((yc + h / 2) * height))
            if x2 - x1 > 3 and y2 - y1 > 3:
                boxes.append((x1, y1, x2, y2))
    return boxes


def crop_box(image, box, pad=0.06):
    """Crop one box with a little padding (handwriting often touches the edge)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    px, py = int(w * pad), int(h * pad * 2)
    return image.crop((
        max(0, x1 - px), max(0, y1 - py),
        min(image.width, x2 + px), min(image.height, y2 + py),
    ))


def iter_ground_truth_crops(dataset_dir=None):
    """Yield (image_id, index, PIL crop) for every labelled box in the dataset."""
    root = find_dataset(dataset_dir)
    image_dir, label_dir = os.path.join(root, "images"), os.path.join(root, "labels")
    for fname in sorted(os.listdir(image_dir), key=lambda n: (len(n), n)):
        stem, ext = os.path.splitext(fname)
        if ext.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        label_path = os.path.join(label_dir, stem + ".txt")
        if not os.path.exists(label_path):
            continue
        image = Image.open(os.path.join(image_dir, fname)).convert("RGB")
        boxes = yolo_to_boxes(label_path, *image.size)
        boxes.sort(key=lambda b: (b[1], b[0]))
        for i, box in enumerate(boxes):
            yield stem, i, crop_box(image, box)


# ----------------------------------------------------------------------
# Preparing + training
# ----------------------------------------------------------------------

def prepare_dataset(dataset_dir=None, val_fraction=0.2, seed=42):
    """Build a YOLO train/val folder + data.yaml. All boxes become class 0 'medicine'."""
    root = find_dataset(dataset_dir)
    image_dir, label_dir = os.path.join(root, "images"), os.path.join(root, "labels")

    pairs = []
    for fname in os.listdir(image_dir):
        stem, ext = os.path.splitext(fname)
        if ext.lower() in (".jpg", ".jpeg", ".png") and os.path.exists(os.path.join(label_dir, stem + ".txt")):
            pairs.append((fname, stem))
    if not pairs:
        raise FileNotFoundError(f"No image/label pairs found under {root}")

    random.Random(seed).shuffle(pairs)
    n_val = max(1, int(len(pairs) * val_fraction))
    splits = {"val": pairs[:n_val], "train": pairs[n_val:]}

    if os.path.isdir(YOLO_WORK_DIR):
        shutil.rmtree(YOLO_WORK_DIR)
    for split, items in splits.items():
        os.makedirs(os.path.join(YOLO_WORK_DIR, "images", split))
        os.makedirs(os.path.join(YOLO_WORK_DIR, "labels", split))
        for fname, stem in items:
            shutil.copy2(os.path.join(image_dir, fname), os.path.join(YOLO_WORK_DIR, "images", split, fname))
            lines = []
            with open(os.path.join(label_dir, stem + ".txt"), encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        lines.append("0 " + " ".join(parts[1:]))   # remap class id -> 0
            with open(os.path.join(YOLO_WORK_DIR, "labels", split, stem + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")

    yaml_path = os.path.join(YOLO_WORK_DIR, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {YOLO_WORK_DIR.replace(os.sep, '/')}\n")
        f.write("train: images/train\nval: images/val\nnames:\n  0: medicine\n")
    print(f"[detector] {len(splits['train'])} train / {len(splits['val'])} val images -> {yaml_path}")
    return yaml_path


def train_detector(dataset_dir=None, epochs=60, imgsz=640, base_weights="yolov8n.pt"):
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Training needs ultralytics:  pip install ultralytics")

    yaml_path = prepare_dataset(dataset_dir)
    model = YOLO(base_weights)   # downloads the small pretrained model on first use
    model.train(
        data=yaml_path, epochs=epochs, imgsz=imgsz, batch=8, patience=20,
        project=os.path.join(PROJECT_ROOT, "detector_data", "runs"),
        name="medicine_box", exist_ok=True,
    )
    best = os.path.join(str(model.trainer.save_dir), "weights", "best.pt")
    shutil.copy2(best, DEFAULT_WEIGHTS)
    print(f"[detector] saved weights -> {DEFAULT_WEIGHTS}")


# ----------------------------------------------------------------------
# Inference
# ----------------------------------------------------------------------

def weights_available(path=None):
    return os.path.exists(path or DEFAULT_WEIGHTS)


class MedicineDetector:
    """Finds medicine-name boxes on a full prescription image."""

    def __init__(self, weights=None):
        from ultralytics import YOLO
        self.model = YOLO(weights or DEFAULT_WEIGHTS)

    def detect(self, image, conf=0.25, imgsz=640):
        """Returns [{'box': (x1,y1,x2,y2), 'conf': float}] in reading order (top to bottom)."""
        result = self.model.predict(image.convert("RGB"), conf=conf, imgsz=imgsz, verbose=False)[0]
        found = []
        for xyxy, score in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = (int(v) for v in xyxy)
            found.append({"box": (x1, y1, x2, y2), "conf": float(score)})
        found.sort(key=lambda d: (d["box"][1] + d["box"][3]) / 2)
        return found


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "prepare":
        prepare_dataset(sys.argv[2] if len(sys.argv) > 2 else None)
    elif command == "train":
        train_detector(
            sys.argv[2] if len(sys.argv) > 2 else None,
            int(sys.argv[3]) if len(sys.argv) > 3 else 60,
        )
    elif command == "test" and len(sys.argv) > 2:
        img = Image.open(sys.argv[2])
        for d in MedicineDetector().detect(img):
            print(d)
    else:
        print(__doc__)
