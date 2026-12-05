"""
synthetic.py
------------
Generates synthetic word images for medicine names that have NO real
handwriting examples, so the CRNN sees many more spellings/letter
combinations than the 78 names in the Kaggle dataset.

Honest limits: synthetic handwriting-style fonts are NOT real handwriting.
They help the model learn new letter sequences, but real crops (see
tools/label_crops.py) matter more. Use both.

Usage (project root):
    python -m data.synthetic --max-names 1500 --per-name 3

Fonts: uses handwriting-style fonts if it finds them (Windows: Ink Free,
Segoe Script, Lucida Handwriting). You can also drop any .ttf files into
a  fonts/  folder in the project - more variety = better.
"""

import argparse
import csv
import glob
import os
import random
import zlib

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYN_DIR = os.path.join(PROJECT_ROOT, "data_extra", "synthetic")
SYN_LABELS = os.path.join(SYN_DIR, "labels.csv")

_HANDWRITING_HINTS = ("inkfree", "segoesc", "lhandw", "bradhitc", "brushsci", "mvboli",
                      "comic", "script", "hand", "kalam", "caveat", "marker")


def find_fonts():
    dirs = [os.path.join(PROJECT_ROOT, "fonts"),
            r"C:\Windows\Fonts", "/Library/Fonts", "/System/Library/Fonts",
            "/usr/share/fonts", os.path.expanduser("~/.fonts")]
    all_fonts = []
    for d in dirs:
        all_fonts += glob.glob(os.path.join(d, "**", "*.ttf"), recursive=True)
        all_fonts += glob.glob(os.path.join(d, "**", "*.TTF"), recursive=True)
    hand = [f for f in all_fonts if any(h in os.path.basename(f).lower() for h in _HANDWRITING_HINTS)]
    if hand:
        return hand
    if all_fonts:
        print("[synthetic] no handwriting-style fonts found - falling back to ordinary fonts "
              "(add .ttf handwriting fonts to a fonts/ folder for better results)")
        return all_fonts[:8]
    raise RuntimeError("No .ttf fonts found. Put some in a fonts/ folder.")


def render_word(text, font_path, rng):
    size = rng.randint(36, 60)
    font = ImageFont.truetype(font_path, size)
    left, top, right, bottom = font.getbbox(text)
    w, h = right - left + 30, bottom - top + 30
    paper = rng.randint(215, 255)
    img = Image.new("L", (w, h), paper)
    ImageDraw.Draw(img).text((15 - left, 15 - top), text, font=font, fill=rng.randint(10, 90))

    img = img.rotate(rng.uniform(-4, 4), expand=True, fillcolor=paper, resample=Image.BICUBIC)
    shear = rng.uniform(-0.25, 0.25)
    img = img.transform(img.size, Image.AFFINE, (1, shear, 0, 0, 1, 0), fillcolor=paper, resample=Image.BICUBIC)
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    arr = np.asarray(img, dtype=np.float32)
    arr += np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(2, 9), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGB")


def generate(names, per_name=3, seed=0):
    rng = random.Random(seed)
    fonts = find_fonts()
    os.makedirs(SYN_DIR, exist_ok=True)
    rows = []
    for name in names:
        for k in range(per_name):
            font = rng.choice(fonts)
            try:
                img = render_word(name, font, rng)
            except Exception:
                continue          # a font without some glyph - skip that sample
            fname = f"syn_{zlib.crc32(name.encode('utf-8'))}_{k}.png"
            img.save(os.path.join(SYN_DIR, fname))
            rows.append((fname, name))
    with open(SYN_LABELS, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "medicine_name"])
        writer.writerows(rows)
    print(f"[synthetic] wrote {len(rows)} images for {len(names)} names -> {SYN_DIR}")
    return len(rows)


def load_synthetic_samples(limit=None):
    samples = []
    if not os.path.exists(SYN_LABELS):
        return samples
    with open(SYN_LABELS, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            path = os.path.join(SYN_DIR, row["image"])
            if os.path.exists(path):
                samples.append((path, row["medicine_name"]))
    if limit and len(samples) > limit:
        samples = random.Random(0).sample(samples, limit)
    return samples


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-names", type=int, default=1500)
    ap.add_argument("--per-name", type=int, default=3)
    args = ap.parse_args()

    from nlp.medicine_db import get_medicine_db
    all_names = [n for n in get_medicine_db() if n.replace(" ", "").isalnum() and 3 <= len(n) <= 24]
    random.Random(1).shuffle(all_names)
    generate(all_names[: args.max_names], args.per_name)
