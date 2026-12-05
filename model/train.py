"""
train.py
--------
Trains the CRNN on the Kaggle "Doctor's Handwritten Prescription BD
Dataset" using CTC loss, so the model learns to READ the text in each
word image (character by character) rather than just picking from a
fixed list of 78 classes. That's what lets it generalize to the fuzzy
matching stage instead of being locked to exact training labels.

Run with:  python -m model.train
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import Dataset, DataLoader

from data.load_dataset import load_split
from data.extra_data import load_extra_samples
from data.synthetic import load_synthetic_samples
from preprocessing.image_preprocessing import preprocess_image
from model.crnn_model import CRNN

BLANK_IDX = 0
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
CHECKPOINT_PATH = "crnn_checkpoint.pth"

# v2: more vocabulary. Real crops you labelled (tools/label_crops.py) are used
# fully; synthetic images are capped so they cannot drown out real handwriting.
USE_EXTRA_REAL = True
USE_SYNTHETIC = True
MAX_SYNTHETIC = 4000


def build_vocab(samples):
    """Builds a character-level vocabulary from every label in the training set,
    PLUS all standard letters and digits so the model can represent any
    medicine name — not just the ones in the training data."""
    # Always include the full alphabet + digits + common punctuation
    base_chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -")
    data_chars = {ch for _, label in samples for ch in label}
    chars = sorted(base_chars | data_chars)
    char_to_idx = {ch: i + 1 for i, ch in enumerate(chars)}  # 0 is reserved for blank
    idx_to_char = {i + 1: ch for i, ch in enumerate(chars)}
    return char_to_idx, idx_to_char


def encode_label(label: str, char_to_idx: dict):
    return [char_to_idx[ch] for ch in label if ch in char_to_idx]


class PrescriptionWordDataset(Dataset):
    def __init__(self, samples, char_to_idx):
        self.samples = samples
        self.char_to_idx = char_to_idx

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, label = self.samples[idx]
        image = preprocess_image(image_path)
        target = torch.tensor(encode_label(label, self.char_to_idx), dtype=torch.long)
        return image, target


def collate_fn(batch):
    """
    CTCLoss wants targets concatenated (not padded) plus each sample's true
    target length, since labels are different lengths within a batch.
    """
    images, targets = zip(*batch)
    images = torch.stack(images)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    targets_concat = torch.cat(targets)
    return images, targets_concat, target_lengths


def run_epoch(model, loader, criterion, optimizer, device, train_mode: bool):
    model.train() if train_mode else model.eval()
    total_loss = 0.0
    context = torch.enable_grad() if train_mode else torch.no_grad()
    with context:
        for images, targets, target_lengths in loader:
            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            if train_mode:
                optimizer.zero_grad()

            outputs = model(images)  # (seq_len, batch, num_classes)
            seq_len, batch_size, _ = outputs.shape
            input_lengths = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)

            loss = criterion(outputs, targets, input_lengths, target_lengths)

            if train_mode:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
    return total_loss / len(loader)


def train():
    train_samples = load_split("train")
    val_samples = load_split("val")   # validation stays the ORIGINAL data, so losses stay comparable

    n_original = len(train_samples)
    if USE_EXTRA_REAL:
        train_samples += load_extra_samples()
    n_real = len(train_samples)
    if USE_SYNTHETIC:
        train_samples += load_synthetic_samples(limit=MAX_SYNTHETIC)
    print(f"Training samples: {n_original} original + {n_real - n_original} extra real "
          f"+ {len(train_samples) - n_real} synthetic")

    char_to_idx, idx_to_char = build_vocab(train_samples)
    num_classes = len(char_to_idx) + 1
    print(f"Vocabulary size: {len(char_to_idx)} characters -> {num_classes} classes (incl. blank)")

    train_ds = PrescriptionWordDataset(train_samples, char_to_idx)
    val_ds = PrescriptionWordDataset(val_samples, char_to_idx)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CRNN(num_classes=num_classes).to(device)
    criterion = torch.nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train_mode=True)
        val_loss = run_epoch(model, val_loader, criterion, optimizer, device, train_mode=False)
        print(f"Epoch {epoch}/{EPOCHS} - train loss: {train_loss:.4f} | val loss: {val_loss:.4f}")

    torch.save(
        {"model_state": model.state_dict(), "char_to_idx": char_to_idx, "idx_to_char": idx_to_char},
        CHECKPOINT_PATH,
    )
    print(f"Saved checkpoint to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train()
