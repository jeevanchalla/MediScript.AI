"""
inference.py
------------
Loads a trained CRNN checkpoint and recognizes the text in a single
prescription word image (already segmented by your existing pipeline
step).

Also returns a rough confidence score, used by the "Confidence /
Verification" stage before the chatbot ever sees the result.

Run directly with:  python -m model.inference <checkpoint_path> <image_path>
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from preprocessing.image_preprocessing import preprocess_image
from model.crnn_model import CRNN

BLANK_IDX = 0


def ctc_greedy_decode(output, idx_to_char):
    """
    output: (seq_len, num_classes) log-probabilities for ONE image.
    Greedy CTC decoding: take the highest-probability class at each time
    step, then collapse repeated characters and drop blank tokens.
    """
    predicted_indices = output.argmax(dim=1).tolist()
    probs = output.exp()  # back to plain probabilities, for a confidence estimate

    decoded_chars = []
    confidences = []
    previous = None
    for t, idx in enumerate(predicted_indices):
        if idx != previous and idx != BLANK_IDX:
            decoded_chars.append(idx_to_char.get(idx, ""))
            confidences.append(probs[t, idx].item())
        previous = idx

    text = "".join(decoded_chars)
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
    return text, avg_confidence


def load_model(checkpoint_path: str, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    idx_to_char = checkpoint["idx_to_char"]
    num_classes = len(idx_to_char) + 1

    model = CRNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, idx_to_char, device


def recognize_word(image_path: str, model, idx_to_char, device) -> dict:
    """Returns {"text": str, "confidence": float} for one word-crop image."""
    image = preprocess_image(image_path).unsqueeze(0).to(device)  # add batch dim
    with torch.no_grad():
        output = model(image)  # (seq_len, 1, num_classes)
    output = output.squeeze(1)  # (seq_len, num_classes)
    text, confidence = ctc_greedy_decode(output, idx_to_char)
    return {"text": text, "confidence": confidence}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python -m model.inference <checkpoint_path> <image_path>")
        sys.exit(1)

    loaded_model, idx_to_char, device = load_model(sys.argv[1])
    result = recognize_word(sys.argv[2], loaded_model, idx_to_char, device)
    print(result)
