"""
crnn_model.py
-------------
CRNN = CNN (feature extraction) + Bidirectional LSTM (sequence modeling),
trained with CTC loss so it can output a variable-length character
sequence from a word image without needing character-by-character
bounding boxes.
"""

import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, num_classes: int):
        """
        num_classes: character vocabulary size + 1. The extra slot is the
                     CTC "blank" token, always index 0 in this project.
        """
        super().__init__()

        # --- CNN feature extractor ---
        # Each block roughly halves the spatial size. Height is squeezed
        # down more aggressively than width, so width survives as the
        # sequence ("time") dimension the LSTM reads over.
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),        # H/2, W/2
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),      # H/4, W/4
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d((2, 1)),   # H/8, W/4
            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(),
            nn.MaxPool2d((2, 1)),                                                 # H/16, W/4
        )
        # One more conv fully collapses height (32 -> 2 -> 1 for a 32px-tall input).
        self.final_conv = nn.Conv2d(512, 512, kernel_size=2, stride=1)

        # --- Sequence modeling ---
        self.lstm = nn.LSTM(
            input_size=512, hidden_size=256, num_layers=2,
            bidirectional=True, batch_first=False,
        )
        self.fc = nn.Linear(512, num_classes)  # 256 * 2 directions -> classes

    def forward(self, x):
        # x: (batch, 1, H, W)
        features = self.cnn(x)                 # (batch, 512, H', W')
        features = self.final_conv(features)   # (batch, 512, 1, W'')
        features = features.squeeze(2)          # (batch, 512, W'')
        features = features.permute(2, 0, 1)    # (W'', batch, 512) - sequence-first for LSTM

        recurrent, _ = self.lstm(features)      # (W'', batch, 512)
        output = self.fc(recurrent)             # (W'', batch, num_classes)
        return output.log_softmax(2)            # CTCLoss expects log-probabilities
