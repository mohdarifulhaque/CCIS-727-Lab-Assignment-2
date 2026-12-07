"""Simple CNN trained from scratch (PyTorch, CPU, fully seeded).

Architecture (exactly as required by the assignment)::

    Input (C x 64 x 64)
    Conv2D 32 filters, 3x3, ReLU
    MaxPool 2x2
    Conv2D 64 filters, 3x3, ReLU
    MaxPool 2x2
    Flatten
    Dense 128, ReLU
    Dropout 0.30
    Dense K  -> Softmax

The network outputs logits during training because ``nn.CrossEntropyLoss``
applies log-softmax internally (numerically stable cross-entropy);
``predict_proba`` applies the softmax explicitly.

Training: Adam, cross-entropy, at most 20 epochs, batch size 32, early stopping
with patience 3 on a validation set carved (stratified) **from the training
portion only**. The best-validation-loss weights are restored. No pretrained
weights and no data augmentation are used.
"""

from __future__ import annotations

import copy
import random
import time

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn

from ._config import (
    CNN_BATCH_SIZE,
    CNN_DROPOUT,
    CNN_LEARNING_RATE,
    CNN_MAX_EPOCHS,
    CNN_PATIENCE,
    CNN_VALIDATION_FRACTION,
    IMAGE_SIZE,
    RANDOM_SEED,
)


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class SimpleCNN(nn.Module):
    def __init__(self, in_channels: int, n_classes: int, image_size: int = IMAGE_SIZE):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        side = ((image_size - 2) // 2 - 2) // 2  # 64 -> 62 -> 31 -> 29 -> 14
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * side * side, 128),
            nn.ReLU(),
            nn.Dropout(CNN_DROPOUT),
            nn.Linear(128, n_classes),  # softmax applied in loss / predict_proba
        )

    def forward(self, x):  # x: (N, C, H, W)
        return self.classifier(self.features(x))


class CNNClassifier:
    """scikit-learn-style wrapper: ``fit(X, y)`` / ``predict(X)`` on NHWC tensors."""

    def __init__(self, n_classes: int, seed: int = RANDOM_SEED):
        self.n_classes = n_classes
        self.seed = seed
        self.model_: SimpleCNN | None = None
        self.history_: list = []
        self.epochs_trained_ = 0
        self.best_epoch_ = 0
        self.validation_note_ = ""
        self.device = torch.device("cpu")  # CPU for bit-for-bit reproducibility

    # ------------------------------------------------------------------ #
    @staticmethod
    def _to_tensor(X: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(X.transpose(0, 3, 1, 2), dtype=np.float32))

    def get_config(self) -> dict:
        return {
            "framework": f"PyTorch {torch.__version__}",
            "device": str(self.device),
            "architecture": [
                "Input(C x 64 x 64)",
                "Conv2D(32, 3x3) + ReLU",
                "MaxPool2D(2x2)",
                "Conv2D(64, 3x3) + ReLU",
                "MaxPool2D(2x2)",
                "Flatten",
                "Dense(128) + ReLU",
                f"Dropout({CNN_DROPOUT})",
                "Dense(n_classes) + Softmax",
            ],
            "optimizer": "Adam",
            "learning_rate": CNN_LEARNING_RATE,
            "loss": "CrossEntropyLoss",
            "max_epochs": CNN_MAX_EPOCHS,
            "batch_size": CNN_BATCH_SIZE,
            "early_stopping_patience": CNN_PATIENCE,
            "early_stopping_monitor": "val_loss (restore best weights)",
            "validation_fraction_of_training": CNN_VALIDATION_FRACTION,
            "pretrained": False,
            "data_augmentation": False,
            "random_seed": self.seed,
        }

    # ------------------------------------------------------------------ #
    def fit(self, X: np.ndarray, y: np.ndarray) -> "CNNClassifier":
        set_global_seed(self.seed)
        y = np.asarray(y, dtype=np.int64)

        # Validation data comes ONLY from the training portion.
        idx = np.arange(len(y))
        n_val = int(np.ceil(len(y) * CNN_VALIDATION_FRACTION))
        try:
            tr_idx, va_idx = train_test_split(
                idx, test_size=CNN_VALIDATION_FRACTION, stratify=y, random_state=self.seed
            )
            self.validation_note_ = "stratified validation split from training data"
        except ValueError:
            if n_val >= 1 and len(y) - n_val >= 1:
                tr_idx, va_idx = train_test_split(idx, test_size=CNN_VALIDATION_FRACTION, random_state=self.seed)
                self.validation_note_ = "non-stratified validation split (training set too small to stratify)"
            else:
                tr_idx, va_idx = idx, np.array([], dtype=int)
                self.validation_note_ = "no validation split possible; early stopping monitors training loss"

        Xt, yt = self._to_tensor(X[tr_idx]), torch.from_numpy(y[tr_idx])
        Xv, yv = (self._to_tensor(X[va_idx]), torch.from_numpy(y[va_idx])) if len(va_idx) else (None, None)

        model = SimpleCNN(X.shape[-1], self.n_classes, X.shape[1]).to(self.device)
        opt = torch.optim.Adam(model.parameters(), lr=CNN_LEARNING_RATE)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(self.seed)

        best_loss, best_state, wait = float("inf"), copy.deepcopy(model.state_dict()), 0
        self.history_ = []
        for epoch in range(1, CNN_MAX_EPOCHS + 1):
            model.train()
            perm = torch.randperm(len(yt), generator=gen)
            running = 0.0
            for start in range(0, len(perm), CNN_BATCH_SIZE):
                b = perm[start:start + CNN_BATCH_SIZE]
                opt.zero_grad()
                loss = loss_fn(model(Xt[b]), yt[b])
                loss.backward()
                opt.step()
                running += loss.item() * len(b)
            train_loss = running / len(yt)

            if Xv is not None:
                model.eval()
                with torch.no_grad():
                    logits = model(Xv)
                    val_loss = loss_fn(logits, yv).item()
                    val_acc = (logits.argmax(1) == yv).float().mean().item()
            else:
                val_loss, val_acc = train_loss, float("nan")
            self.history_.append(
                {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_accuracy": val_acc}
            )
            if val_loss < best_loss - 1e-6:
                best_loss, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
                self.best_epoch_ = epoch
            else:
                wait += 1
                if wait >= CNN_PATIENCE:
                    break
        self.epochs_trained_ = len(self.history_)
        model.load_state_dict(best_state)
        model.eval()
        self.model_ = model
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("CNNClassifier is not fitted.")
        out = []
        with torch.no_grad():
            for start in range(0, len(X), 256):
                logits = self.model_(self._to_tensor(X[start:start + 256]))
                out.append(torch.softmax(logits, dim=1).numpy())
        return np.concatenate(out) if out else np.empty((0, self.n_classes))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
