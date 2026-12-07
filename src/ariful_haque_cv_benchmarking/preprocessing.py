"""Image standardisation, label encoding, feature construction and splitting.

Every image is

1. converted to the requested colour mode (1 channel for ``grayscale``,
   3 channels for ``rgb``),
2. resized to ``IMAGE_SIZE x IMAGE_SIZE`` (64 x 64) **preserving aspect ratio**
   by letterbox padding instead of stretching, and
3. normalised to ``float32`` values in ``[0, 1]``.

The resulting tensor has shape ``(N, 64, 64, 1)`` or ``(N, 64, 64, 3)``.
"""

from __future__ import annotations

import hashlib
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from ._config import IMAGE_SIZE, PAD_VALUE, RANDOM_SEED, TEST_SIZE, VALID_COLOR_MODES
from .data_loader import StratifiedSplitError


# --------------------------------------------------------------------------- #
# Single-image operations
# --------------------------------------------------------------------------- #
def to_unit_range(img: np.ndarray) -> np.ndarray:
    """Convert any numeric image to float32 in [0, 1]."""
    img = np.asarray(img)
    if img.dtype == np.uint8:
        out = img.astype(np.float32) / 255.0
    elif img.dtype == np.uint16:
        out = img.astype(np.float32) / 65535.0
    elif np.issubdtype(img.dtype, np.integer):
        out = img.astype(np.float32) / (255.0 if img.max(initial=0) <= 255 else float(img.max()))
    elif img.dtype == np.bool_:
        out = img.astype(np.float32)
    else:
        out = img.astype(np.float32)
        lo, hi = float(out.min(initial=0.0)), float(out.max(initial=0.0))
        if lo < 0.0 or hi > 1.0:
            # Assume 0-255 data when it fits, otherwise min-max rescale.
            out = out / 255.0 if (lo >= 0.0 and hi <= 255.0) else (out - lo) / max(hi - lo, 1e-12)
    return np.clip(out, 0.0, 1.0)


def convert_color(img: np.ndarray, color_mode: str) -> np.ndarray:
    """Return ``H x W x 1`` (grayscale) or ``H x W x 3`` (rgb) float32 array."""
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[:, :, :3]
    if color_mode == "grayscale":
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return img[:, :, np.newaxis]
    if color_mode == "rgb":
        if img.ndim == 2:
            img = np.repeat(img[:, :, np.newaxis], 3, axis=2)
        return img
    raise ValueError(f"color_mode must be one of {VALID_COLOR_MODES}; got {color_mode!r}")


def letterbox_resize(img: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize keeping aspect ratio, then pad to ``size x size`` (centred)."""
    h, w = img.shape[:2]
    channels = img.shape[2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)
    if resized.ndim == 2:
        resized = resized[:, :, np.newaxis]
    canvas = np.full((size, size, channels), PAD_VALUE, dtype=np.float32)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w, :] = resized
    return canvas


def standardize_image(img: np.ndarray, color_mode: str, size: int = IMAGE_SIZE) -> np.ndarray:
    return letterbox_resize(convert_color(to_unit_range(img), color_mode), size)


def preprocess_images(images: Sequence[np.ndarray], color_mode: str, size: int = IMAGE_SIZE) -> np.ndarray:
    """Standardise a list of raw images into one ``(N, size, size, C)`` tensor."""
    if color_mode not in VALID_COLOR_MODES:
        raise ValueError(f"color_mode must be one of {VALID_COLOR_MODES}; got {color_mode!r}")
    channels = 1 if color_mode == "grayscale" else 3
    out = np.empty((len(images), size, size, channels), dtype=np.float32)
    for i, img in enumerate(images):
        out[i] = standardize_image(img, color_mode, size)
    return out


def flatten_images(X: np.ndarray) -> np.ndarray:
    """``(N, H, W, C)`` -> ``(N, H*W*C)`` feature vectors for the classical models."""
    return X.reshape(len(X), -1)


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def _natural_key(name: str):
    try:
        return (0, float(name), name)
    except ValueError:
        return (1, 0.0, name)


def encode_labels(labels: Sequence[str], class_order: Sequence[str] | None = None) -> Tuple[np.ndarray, List[str]]:
    """Encode string labels as integers ``0..K-1``.

    Returns ``(y, class_names)`` where ``class_names[y[i]] == labels[i]``.
    Folder datasets keep the user's ``target_labels`` order; other inputs use a
    natural sort (numeric labels sort numerically).
    """
    present = set(labels)
    if class_order:
        class_names = [c for c in class_order if c in present]
    else:
        class_names = sorted(present, key=_natural_key)
    index = {c: i for i, c in enumerate(class_names)}
    y = np.array([index[lab] for lab in labels], dtype=np.int64)
    return y, list(class_names)


def decode_labels(y: Sequence[int], class_names: Sequence[str]) -> List[str]:
    return [class_names[int(i)] for i in y]


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def stratified_split(y: np.ndarray, test_size: float = TEST_SIZE, seed: int = RANDOM_SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Create ONE reproducible stratified split and return train/test *indices*.

    The same index arrays are then applied to both the flattened features and
    the CNN image tensor, so all six models see exactly the same samples.
    """
    idx = np.arange(len(y))
    try:
        train_idx, test_idx = train_test_split(
            idx, test_size=test_size, stratify=y, random_state=seed
        )
    except ValueError as exc:
        raise StratifiedSplitError(f"Could not create a stratified split: {exc}") from exc
    train_idx, test_idx = np.sort(train_idx), np.sort(test_idx)
    if set(np.unique(y[train_idx])) != set(np.unique(y)) or set(np.unique(y[test_idx])) != set(np.unique(y)):
        raise StratifiedSplitError("Every class must appear in both the training and the test set.")
    return train_idx, test_idx


def split_fingerprint(train_idx: np.ndarray, test_idx: np.ndarray) -> str:
    """Short hash identifying a split (used to prove all models share it)."""
    h = hashlib.sha256()
    h.update(np.asarray(train_idx, dtype=np.int64).tobytes())
    h.update(b"|")
    h.update(np.asarray(test_idx, dtype=np.int64).tobytes())
    return h.hexdigest()[:16]
