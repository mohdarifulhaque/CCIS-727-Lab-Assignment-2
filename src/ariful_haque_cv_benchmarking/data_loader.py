"""Loaders and validation for the four supported dataset organisations.

* ``folder`` – one sub-folder per class (folder name = class name)
* ``csv``    – CSV manifest with an ``image_path`` column and a label column
* ``json``   – JSON list of records, or JSONL with one record per line
* ``array``  – NumPy image tensor + label vector, or a pandas DataFrame

Every loader returns a :class:`LoadedDataset`. Unreadable, missing, unsupported
or corrupted samples are *skipped* and reported (path + reason) instead of
crashing the benchmark.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd

from ._config import (
    ABSOLUTE_MIN_PER_CLASS,
    IMAGE_PATH_FIELD,
    RECOMMENDED_MIN_PER_CLASS,
    SUPPORTED_EXTENSIONS,
    TEST_SIZE,
    VALID_DATASET_TYPES,
)


class DatasetValidationError(ValueError):
    """Raised when a dataset cannot be loaded or fails validation."""


class StratifiedSplitError(DatasetValidationError):
    """Raised when a stratified 80/20 split is impossible for the data."""


@dataclass
class LoadedDataset:
    """Raw (not yet standardised) images, their labels and bookkeeping."""

    images: List[np.ndarray]
    labels: List[str]
    sources: List[str]
    skipped: List[dict] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    class_order: Optional[List[str]] = None  # preferred class order (folder input)

    def __len__(self) -> int:
        return len(self.images)


# --------------------------------------------------------------------------- #
# Image reading
# --------------------------------------------------------------------------- #
def read_image(path: Path) -> np.ndarray:
    """Read an image file into an ``H x W`` or ``H x W x 3`` array (RGB order).

    Raises ``DatasetValidationError`` when the file is missing, has an
    unsupported extension, or cannot be decoded (corrupted).
    """
    path = Path(path)
    if not path.exists():
        raise DatasetValidationError("file not found")
    if not path.is_file():
        raise DatasetValidationError("not a regular file")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise DatasetValidationError(f"unsupported extension '{path.suffix}'")
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII paths
    except OSError as exc:  # pragma: no cover - permission errors etc.
        raise DatasetValidationError(f"unreadable file ({exc})") from exc
    if raw.size == 0:
        raise DatasetValidationError("empty file")
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise DatasetValidationError("corrupted or undecodable image")
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        elif img.shape[2] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        elif img.shape[2] == 1:
            img = img[:, :, 0]
        else:
            raise DatasetValidationError(f"unsupported channel count {img.shape[2]}")
    return img


def _check_array_image(img: Any) -> np.ndarray:
    """Validate a single in-memory image array."""
    arr = np.asarray(img)
    if arr.dtype == object:
        raise DatasetValidationError("image is not a numeric array")
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim not in (2, 3) or (arr.ndim == 3 and arr.shape[2] not in (3, 4)):
        raise DatasetValidationError(f"unsupported image shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise DatasetValidationError("image has zero size")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise DatasetValidationError("image contains NaN or infinite values")
    return arr


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and value.strip() == ""


# --------------------------------------------------------------------------- #
# Folder loader
# --------------------------------------------------------------------------- #
def load_folder(root: Any, target_labels: Any) -> LoadedDataset:
    root = Path(root)
    if not root.exists():
        raise DatasetValidationError(f"Dataset directory does not exist: {root}")
    if not root.is_dir():
        raise DatasetValidationError(
            f"dataset_type='folder' expects a directory, got a file: {root}"
        )
    if target_labels is None or isinstance(target_labels, str):
        raise DatasetValidationError(
            "For dataset_type='folder', target_labels must be a list of class-folder names."
        )
    class_names = [str(c) for c in target_labels]
    if len(set(class_names)) != len(class_names):
        raise DatasetValidationError("target_labels contains duplicate class names.")

    ds = LoadedDataset([], [], [], class_order=list(class_names))
    for cls in class_names:
        cdir = root / cls
        if not cdir.is_dir():
            ds.warnings.append(f"Class folder '{cls}' not found in {root}; class skipped.")
            continue
        for fp in sorted(p for p in cdir.rglob("*") if p.is_file()):
            if fp.name.startswith("."):
                continue  # hidden OS files such as .DS_Store
            try:
                img = read_image(fp)
            except DatasetValidationError as exc:
                ds.skipped.append({"path": str(fp), "reason": str(exc)})
                continue
            ds.images.append(img)
            ds.labels.append(cls)
            ds.sources.append(str(fp))
    return ds


# --------------------------------------------------------------------------- #
# Manifest loaders (CSV / JSON / JSONL / DataFrame)
# --------------------------------------------------------------------------- #
def _load_records(df: pd.DataFrame, label_field: Any, base_dir: Path, origin: str) -> LoadedDataset:
    if not isinstance(label_field, str):
        raise DatasetValidationError(
            "For manifest datasets, target_labels must be the name of the label field."
        )
    if IMAGE_PATH_FIELD not in df.columns:
        raise DatasetValidationError(f"{origin} is missing the required '{IMAGE_PATH_FIELD}' field.")
    if label_field not in df.columns:
        raise DatasetValidationError(
            f"{origin} is missing the label field '{label_field}'. Available: {list(df.columns)}"
        )
    if len(df) == 0:
        raise DatasetValidationError(f"{origin} contains no records.")

    ds = LoadedDataset([], [], [])
    for row_no, (raw_path, raw_label) in enumerate(zip(df[IMAGE_PATH_FIELD], df[label_field])):
        if _is_missing(raw_path):
            ds.skipped.append({"path": f"<row {row_no}>", "reason": "missing image_path"})
            continue
        if _is_missing(raw_label):
            ds.skipped.append({"path": str(raw_path), "reason": "missing label"})
            continue
        p = Path(str(raw_path)).expanduser()
        if not p.is_absolute():
            p = base_dir / p
        try:
            img = read_image(p)
        except DatasetValidationError as exc:
            ds.skipped.append({"path": str(p), "reason": str(exc)})
            continue
        ds.images.append(img)
        ds.labels.append(str(raw_label))
        ds.sources.append(str(p))
    return ds


def load_csv(dataset: Any, label_field: Any) -> LoadedDataset:
    if isinstance(dataset, pd.DataFrame):
        return _load_records(dataset, label_field, Path.cwd(), "DataFrame")
    path = Path(dataset)
    if not path.exists():
        raise DatasetValidationError(f"CSV manifest does not exist: {path}")
    if path.is_dir() or path.suffix.lower() != ".csv":
        raise DatasetValidationError(f"dataset_type='csv' expects a .csv file, got: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise DatasetValidationError(f"Could not parse CSV manifest {path}: {exc}") from exc
    # Relative image paths are resolved from the manifest's own folder.
    return _load_records(df, label_field, path.resolve().parent, f"CSV manifest {path.name}")


def load_json(dataset: Any, label_field: Any) -> LoadedDataset:
    path = Path(dataset)
    if not path.exists():
        raise DatasetValidationError(f"JSON manifest does not exist: {path}")
    suffix = path.suffix.lower()
    if path.is_dir() or suffix not in (".json", ".jsonl"):
        raise DatasetValidationError(
            f"dataset_type='json' expects a .json or .jsonl file, got: {path}"
        )
    text = path.read_text(encoding="utf-8")
    try:
        if suffix == ".jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            records = json.loads(text)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise DatasetValidationError("A JSON manifest must be a list of objects (records).")
    df = pd.DataFrame.from_records(records)
    return _load_records(df, label_field, path.resolve().parent, f"JSON manifest {path.name}")


# --------------------------------------------------------------------------- #
# Array / in-memory loader
# --------------------------------------------------------------------------- #
def load_array(dataset: Any, target_labels: Any) -> LoadedDataset:
    if isinstance(dataset, pd.DataFrame):
        return _load_dataframe(dataset, target_labels)
    if isinstance(dataset, (str, Path)):
        raise DatasetValidationError(
            "dataset_type='array' expects a NumPy array (or DataFrame), got a path."
        )
    if isinstance(dataset, (list, tuple)):
        items = list(dataset)
    else:
        arr = np.asarray(dataset)
        if arr.ndim == 3 or (arr.ndim == 4 and arr.shape[-1] in (1, 3)):
            items = list(arr)
        else:
            raise DatasetValidationError(
                "Array input must have shape (N, H, W), (N, H, W, 1) or (N, H, W, 3); "
                f"got {arr.shape}."
            )
    if target_labels is None or isinstance(target_labels, str):
        raise DatasetValidationError(
            "For dataset_type='array', target_labels must be a 1-D label vector."
        )
    labels = np.asarray(target_labels)
    if labels.ndim != 1:
        raise DatasetValidationError(f"target_labels must be one-dimensional; got shape {labels.shape}.")
    if len(labels) != len(items):
        raise DatasetValidationError(
            f"Number of images ({len(items)}) does not equal number of labels ({len(labels)})."
        )
    ds = LoadedDataset([], [], [])
    for i, (img, lab) in enumerate(zip(items, labels)):
        if _is_missing(lab if not isinstance(lab, np.generic) else lab.item()):
            ds.skipped.append({"path": f"array[{i}]", "reason": "missing label"})
            continue
        try:
            ds.images.append(_check_array_image(img))
        except DatasetValidationError as exc:
            ds.skipped.append({"path": f"array[{i}]", "reason": str(exc)})
            continue
        ds.labels.append(str(lab.item() if isinstance(lab, np.generic) else lab))
        ds.sources.append(f"array[{i}]")
    return ds


def _load_dataframe(df: pd.DataFrame, label_col: Any) -> LoadedDataset:
    """DataFrame with an ``image`` column of arrays or an ``image_path`` column."""
    if not isinstance(label_col, str) or label_col not in df.columns:
        raise DatasetValidationError(
            "For a DataFrame, target_labels must name an existing label column."
        )
    if "image" in df.columns:
        return load_array(list(df["image"]), df[label_col].to_numpy())
    if IMAGE_PATH_FIELD in df.columns:
        return _load_records(df, label_col, Path.cwd(), "DataFrame")
    raise DatasetValidationError(
        "A DataFrame must contain an 'image' column (arrays) or an 'image_path' column."
    )


# --------------------------------------------------------------------------- #
# Dispatcher + validation
# --------------------------------------------------------------------------- #
def load_dataset(dataset: Any, dataset_type: str, target_labels: Any) -> LoadedDataset:
    """Load any of the four supported dataset organisations."""
    if not isinstance(dataset_type, str) or dataset_type.lower() not in VALID_DATASET_TYPES:
        raise DatasetValidationError(
            f"dataset_type must be one of {VALID_DATASET_TYPES}; got {dataset_type!r}."
        )
    dataset_type = dataset_type.lower()
    if dataset is None:
        raise DatasetValidationError("dataset must not be None.")
    if dataset_type in ("folder", "json") and not isinstance(dataset, (str, Path)):
        raise DatasetValidationError(f"dataset_type='{dataset_type}' expects a filesystem path.")
    if dataset_type == "csv" and not isinstance(dataset, (str, Path, pd.DataFrame)):
        raise DatasetValidationError("dataset_type='csv' expects a .csv path or a DataFrame.")
    loader = {"folder": load_folder, "csv": load_csv, "json": load_json, "array": load_array}[dataset_type]
    return loader(dataset, target_labels)


def class_counts(labels: Sequence[str], order: Sequence[str]) -> dict:
    return {c: int(sum(1 for lab in labels if lab == c)) for c in order}


def validate_dataset(ds: LoadedDataset) -> LoadedDataset:
    """Check sample/label consistency, class counts and split feasibility.

    Classes with fewer than ``ABSOLUTE_MIN_PER_CLASS`` valid images cannot
    appear in both the training and the test set, so they are dropped (with a
    warning). Raises :class:`StratifiedSplitError` if a stratified 80/20 split is
    impossible afterwards.
    """
    if not (len(ds.images) == len(ds.labels) == len(ds.sources)):
        raise DatasetValidationError(
            f"Number of valid images ({len(ds.images)}) does not equal number of labels ({len(ds.labels)})."
        )
    if ds.skipped:
        ds.warnings.append(
            f"Skipped {len(ds.skipped)} invalid sample(s): "
            + "; ".join(f"{s['path']} ({s['reason']})" for s in ds.skipped[:20])
            + (" ..." if len(ds.skipped) > 20 else "")
        )
    if len(ds.images) == 0:
        raise DatasetValidationError("No valid images were found in the dataset.")

    present = sorted(set(ds.labels))
    order = [c for c in (ds.class_order or present) if c in present]
    counts = class_counts(ds.labels, order)

    too_small = [c for c, n in counts.items() if n < ABSOLUTE_MIN_PER_CLASS]
    if too_small:
        ds.warnings.append(
            f"Dropped class(es) with fewer than {ABSOLUTE_MIN_PER_CLASS} valid images "
            f"(cannot appear in both train and test): {too_small}"
        )
        keep = [i for i, lab in enumerate(ds.labels) if lab not in too_small]
        ds.images = [ds.images[i] for i in keep]
        ds.labels = [ds.labels[i] for i in keep]
        ds.sources = [ds.sources[i] for i in keep]
        order = [c for c in order if c not in too_small]
        counts = {c: counts[c] for c in order}

    if len(order) < 2:
        raise DatasetValidationError(
            f"At least two target classes are required after validation; found {len(order)} ({order})."
        )
    low = [c for c, n in counts.items() if n < RECOMMENDED_MIN_PER_CLASS]
    if low:
        ds.warnings.append(
            f"Class(es) below the recommended minimum of {RECOMMENDED_MIN_PER_CLASS} images: "
            + ", ".join(f"{c}={counts[c]}" for c in low)
        )

    n = len(ds.labels)
    n_test = math.ceil(n * TEST_SIZE)
    n_train = n - n_test
    if n_test < len(order) or n_train < len(order):
        raise StratifiedSplitError(
            f"A stratified {int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)} split is impossible: "
            f"{n} samples give {n_train} train / {n_test} test, but there are {len(order)} classes "
            "and every class must appear in both sets. Add more images."
        )
    ds.class_order = order
    return ds
