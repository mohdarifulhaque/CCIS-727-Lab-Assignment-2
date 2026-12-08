"""Shared synthetic fixtures: small, visually separable 3-class datasets."""
import json

import cv2
import numpy as np
import pandas as pd
import pytest

CLASSES = ["circle", "square", "stripes"]
PER_CLASS = 10


def make_image(kind: str, i: int, size=(40, 52)) -> np.ndarray:
    """RGB uint8 image whose class is obvious from its content."""
    rng = np.random.default_rng(i)
    h, w = size
    img = (rng.random((h, w, 3)) * 40).astype(np.uint8)
    if kind == "circle":
        cv2.circle(img, (w // 2, h // 2), min(h, w) // 3, (230, 40, 40), -1)
    elif kind == "square":
        cv2.rectangle(img, (8, 8), (w - 8, h - 8), (40, 230, 40), -1)
    else:
        img[::6, :, :] = (40, 40, 230)
        img[1::6, :, :] = (40, 40, 230)
    return img


def write_image(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    path.write_bytes(buf.tobytes())


@pytest.fixture
def folder_dataset(tmp_path):
    root = tmp_path / "shapes"
    exts = [".png", ".jpg", ".bmp", ".tiff"]
    for c in CLASSES:
        for i in range(PER_CLASS):
            write_image(root / c / f"{c}_{i:03d}{exts[i % len(exts)]}", make_image(c, i))
    return root


@pytest.fixture
def manifest_records(folder_dataset):
    recs = []
    for c in CLASSES:
        for p in sorted((folder_dataset / c).iterdir()):
            recs.append({"image_path": p.relative_to(folder_dataset).as_posix(), "class_name": c})
    return recs


@pytest.fixture
def csv_dataset(folder_dataset, manifest_records):
    path = folder_dataset / "labels.csv"
    pd.DataFrame(manifest_records).to_csv(path, index=False)
    return path


@pytest.fixture
def json_dataset(folder_dataset, manifest_records):
    path = folder_dataset / "labels.json"
    path.write_text(json.dumps(manifest_records))
    return path


@pytest.fixture
def jsonl_dataset(folder_dataset, manifest_records):
    path = folder_dataset / "labels.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in manifest_records) + "\n")
    return path


@pytest.fixture
def array_dataset():
    X = np.stack([make_image(c, i, size=(32, 32)) for c in CLASSES for i in range(PER_CLASS)])
    y = np.array([c for c in CLASSES for _ in range(PER_CLASS)])
    return X, y
