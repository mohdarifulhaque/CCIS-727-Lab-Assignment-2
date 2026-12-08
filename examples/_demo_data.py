"""Download helpers for the demonstration datasets (no machine-specific paths).

Datasets are cached under ``examples/data/`` next to this file.

* **Fashion-MNIST** (grayscale, 10 classes, MIT licence) – the official 10 000-image
  test split from the zalandoresearch/fashion-mnist GitHub repository. A
  reproducible *stratified* subset is drawn with ``random_state=42``.
* **CIFAR-10** (RGB, 10 classes) – individual JPEG files of the CIFAR-10 test
  split as mirrored in the YoongiKim/CIFAR-10-images GitHub repository. The
  first ``per_class`` images (``0000.jpg`` ...) of every class are used, which is
  deterministic and balanced. A CSV, a JSON and a JSONL manifest are generated.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
REPO_ROOT = HERE.parent
RESULTS_DIR = REPO_ROOT / "results"

FASHION_URL = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
FASHION_CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                   "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
CIFAR_URL = "https://raw.githubusercontent.com/YoongiKim/CIFAR-10-images/master/test/"
CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck"]


def _download(url: str, dest: Path, retries: int = 5) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.replace(dest)
            return
        except Exception:  # noqa: BLE001
            if attempt == retries:
                raise
            time.sleep(1.5 * attempt)


# --------------------------------------------------------------------------- #
# Fashion-MNIST
# --------------------------------------------------------------------------- #
def load_fashion_mnist_subset(n_samples: int = 3000, seed: int = 42):
    """Return ``(images uint8 (N,28,28), labels list[str])`` – stratified subset."""
    from sklearn.model_selection import train_test_split

    folder = DATA_DIR / "fashion_mnist"
    files = {"images": "t10k-images-idx3-ubyte.gz", "labels": "t10k-labels-idx1-ubyte.gz"}
    for f in files.values():
        _download(FASHION_URL + f, folder / f)
    with gzip.open(folder / files["images"], "rb") as f:
        images = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    with gzip.open(folder / files["labels"], "rb") as f:
        labels = np.frombuffer(f.read(), np.uint8, offset=8)
    if n_samples < len(labels):
        idx, _ = train_test_split(np.arange(len(labels)), train_size=n_samples,
                                  stratify=labels, random_state=seed)
        idx = np.sort(idx)
        images, labels = images[idx], labels[idx]
    return images, [FASHION_CLASSES[i] for i in labels]


# --------------------------------------------------------------------------- #
# CIFAR-10 (image files + manifests)
# --------------------------------------------------------------------------- #
def prepare_cifar10_subset(per_class: int = 300, classes=None) -> Path:
    """Download ``per_class`` JPEGs per class into ``data/cifar10_subset/<class>/``.

    Also writes ``labels.csv``, ``labels.json`` and ``labels.jsonl`` manifests
    (with paths relative to the manifest) in that folder. Returns the folder.
    """
    classes = list(classes or CIFAR_CLASSES)
    root = DATA_DIR / "cifar10_subset"
    jobs = [(f"{CIFAR_URL}{c}/{i:04d}.jpg", root / "images" / c / f"{i:04d}.jpg")
            for c in classes for i in range(per_class)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(lambda j: _download(*j), jobs))

    # Class-folder view (folder input) lives in images/<class>/
    records = [{"image_path": dest.relative_to(root).as_posix(), "class_name": dest.parent.name}
               for _, dest in jobs]
    import csv
    with open(root / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_path", "class_name"])
        w.writeheader()
        w.writerows(records)
    (root / "labels.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    (root / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return root


@contextlib.contextmanager
def results_dir(name: str):
    """Run a benchmark inside ``results/<name>/`` so outputs land in
    ``results/<name>/benchmark_results/``."""
    target = RESULTS_DIR / name
    target.mkdir(parents=True, exist_ok=True)
    old = Path.cwd()
    os.chdir(target)
    try:
        yield target
    finally:
        os.chdir(old)


def print_report(results: dict) -> None:
    """Print everything the assignment asks to show for a demonstration."""
    import pandas as pd

    info, split = results["dataset_information"], results["split_information"]
    print("\n=== Dataset ===")
    print(f"type={info['dataset_type']}  images={info['number_of_images']}  classes={info['number_of_classes']}  "
          f"color_mode={info['color_mode']}  tensor shape per image={info['image_shape']}")
    print(f"skipped samples: {info['number_of_skipped_samples']}")
    print("\n=== Class distribution (full / train / test) ===")
    print(pd.DataFrame(results["class_distribution"]).to_string())
    print(f"\ntrain={split['training_samples']}  test={split['testing_samples']}  "
          f"seed={split['random_seed']}  split fingerprint={split['split_fingerprint']}")
    print("\n=== Benchmark (ranked by Macro F1) ===")
    cols = ["Rank", "Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1",
            "Weighted F1", "Train Time (s)", "Inference (ms/img)", "Status"]
    print(results["summary"][cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nBest model: {results['best_model']}")
    if results["warnings"]:
        print("\nWarnings:")
        for w in results["warnings"]:
            print("  -", w)
    out = Path(results["output_directory"])
    try:
        out = out.relative_to(REPO_ROOT)
    except ValueError:
        pass
    print(f"\nOutputs: {out.as_posix()}")
