"""Public entry point: :func:`benchmark_image_classification`."""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import warnings as _warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from . import _config as C
from .classical_models import MODEL_SLUGS, build_classical_models, describe_estimator
from .data_loader import load_dataset, validate_dataset
from .evaluation import build_summary, distribution, evaluate_model, format_summary
from .neural_models import CNNClassifier, set_global_seed
from .preprocessing import (
    encode_labels,
    flatten_images,
    preprocess_images,
    split_fingerprint,
    stratified_split,
)
from .visualization import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_prediction_examples,
)

logger = logging.getLogger(C.IMPORT_NAME)
if not logger.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
    logger.addHandler(_h)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def _json_default(obj: Any):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (pd.DataFrame,)):
        return json.loads(obj.to_json(orient="records"))
    if isinstance(obj, Path):
        return str(obj)
    return repr(obj)


def _write_json(path: Path, payload: dict) -> None:
    # Round-trip through the default encoder first so numpy floats become
    # Python floats, then replace NaN with null to keep the file valid JSON.
    plain = json.loads(json.dumps(payload, default=_json_default))
    path.write_text(json.dumps(_nan_to_none(plain), indent=2), encoding="utf-8")


def _portable(path) -> str:
    """Path relative to the current working directory, so saved outputs never
    contain machine-specific absolute paths (user names, home folders)."""
    try:
        return os.path.relpath(str(path), Path.cwd())
    except ValueError:  # e.g. a different drive on Windows
        return Path(path).name


def _relative_sources(sources, dataset, dataset_type):
    """Image sources relative to the dataset root (folder) or manifest folder."""
    if dataset_type == "folder":
        base = Path(dataset).resolve()
    elif dataset_type in ("csv", "json") and isinstance(dataset, (str, Path)):
        base = Path(dataset).resolve().parent
    else:
        return [_portable(s) if os.path.isabs(s) else s for s in sources]
    out = []
    for s in sources:
        try:
            out.append(Path(s).resolve().relative_to(base).as_posix())
        except ValueError:
            out.append(_portable(s))
    return out


def _nan_to_none(obj):
    if isinstance(obj, dict):
        return {k: _nan_to_none(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_nan_to_none(v) for v in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def benchmark_image_classification(dataset, dataset_type: str, target_labels, color_mode: str) -> dict:
    """Load an image dataset, train all required classifiers,
    and return a complete benchmark comparison.

    Parameters
    ----------
    dataset
        Dataset root directory (``"folder"``), CSV manifest path or DataFrame
        (``"csv"``), JSON/JSONL manifest path (``"json"``), or NumPy image array
        / DataFrame (``"array"``).
    dataset_type
        One of ``"folder"``, ``"csv"``, ``"json"`` or ``"array"``.
    target_labels
        Class-folder names (folder), manifest label-field name (csv/json),
        DataFrame label column, or a 1-D label vector (array).
    color_mode
        ``"grayscale"`` (1 channel) or ``"rgb"`` (3 channels).

    Returns
    -------
    dict
        ``package_information``, ``summary`` (DataFrame), ``best_model``,
        ``dataset_information``, ``split_information``, ``class_distribution``,
        ``model_results``, ``confusion_matrices``, ``classification_reports``,
        ``warnings``, ``skipped_samples`` and ``output_directory``.

    Fixed internal protocol: 64x64 letterboxed images in [0, 1], stratified
    80/20 split with seed 42 reused by all six models, outputs written to
    ``./benchmark_results``.
    """
    started = datetime.now(timezone.utc)
    if not isinstance(color_mode, str) or color_mode.lower() not in C.VALID_COLOR_MODES:
        raise ValueError(f"color_mode must be one of {C.VALID_COLOR_MODES}; got {color_mode!r}.")
    color_mode = color_mode.lower()
    if not isinstance(dataset_type, str) or dataset_type.lower() not in C.VALID_DATASET_TYPES:
        raise ValueError(f"dataset_type must be one of {C.VALID_DATASET_TYPES}; got {dataset_type!r}.")
    dataset_type = dataset_type.lower()
    set_global_seed(C.RANDOM_SEED)

    # 1. Load + validate ---------------------------------------------------
    logger.info("Loading %s dataset ...", dataset_type)
    ds = validate_dataset(load_dataset(dataset, dataset_type, target_labels))
    run_warnings = list(ds.warnings)
    for w in run_warnings:
        logger.warning("WARNING: %s", w)

    # 2. Standardise + encode ---------------------------------------------
    X_img = preprocess_images(ds.images, color_mode, C.IMAGE_SIZE)
    y, class_names = encode_labels(ds.labels, ds.class_order)
    sources = np.array(_relative_sources(ds.sources, dataset, dataset_type))
    ds.images = []  # free raw images
    logger.info("%d valid images, %d classes, tensor shape %s", len(y), len(class_names), X_img.shape)

    # 3. One stratified split, reused by every model ----------------------
    train_idx, test_idx = stratified_split(y, C.TEST_SIZE, C.RANDOM_SEED)
    split_id = split_fingerprint(train_idx, test_idx)
    X_flat = flatten_images(X_img)
    y_train, y_test = y[train_idx], y[test_idx]
    dists = {
        "full": distribution(y, class_names),
        "train": distribution(y_train, class_names),
        "test": distribution(y_test, class_names),
    }
    logger.info("Split %s: %d train / %d test", split_id, len(train_idx), len(test_idx))

    # 4. Train + evaluate the six models ----------------------------------
    models = build_classical_models(C.RANDOM_SEED)
    model_configs = {name: describe_estimator(est) for name, est in models.items()}
    raw_results = []
    for name, est in models.items():
        logger.info("Training %s ...", name)
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")  # e.g. lbfgs ConvergenceWarning; recorded below
            r = evaluate_model(name, est, X_flat[train_idx], y_train, X_flat[test_idx], y_test, class_names, split_id)
        if name == "Neural Network" and r["status"] == "success":
            mlp = est.named_steps["classifier"]
            r["iterations"] = int(mlp.n_iter_)
            if mlp.n_iter_ >= mlp.max_iter:
                run_warnings.append("Neural Network reached max_iter=100 before convergence.")
        if name == "Logistic Regression" and r["status"] == "success":
            lr = est.named_steps["classifier"]
            r["iterations"] = int(np.max(lr.n_iter_))
            if np.max(lr.n_iter_) >= lr.max_iter:
                run_warnings.append("Logistic Regression reached max_iter=1000 before convergence.")
        raw_results.append(r)

    logger.info("Training Simple CNN ...")
    cnn = CNNClassifier(n_classes=len(class_names), seed=C.RANDOM_SEED)
    model_configs["Simple CNN"] = cnn.get_config()
    r = evaluate_model("Simple CNN", cnn, X_img[train_idx], y_train, X_img[test_idx], y_test, class_names, split_id)
    if r["status"] == "success":
        r["epochs_trained"] = cnn.epochs_trained_
        r["best_epoch"] = cnn.best_epoch_
        r["training_history"] = cnn.history_
        r["validation_note"] = cnn.validation_note_
    raw_results.append(r)

    for r in raw_results:
        if r["status"] != "success":
            msg = f"Model '{r['model']}' failed: {r['error']}"
            run_warnings.append(msg)
            logger.warning("WARNING: %s", msg)

    summary = build_summary(raw_results)
    successful = summary[summary["Status"] == "success"]
    best_model = successful["Model"].iloc[0] if len(successful) else None
    logger.info("Benchmark summary:\n%s", format_summary(summary))
    logger.info("Best model: %s", best_model)

    # 5. Assemble return dictionary ---------------------------------------
    by_name = {r["model"]: r for r in raw_results}
    model_results, conf_mats, reports = {}, {}, {}
    for name in MODEL_SLUGS:
        r = by_name[name]
        entry = {k: v for k, v in r.items() if k not in ("confusion_matrix", "classification_report", "y_pred", "traceback")}
        if r["status"] == "success":
            entry["predictions"] = r["y_pred"].tolist()
            conf_mats[name] = r["confusion_matrix"]
            reports[name] = r["classification_report"]
        entry["configuration"] = model_configs[name]
        model_results[name] = entry

    image_shape = [C.IMAGE_SIZE, C.IMAGE_SIZE, 1 if color_mode == "grayscale" else 3]
    dataset_information = {
        "dataset_type": dataset_type,
        "number_of_images": int(len(y)),
        "number_of_classes": len(class_names),
        "class_names": class_names,
        "class_to_index": {c: i for i, c in enumerate(class_names)},
        "color_mode": color_mode,
        "image_shape": image_shape,
        "flattened_features": int(np.prod(image_shape)),
        "number_of_skipped_samples": len(ds.skipped),
    }
    split_information = {
        "training_samples": int(len(train_idx)),
        "testing_samples": int(len(test_idx)),
        "test_size": C.TEST_SIZE,
        "random_seed": C.RANDOM_SEED,
        "stratified": True,
        "split_fingerprint": split_id,
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "test_sources": sources[test_idx].tolist(),
    }

    # 6. Save outputs ------------------------------------------------------
    out = Path.cwd() / C.OUTPUT_DIR_NAME
    (out / "confusion_matrices").mkdir(parents=True, exist_ok=True)
    (out / "classification_reports").mkdir(parents=True, exist_ok=True)

    summary.to_csv(out / "benchmark_summary.csv", index=False)
    plot_class_distribution(dists, class_names, out / "class_distribution.png")
    plot_model_comparison(summary, out / "model_comparison.png")
    for name, slug in MODEL_SLUGS.items():
        cm_path = out / "confusion_matrices" / f"{slug}.png"
        rep_path = out / "classification_reports" / f"{slug}.csv"
        if name in conf_mats:
            plot_confusion_matrix(conf_mats[name], class_names, f"{name} – confusion matrix (test set)", cm_path)
            reports[name].to_csv(rep_path, index=False)
        else:  # still emit files that document the failure
            plot_confusion_matrix(np.zeros((len(class_names),) * 2, dtype=int), class_names,
                                  f"{name} – FAILED: {by_name[name]['error'][:60]}", cm_path)
            pd.DataFrame([{"class": "FAILED", "error": by_name[name]["error"]}]).to_csv(rep_path, index=False)
    if best_model:
        plot_prediction_examples(X_img[test_idx], y_test, by_name[best_model]["y_pred"], class_names,
                                 best_model, out / "prediction_examples.png")
    pred_df = pd.DataFrame({"sample_index": test_idx, "source": sources[test_idx],
                            "true_label": [class_names[i] for i in y_test]})
    for name in MODEL_SLUGS:
        if by_name[name]["status"] == "success":
            pred_df[f"pred_{MODEL_SLUGS[name]}"] = [class_names[i] for i in by_name[name]["y_pred"]]
    pred_df.to_csv(out / "test_predictions.csv", index=False)

    package_information = {"name": C.PACKAGE_NAME, "version": C.__version__}
    _write_json(out / "benchmark_metrics.json", {
        "package_information": package_information,
        "best_model": best_model,
        "summary": summary.to_dict(orient="records"),
        "dataset_information": dataset_information,
        "split_information": {k: v for k, v in split_information.items() if k not in ("test_sources",)},
        "class_distribution": dists,
        "model_results": {n: {k: v for k, v in e.items() if k != "predictions"} for n, e in model_results.items()},
        "confusion_matrices": {n: m.tolist() for n, m in conf_mats.items()},
        "classification_reports": {n: d.to_dict(orient="records") for n, d in reports.items()},
        "warnings": run_warnings,
        "skipped_samples": ds.skipped,
    })
    _write_json(out / "run_configuration.json", {
        "package_information": package_information,
        "run_started_utc": started.isoformat(),
        "run_finished_utc": datetime.now(timezone.utc).isoformat(),
        "public_arguments": {
            "dataset": _portable(dataset) if isinstance(dataset, (str, Path)) else f"<in-memory {type(dataset).__name__}>",
            "dataset_type": dataset_type,
            "target_labels": target_labels if isinstance(target_labels, (str, list, tuple)) else f"<label vector, length {len(target_labels)}>",
            "color_mode": color_mode,
        },
        "internal_settings": {
            "image_size": C.IMAGE_SIZE,
            "resize_method": "aspect-preserving resize + centred zero padding (letterbox)",
            "pixel_range": [0.0, 1.0],
            "random_seed": C.RANDOM_SEED,
            "test_size": C.TEST_SIZE,
            "stratified_split": True,
            "data_augmentation": False,
            "scaler": "StandardScaler fitted on training data only (LR, SVM, Neural Network)",
            "ranking": "Macro F1 descending, ties -> lower inference time",
            "zero_division": 0,
            "output_directory": _portable(out),
        },
        "models": model_configs,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "torch": model_configs["Simple CNN"]["framework"],
        },
    })
    logger.info("Outputs written to %s", _portable(out))

    return {
        "package_information": package_information,
        "summary": summary,
        "best_model": best_model,
        "dataset_information": dataset_information,
        "split_information": split_information,
        "class_distribution": dists,
        "model_results": model_results,
        "confusion_matrices": conf_mats,
        "classification_reports": reports,
        "warnings": run_warnings,
        "skipped_samples": ds.skipped,
        "output_directory": str(out),
    }
