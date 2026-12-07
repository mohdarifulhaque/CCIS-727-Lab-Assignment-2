"""Training/evaluation of one model and construction of the summary table."""

from __future__ import annotations

import time
import traceback
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

SUMMARY_COLUMNS = [
    "Rank",
    "Model",
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1",
    "Weighted F1",
    "Train Time (s)",
    "Inference (ms/img)",
    "Status",
    "Error",
]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> dict:
    labels = list(range(len(class_names)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
    }


def class_report_frame(y_true: np.ndarray, y_pred: np.ndarray, class_names: Sequence[str]) -> pd.DataFrame:
    rep = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    rows = []
    for key, val in rep.items():
        if isinstance(val, dict):
            rows.append({"class": key, **{k: float(v) for k, v in val.items()}})
        else:  # "accuracy" is a scalar
            rows.append({"class": key, "precision": np.nan, "recall": np.nan, "f1-score": float(val), "support": np.nan})
    df = pd.DataFrame(rows, columns=["class", "precision", "recall", "f1-score", "support"])
    return df


def evaluate_model(
    name: str,
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Sequence[str],
    split_id: str,
) -> dict:
    """Fit on the training split, predict the test split, compute everything.

    Any exception is captured: the model is reported as ``failed`` together with
    its error message instead of being silently dropped.
    """
    result = {"model": name, "status": "failed", "error": None, "split_fingerprint": split_id,
              "n_train": int(len(y_train)), "n_test": int(len(y_test))}
    try:
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        y_pred = np.asarray(model.predict(X_test)).astype(np.int64)
        infer_total = time.perf_counter() - t0
        if len(y_pred) != len(y_test):
            raise RuntimeError(f"model returned {len(y_pred)} predictions for {len(y_test)} test images")

        result.update(compute_metrics(y_test, y_pred, class_names))
        result.update(
            {
                "status": "success",
                "train_time_s": float(train_time),
                "inference_ms_per_image": float(infer_total / max(len(y_test), 1) * 1000.0),
                "y_pred": y_pred,
                "confusion_matrix": confusion_matrix(y_test, y_pred, labels=list(range(len(class_names)))),
                "classification_report": class_report_frame(y_test, y_pred, class_names),
            }
        )
    except Exception as exc:  # noqa: BLE001 - we want to report every failure
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
    return result


def build_summary(results: List[dict]) -> pd.DataFrame:
    """Rank by Macro F1 (desc); ties broken by lower inference time. Failed models last."""
    rows = []
    for r in results:
        ok = r["status"] == "success"
        rows.append(
            {
                "Model": r["model"],
                "Accuracy": r.get("accuracy", np.nan) if ok else np.nan,
                "Macro Precision": r.get("macro_precision", np.nan) if ok else np.nan,
                "Macro Recall": r.get("macro_recall", np.nan) if ok else np.nan,
                "Macro F1": r.get("macro_f1", np.nan) if ok else np.nan,
                "Weighted F1": r.get("weighted_f1", np.nan) if ok else np.nan,
                "Train Time (s)": r.get("train_time_s", np.nan) if ok else np.nan,
                "Inference (ms/img)": r.get("inference_ms_per_image", np.nan) if ok else np.nan,
                "Status": r["status"],
                "Error": r.get("error") or "",
            }
        )
    df = pd.DataFrame(rows)
    df["_failed"] = df["Status"] != "success"
    df = df.sort_values(
        ["_failed", "Macro F1", "Inference (ms/img)"], ascending=[True, False, True], na_position="last", kind="mergesort"
    ).drop(columns="_failed")
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df.reset_index(drop=True)[SUMMARY_COLUMNS]


def format_summary(df: pd.DataFrame) -> str:
    """Pretty text table in the assignment's required format."""
    view = df[["Rank", "Model", "Accuracy", "Macro Precision", "Macro Recall", "Macro F1",
               "Weighted F1", "Train Time (s)", "Inference (ms/img)", "Status"]].copy()
    view.columns = ["#", "Model", "Acc.", "Macro Prec.", "Macro Rec.", "Macro F1",
                    "Weighted F1", "Train (s)", "Infer (ms/img)", "Status"]
    return view.to_string(index=False, float_format=lambda v: f"{v:.4f}")


def distribution(y: np.ndarray, class_names: Sequence[str]) -> Dict[str, int]:
    counts = np.bincount(np.asarray(y, dtype=np.int64), minlength=len(class_names))
    return {c: int(n) for c, n in zip(class_names, counts)}
