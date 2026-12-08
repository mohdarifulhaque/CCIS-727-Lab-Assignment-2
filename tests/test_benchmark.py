"""End-to-end tests of the public function and the package metadata."""
import importlib
import importlib.metadata as md
import json
import re

import numpy as np
import pytest

from ariful_haque_cv_benchmarking.classical_models import MODEL_SLUGS

from conftest import CLASSES

REQUIRED_FILES = [
    "benchmark_summary.csv",
    "benchmark_metrics.json",
    "run_configuration.json",
    "class_distribution.png",
    "model_comparison.png",
] + [f"confusion_matrices/{s}.png" for s in MODEL_SLUGS.values()] \
  + [f"classification_reports/{s}.csv" for s in MODEL_SLUGS.values()]


@pytest.fixture(scope="module")
def folder_run(tmp_path_factory):
    """Run the full benchmark once on a folder dataset (inside a temp cwd)."""
    import os
    from conftest import make_image, write_image

    base = tmp_path_factory.mktemp("bench")
    root = base / "shapes"
    for c in CLASSES:
        for i in range(10):
            write_image(root / c / f"{i}.png", make_image(c, i))
    old = os.getcwd()
    os.chdir(base)
    try:
        from ariful_haque_cv_benchmarking import benchmark_image_classification
        res = benchmark_image_classification(str(root), "folder", CLASSES, "rgb")
    finally:
        os.chdir(old)
    return res, base


def test_public_import_path():
    mod = importlib.import_module("ariful_haque_cv_benchmarking")
    assert callable(mod.benchmark_image_classification)
    import inspect
    params = list(inspect.signature(mod.benchmark_image_classification).parameters)
    assert params == ["dataset", "dataset_type", "target_labels", "color_mode"]


def test_package_metadata():
    meta = md.metadata("Ariful_Haque_CV_Benchmarking")
    assert meta["Name"].replace("-", "_").lower() == "ariful_haque_cv_benchmarking"
    assert re.fullmatch(r"\d+\.\d+\.\d+", meta["Version"])
    import ariful_haque_cv_benchmarking as pkg
    assert pkg.__version__ == meta["Version"]
    assert pkg.PACKAGE_NAME == "Ariful_Haque_CV_Benchmarking"


def test_return_structure(folder_run):
    res, _ = folder_run
    for key in ["package_information", "summary", "best_model", "dataset_information", "split_information",
                "model_results", "confusion_matrices", "classification_reports", "warnings"]:
        assert key in res
    assert res["package_information"]["name"] == "Ariful_Haque_CV_Benchmarking"
    info = res["dataset_information"]
    assert info["number_of_images"] == 30 and info["number_of_classes"] == 3
    assert info["class_names"] == CLASSES and info["image_shape"] == [64, 64, 3]
    split = res["split_information"]
    assert split["training_samples"] == 24 and split["testing_samples"] == 6 and split["random_seed"] == 42
    assert set(res["class_distribution"]) == {"full", "train", "test"}
    assert res["class_distribution"]["test"] == {c: 2 for c in CLASSES}


def test_summary_contains_six_models_sorted(folder_run):
    res, _ = folder_run
    s = res["summary"]
    assert len(s) == 6 and set(s["Model"]) == set(MODEL_SLUGS)
    ok = s[s["Status"] == "success"]
    f1 = ok["Macro F1"].to_numpy()
    assert np.all(f1[:-1] >= f1[1:])
    assert res["best_model"] == ok["Model"].iloc[0]


def test_same_split_and_every_test_image_predicted(folder_run):
    res, _ = folder_run
    split = res["split_information"]
    assert not set(split["train_indices"]) & set(split["test_indices"])
    fps = {r["split_fingerprint"] for r in res["model_results"].values()}
    assert fps == {split["split_fingerprint"]}
    for name, r in res["model_results"].items():
        assert r["status"] == "success", (name, r.get("error"))
        assert r["n_test"] == split["testing_samples"]
        assert len(r["predictions"]) == split["testing_samples"]
        assert r["n_train"] == split["training_samples"]
        assert res["confusion_matrices"][name].sum() == split["testing_samples"]


def test_all_output_files_generated(folder_run):
    _, base = folder_run
    out = base / "benchmark_results"
    for f in REQUIRED_FILES:
        assert (out / f).is_file(), f
    cfg = json.loads((out / "run_configuration.json").read_text())
    assert set(cfg["models"]) == set(MODEL_SLUGS)
    assert cfg["internal_settings"]["random_seed"] == 42
    metrics = json.loads((out / "benchmark_metrics.json").read_text())
    assert len(metrics["summary"]) == 6


@pytest.mark.parametrize("kind", ["csv", "json", "array"])
def test_other_input_types_end_to_end(kind, csv_dataset, jsonl_dataset, array_dataset, tmp_path, monkeypatch):
    from ariful_haque_cv_benchmarking import benchmark_image_classification
    monkeypatch.chdir(tmp_path)
    if kind == "csv":
        res = benchmark_image_classification(str(csv_dataset), "csv", "class_name", "grayscale")
    elif kind == "json":
        res = benchmark_image_classification(str(jsonl_dataset), "json", "class_name", "grayscale")
    else:
        X, y = array_dataset
        res = benchmark_image_classification(X, "array", y, "grayscale")
    assert res["dataset_information"]["image_shape"] == [64, 64, 1]
    assert len(res["summary"]) == 6
    assert (tmp_path / "benchmark_results" / "benchmark_summary.csv").is_file()


def test_failed_model_is_reported_not_dropped(array_dataset, tmp_path, monkeypatch):
    import ariful_haque_cv_benchmarking.benchmark as bm

    class Broken:
        def fit(self, X, y):
            raise RuntimeError("deliberate failure")

    original = bm.build_classical_models

    def patched(seed=42):
        models = original(seed)
        models["Decision Tree"] = Broken()
        return models

    monkeypatch.setattr(bm, "build_classical_models", patched)
    monkeypatch.setattr(bm, "describe_estimator", lambda est: {"type": type(est).__name__})
    monkeypatch.chdir(tmp_path)
    X, y = array_dataset
    res = bm.benchmark_image_classification(X, "array", y, "rgb")
    s = res["summary"]
    assert len(s) == 6
    row = s[s["Model"] == "Decision Tree"].iloc[0]
    assert row["Status"] == "failed" and "deliberate failure" in row["Error"]
    assert s.iloc[-1]["Model"] == "Decision Tree"
    assert any("Decision Tree" in w for w in res["warnings"])
    assert (tmp_path / "benchmark_results" / "confusion_matrices" / "decision_tree.png").is_file()


def test_invalid_arguments():
    from ariful_haque_cv_benchmarking import benchmark_image_classification
    with pytest.raises(ValueError):
        benchmark_image_classification("x", "folder", ["a"], "cmyk")
    with pytest.raises(ValueError):
        benchmark_image_classification("x", "excel", ["a"], "rgb")
