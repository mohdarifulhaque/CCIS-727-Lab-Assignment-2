import json

import numpy as np
import pandas as pd
import pytest

from ariful_haque_cv_benchmarking.data_loader import (
    DatasetValidationError,
    StratifiedSplitError,
    load_dataset,
    validate_dataset,
)

from conftest import CLASSES, PER_CLASS

N = len(CLASSES) * PER_CLASS


# ---------------- the four organisations are accepted ----------------------
def test_folder_input_accepted(folder_dataset):
    ds = validate_dataset(load_dataset(str(folder_dataset), "folder", CLASSES))
    assert len(ds) == N and sorted(set(ds.labels)) == CLASSES
    assert ds.class_order == CLASSES


def test_folder_subset_of_classes(folder_dataset):
    ds = validate_dataset(load_dataset(folder_dataset, "folder", ["circle", "square"]))
    assert set(ds.labels) == {"circle", "square"} and len(ds) == 2 * PER_CLASS


def test_csv_input_accepted(csv_dataset):
    ds = validate_dataset(load_dataset(str(csv_dataset), "csv", "class_name"))
    assert len(ds) == N


def test_dataframe_manifest_accepted(csv_dataset, monkeypatch):
    df = pd.read_csv(csv_dataset)
    df["image_path"] = [str(csv_dataset.parent / p) for p in df["image_path"]]
    ds = validate_dataset(load_dataset(df, "csv", "class_name"))
    assert len(ds) == N


@pytest.mark.parametrize("fixture", ["json_dataset", "jsonl_dataset"])
def test_json_and_jsonl_input_accepted(fixture, request):
    path = request.getfixturevalue(fixture)
    ds = validate_dataset(load_dataset(str(path), "json", "class_name"))
    assert len(ds) == N


@pytest.mark.parametrize("shape_kind", ["NHW", "NHW1", "NHW3"])
def test_array_input_shapes_accepted(array_dataset, shape_kind):
    X, y = array_dataset
    if shape_kind == "NHW":
        X = X.mean(axis=3).astype(np.uint8)
    elif shape_kind == "NHW1":
        X = X.mean(axis=3, keepdims=True).astype(np.uint8)
    ds = validate_dataset(load_dataset(X, "array", y))
    assert len(ds) == N


def test_dataframe_with_image_arrays(array_dataset):
    X, y = array_dataset
    df = pd.DataFrame({"image": list(X), "label": y})
    ds = validate_dataset(load_dataset(df, "array", "label"))
    assert len(ds) == N


# ---------------- missing / corrupted / unsupported files ------------------
def test_missing_and_corrupted_files_are_skipped_and_reported(folder_dataset, manifest_records):
    (folder_dataset / "circle" / "broken.png").write_bytes(b"this is not a png")
    (folder_dataset / "circle" / "empty.jpg").write_bytes(b"")
    (folder_dataset / "square" / "notes.txt").write_text("hello")
    recs = manifest_records + [
        {"image_path": "circle/broken.png", "class_name": "circle"},
        {"image_path": "circle/does_not_exist.png", "class_name": "circle"},
        {"image_path": "square/notes.txt", "class_name": "square"},
        {"image_path": None, "class_name": "square"},
    ]
    csv = folder_dataset / "with_bad.csv"
    pd.DataFrame(recs).to_csv(csv, index=False)

    ds = validate_dataset(load_dataset(csv, "csv", "class_name"))
    assert len(ds) == N
    reasons = {s["path"].split("/")[-1]: s["reason"] for s in ds.skipped}
    assert "corrupted" in reasons["broken.png"]
    assert reasons["does_not_exist.png"] == "file not found"
    assert "unsupported extension" in reasons["notes.txt"]
    assert len(ds.skipped) == 4
    assert any("Skipped 4 invalid sample" in w for w in ds.warnings)

    # folder loader also skips (broken.png, empty.jpg, notes.txt)
    fds = validate_dataset(load_dataset(folder_dataset, "folder", CLASSES))
    assert len(fds) == N and len(fds.skipped) == 3


def test_corrupted_array_sample_skipped(array_dataset):
    X, y = array_dataset
    X = X.astype(np.float32)
    X[0, 0, 0, 0] = np.nan
    ds = validate_dataset(load_dataset(X, "array", y))
    assert len(ds) == N - 1 and ds.skipped[0]["path"] == "array[0]"


# ---------------- validation errors ----------------------------------------
def test_nonexistent_dataset_raises(tmp_path):
    with pytest.raises(DatasetValidationError, match="does not exist"):
        load_dataset(tmp_path / "nope", "folder", ["a", "b"])


def test_type_mismatch_raises(csv_dataset, folder_dataset, array_dataset):
    with pytest.raises(DatasetValidationError):
        load_dataset(csv_dataset, "folder", CLASSES)        # file given as folder
    with pytest.raises(DatasetValidationError):
        load_dataset(folder_dataset, "csv", "class_name")   # folder given as csv
    with pytest.raises(DatasetValidationError):
        load_dataset(csv_dataset, "json", "class_name")     # csv given as json
    with pytest.raises(DatasetValidationError):
        load_dataset(str(csv_dataset), "array", array_dataset[1])
    with pytest.raises(DatasetValidationError):
        load_dataset(folder_dataset, "parquet", CLASSES)


def test_manifest_missing_columns(folder_dataset):
    bad = folder_dataset / "bad.csv"
    pd.DataFrame({"path": ["a.png"], "class_name": ["x"]}).to_csv(bad, index=False)
    with pytest.raises(DatasetValidationError, match="image_path"):
        load_dataset(bad, "csv", "class_name")
    j = folder_dataset / "bad.json"
    j.write_text(json.dumps([{"image_path": "circle/circle_000.png"}]))
    with pytest.raises(DatasetValidationError, match="label field"):
        load_dataset(j, "json", "class_name")


def test_label_count_mismatch(array_dataset):
    X, y = array_dataset
    with pytest.raises(DatasetValidationError, match="does not equal"):
        load_dataset(X, "array", y[:-1])


def test_bad_array_shape(array_dataset):
    X, y = array_dataset
    with pytest.raises(DatasetValidationError):
        load_dataset(X[..., :2], "array", y)


def test_single_class_rejected(array_dataset):
    X, _ = array_dataset
    with pytest.raises(DatasetValidationError, match="two target classes"):
        validate_dataset(load_dataset(X, "array", np.array(["a"] * len(X))))


def test_class_with_one_image_is_dropped(array_dataset):
    X, y = array_dataset
    y = y.copy()
    y[0] = "lonely"
    ds = validate_dataset(load_dataset(X, "array", y))
    assert "lonely" not in ds.labels
    assert any("lonely" in w for w in ds.warnings)


def test_split_impossible_raises(array_dataset):
    X, y = array_dataset
    # 6 samples, 3 classes -> only 2 test samples for 3 classes
    idx = [0, 1, 10, 11, 20, 21]
    with pytest.raises(StratifiedSplitError):
        validate_dataset(load_dataset(X[idx], "array", y[idx]))


def test_low_count_warning(array_dataset):
    X, y = array_dataset
    idx = list(range(0, 10)) + list(range(10, 20)) + [20, 21, 22]
    ds = validate_dataset(load_dataset(X[idx], "array", y[idx]))
    assert any("recommended minimum" in w for w in ds.warnings)
