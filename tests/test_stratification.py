import numpy as np
import pytest

from ariful_haque_cv_benchmarking.data_loader import StratifiedSplitError
from ariful_haque_cv_benchmarking.preprocessing import split_fingerprint, stratified_split


@pytest.fixture
def labels():
    # imbalanced 3-class problem
    return np.array([0] * 50 + [1] * 30 + [2] * 20)


def test_train_test_do_not_overlap_and_cover_everything(labels):
    tr, te = stratified_split(labels)
    assert len(np.intersect1d(tr, te)) == 0
    assert len(tr) + len(te) == len(labels)
    assert len(te) == 20 and len(tr) == 80


def test_split_is_stratified(labels):
    tr, te = stratified_split(labels)
    full = np.bincount(labels) / len(labels)
    assert np.allclose(np.bincount(labels[tr]) / len(tr), full, atol=0.02)
    assert np.allclose(np.bincount(labels[te]) / len(te), full, atol=0.02)
    assert np.bincount(labels[te]).tolist() == [10, 6, 4]


def test_split_is_reproducible(labels):
    a = stratified_split(labels)
    b = stratified_split(labels)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert split_fingerprint(*a) == split_fingerprint(*b)
    c = stratified_split(labels, seed=7)
    assert split_fingerprint(*a) != split_fingerprint(*c)


def test_impossible_split_raises():
    with pytest.raises(StratifiedSplitError):
        stratified_split(np.array([0, 0, 1, 1, 2, 2]))
