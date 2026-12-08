import numpy as np
import pytest

from ariful_haque_cv_benchmarking._config import IMAGE_SIZE
from ariful_haque_cv_benchmarking.preprocessing import (
    decode_labels,
    encode_labels,
    flatten_images,
    letterbox_resize,
    preprocess_images,
)


@pytest.fixture
def mixed_images():
    rng = np.random.default_rng(0)
    return [
        (rng.random((30, 50, 3)) * 255).astype(np.uint8),   # RGB, wide
        (rng.random((80, 20)) * 255).astype(np.uint8),       # grayscale, tall
        rng.random((64, 64, 1)).astype(np.float32),          # float [0,1], 1 channel
        (rng.random((100, 100)) * 65535).astype(np.uint16),  # 16-bit
        (rng.random((10, 10, 3)) * 255).astype(np.float64),  # float 0-255
    ]


def test_grayscale_has_one_channel(mixed_images):
    X = preprocess_images(mixed_images, "grayscale")
    assert X.shape == (5, IMAGE_SIZE, IMAGE_SIZE, 1)
    assert flatten_images(X).shape == (5, 64 * 64)


def test_rgb_has_three_channels(mixed_images):
    X = preprocess_images(mixed_images, "rgb")
    assert X.shape == (5, IMAGE_SIZE, IMAGE_SIZE, 3)
    assert flatten_images(X).shape == (5, 64 * 64 * 3)
    # a grayscale source becomes three identical channels
    assert np.allclose(X[1, ..., 0], X[1, ..., 1]) and np.allclose(X[1, ..., 1], X[1, ..., 2])


def test_identical_dimensions_and_unit_range(mixed_images):
    for mode in ("grayscale", "rgb"):
        X = preprocess_images(mixed_images, mode)
        assert len({x.shape for x in X}) == 1
        assert X.dtype == np.float32
        assert X.min() >= 0.0 and X.max() <= 1.0


def test_aspect_ratio_preserved_by_padding():
    img = np.ones((32, 64, 1), dtype=np.float32)   # 2:1 wide white image
    out = letterbox_resize(img, 64)
    assert out.shape == (64, 64, 1)
    assert np.all(out[:16] == 0) and np.all(out[-16:] == 0)   # padded top/bottom
    assert np.allclose(out[16:48], 1.0)                         # content not stretched


def test_rgb_to_gray_conversion_values():
    red = np.zeros((8, 8, 3), np.uint8)
    red[..., 0] = 255
    g = preprocess_images([red], "grayscale")[0, 32, 32, 0]
    assert abs(g - 0.299) < 0.01   # ITU-R BT.601 luma weight of red


def test_invalid_color_mode(mixed_images):
    with pytest.raises(ValueError):
        preprocess_images(mixed_images, "hsv")


def test_label_encoding_roundtrip():
    labels = ["dog", "cat", "horse", "cat", "dog"]
    y, names = encode_labels(labels)
    assert names == ["cat", "dog", "horse"]
    assert y.tolist() == [1, 0, 2, 0, 1]
    assert decode_labels(y, names) == labels


def test_label_encoding_keeps_folder_order_and_numeric_sort():
    y, names = encode_labels(["b", "a", "c"], class_order=["c", "b", "a"])
    assert names == ["c", "b", "a"] and y.tolist() == [1, 2, 0]
    y, names = encode_labels(["10", "2", "1"])
    assert names == ["1", "2", "10"]
