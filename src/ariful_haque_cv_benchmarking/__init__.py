"""Ariful_Haque_CV_Benchmarking.

Benchmark classical machine-learning and neural-network image classifiers on a
labelled image dataset with a single function call::

    from ariful_haque_cv_benchmarking import benchmark_image_classification

    results = benchmark_image_classification(
        dataset="./animals",
        dataset_type="folder",
        target_labels=["cat", "dog", "horse"],
        color_mode="rgb",
    )
"""

from ._config import PACKAGE_NAME, __version__
from .benchmark import benchmark_image_classification

__all__ = ["benchmark_image_classification", "PACKAGE_NAME", "__version__"]
