"""Demonstration 2 - RGB dataset (CIFAR-10, 10 classes) from a CSV manifest.

Input organisation: CSV manifest (dataset_type="csv") - the required
manifest-based full benchmark.
Subset: the first 300 test images of every CIFAR-10 class = 3,000 images.

Run from the repository root:   python examples/rgb_example.py
Outputs: results/cifar10_rgb/benchmark_results/
"""
from _demo_data import prepare_cifar10_subset, print_report, results_dir

from ariful_haque_cv_benchmarking import benchmark_image_classification

root = prepare_cifar10_subset(per_class=300)          # writes labels.csv / .json / .jsonl

with results_dir("cifar10_rgb"):
    results = benchmark_image_classification(
        dataset=str(root / "labels.csv"),
        dataset_type="csv",
        target_labels="class_name",
        color_mode="rgb",
    )
print_report(results)
