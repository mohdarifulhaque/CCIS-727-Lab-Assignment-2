"""Demonstration 1 - single-channel dataset (Fashion-MNIST, 10 classes).

Input organisation: NumPy array (dataset_type="array").
Subset: 3,000 images drawn with a stratified sample (random_state=42) from the
official 10,000-image Fashion-MNIST test split (300 images per class).

Run from the repository root:   python examples/grayscale_example.py
Outputs: results/fashion_mnist_grayscale/benchmark_results/
"""
from _demo_data import load_fashion_mnist_subset, print_report, results_dir

from ariful_haque_cv_benchmarking import benchmark_image_classification

X_images, y_labels = load_fashion_mnist_subset(n_samples=3000, seed=42)  # (3000, 28, 28) uint8

with results_dir("fashion_mnist_grayscale"):
    results = benchmark_image_classification(
        dataset=X_images,
        dataset_type="array",
        target_labels=y_labels,
        color_mode="grayscale",
    )
print_report(results)
