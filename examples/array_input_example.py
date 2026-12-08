"""NumPy array input with an explicit channel axis: shape (N, 28, 28, 1).

Three Fashion-MNIST classes (Trouser, Sneaker, Bag) are benchmarked in *rgb*
mode to show 1-channel -> 3-channel conversion.
Run from the repository root:   python examples/array_input_example.py
Outputs: results/array_input_example/benchmark_results/
"""
import numpy as np
from _demo_data import load_fashion_mnist_subset, print_report, results_dir

from ariful_haque_cv_benchmarking import benchmark_image_classification

X, y = load_fashion_mnist_subset(n_samples=3000, seed=42)
y = np.array(y)
keep = np.isin(y, ["Trouser", "Sneaker", "Bag"])
X_images = X[keep][..., np.newaxis]          # (900, 28, 28, 1)
y_labels = y[keep]

with results_dir("array_input_example"):
    results = benchmark_image_classification(
        dataset=X_images,
        dataset_type="array",
        target_labels=y_labels,
        color_mode="rgb",
    )
print_report(results)
