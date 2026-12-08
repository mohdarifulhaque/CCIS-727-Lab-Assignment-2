"""Class-folder input: data/cifar10_subset/images/<class>/*.jpg

Uses three classes (cat, dog, horse) exactly like the assignment example.
Run from the repository root:   python examples/folder_input_example.py
Outputs: results/folder_input_example/benchmark_results/
"""
from _demo_data import prepare_cifar10_subset, print_report, results_dir

from ariful_haque_cv_benchmarking import benchmark_image_classification

root = prepare_cifar10_subset(per_class=300)

with results_dir("folder_input_example"):
    results = benchmark_image_classification(
        dataset=str(root / "images"),
        dataset_type="folder",
        target_labels=["cat", "dog", "horse"],
        color_mode="rgb",
    )
print_report(results)
