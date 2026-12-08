"""CSV manifest input (image_path,class_name) with relative paths.

Builds a 3-class manifest (airplane, automobile, ship) from the CIFAR-10 subset
and benchmarks it in *grayscale* mode to show RGB -> 1-channel conversion.
Run from the repository root:   python examples/csv_input_example.py
Outputs: results/csv_input_example/benchmark_results/
"""
import pandas as pd
from _demo_data import prepare_cifar10_subset, print_report, results_dir

from ariful_haque_cv_benchmarking import benchmark_image_classification

root = prepare_cifar10_subset(per_class=300)
manifest = pd.read_csv(root / "labels.csv")
subset = manifest[manifest["class_name"].isin(["airplane", "automobile", "ship"])]
csv_path = root / "labels_3class.csv"           # same folder -> relative paths still resolve
subset.to_csv(csv_path, index=False)

with results_dir("csv_input_example"):
    results = benchmark_image_classification(
        dataset=str(csv_path),
        dataset_type="csv",
        target_labels="class_name",
        color_mode="grayscale",
    )
print_report(results)
