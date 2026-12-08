"""JSON / JSONL manifest input.

Writes a 3-class JSONL manifest (bird, deer, frog) - one record per line - and
benchmarks it. A plain JSON list works the same way (see labels.json).
Run from the repository root:   python examples/json_input_example.py
Outputs: results/json_input_example/benchmark_results/
"""
import json

from _demo_data import prepare_cifar10_subset, print_report, results_dir

from ariful_haque_cv_benchmarking import benchmark_image_classification

root = prepare_cifar10_subset(per_class=300)
records = json.loads((root / "labels.json").read_text())
subset = [r for r in records if r["class_name"] in ("bird", "deer", "frog")]
jsonl_path = root / "labels_3class.jsonl"
jsonl_path.write_text("\n".join(json.dumps(r) for r in subset) + "\n")

with results_dir("json_input_example"):
    results = benchmark_image_classification(
        dataset=str(jsonl_path),
        dataset_type="json",
        target_labels="class_name",
        color_mode="rgb",
    )
print_report(results)
