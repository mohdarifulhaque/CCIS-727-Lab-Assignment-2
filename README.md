# Ariful_Haque_CV_Benchmarking

A reusable Python library that takes a labelled image dataset and, with **one function call**, benchmarks six classifiers on the same stratified split:

| Classical ML (flattened pixels) | Neural networks |
|---|---|
| Logistic Regression · Decision Tree · Random Forest · SVM (RBF) | Fully connected MLP · Simple CNN trained from scratch (PyTorch) |

It loads and validates the data, standardises every image, builds one reproducible 80/20 stratified split, trains all models, computes the same metrics for each, and saves tables, plots, confusion matrices, per-class reports and the full run configuration.

- **PyPI:** https://pypi.org/project/Ariful_Haque_CV_Benchmarking/
- **Version:** 1.0.0
- **Install:** `pip install Ariful_Haque_CV_Benchmarking`
- **Repository:** https://github.com/mohdarifulhaque/CCIS-727-Lab-Assignment-2

---

## 1. Installation

```bash
pip install Ariful_Haque_CV_Benchmarking
```

Requires Python ≥ 3.9. Dependencies (installed automatically): `numpy`, `pandas`, `scikit-learn`, `opencv-python-headless`, `matplotlib`, `torch`.

```python
from ariful_haque_cv_benchmarking import benchmark_image_classification
```

To work from the source repository instead:

```bash
git clone https://github.com/mohdarifulhaque/CCIS-727-Lab-Assignment-2.git
cd CCIS-727-Lab-Assignment-2
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest tests/
```

## 2. Public API

```python
def benchmark_image_classification(
    dataset,
    dataset_type: str,
    target_labels,
    color_mode: str,
) -> dict:
    """Load an image dataset, train all required classifiers,
    and return a complete benchmark comparison."""
```

| Parameter | Meaning |
|---|---|
| `dataset` | Dataset root directory, CSV/JSON/JSONL manifest path, pandas DataFrame, or NumPy image array |
| `dataset_type` | `"folder"`, `"csv"`, `"json"` or `"array"` |
| `target_labels` | Class-folder names (folder) · label-field name (csv/json) · DataFrame label column · 1-D label vector (array) |
| `color_mode` | `"grayscale"` (1 channel) or `"rgb"` (3 channels) |

Nothing else needs configuring. Image size, seed, epochs and output location are fixed internal constants (see [§5](#5-fixed-benchmark-protocol)), so every dataset is benchmarked under the same protocol.

## 3. The four supported dataset organisations

### 3.1 Class-folder directory

Each sub-folder name is a class. Supported extensions: PNG, JPG, JPEG, BMP, TIF, TIFF. Hidden files such as `.DS_Store` are ignored, and other files are skipped and reported.

```
animals/
├── cat/   cat_001.jpg, cat_002.jpg, ...
├── dog/   dog_001.jpg, ...
└── horse/ horse_001.jpg, ...
```

```python
results = benchmark_image_classification(
    dataset="./animals", dataset_type="folder",
    target_labels=["cat", "dog", "horse"], color_mode="rgb")
```

### 3.2 CSV manifest

The CSV needs an `image_path` column plus the label column named by `target_labels`. **Relative paths are resolved from the CSV file's own folder.** Absolute paths also work.

```
image_path,class_name
images/image001.jpg,cat
images/image002.jpg,dog
```

```python
results = benchmark_image_classification(
    dataset="./labels.csv", dataset_type="csv",
    target_labels="class_name", color_mode="rgb")
```

A pandas DataFrame with `image_path` and label columns is also accepted with `dataset_type="csv"`. Its relative paths resolve from the current working directory.

### 3.3 JSON or JSONL manifest

`.json` holds a list of records; `.jsonl` holds one record per line. Every record needs `image_path` and the label field. Relative paths resolve from the manifest's folder.

```json
[{"image_path": "images/image001.jpg", "class_name": "cat"},
 {"image_path": "images/image002.jpg", "class_name": "dog"}]
```

```python
results = benchmark_image_classification(
    dataset="./labels.jsonl", dataset_type="json",
    target_labels="class_name", color_mode="rgb")
```

### 3.4 NumPy array / in-memory

`dataset` has shape `(N, H, W)`, `(N, H, W, 1)` or `(N, H, W, 3)` (uint8, uint16 or float). `target_labels` is a 1-D vector of length N, holding strings or integers.

```python
results = benchmark_image_classification(
    dataset=X_images, dataset_type="array",
    target_labels=y_labels, color_mode="grayscale")
```

A DataFrame with an `image` column of arrays (or an `image_path` column) plus a label column is also accepted. Pass the column name as `target_labels`.

## 4. What the function does

1. **Validation.** It checks that the dataset exists and matches `dataset_type`, and that the required manifest fields and label vector length are present. Missing, unsupported, empty or corrupted images (and NaN/Inf arrays) are **skipped and reported** with path and reason. Classes with fewer than 2 valid images are dropped with a warning, because they cannot appear in both train and test. Classes below the recommended 5 images also get a warning. At least 2 classes must remain. If a stratified split is impossible, it raises `StratifiedSplitError` with a clear explanation.
2. **Standardisation.** Images are converted to the requested channel count (RGB→gray uses BT.601 luma, and gray→RGB repeats the channel). Each one is resized to **64×64 while preserving aspect ratio** (resize longest side, then centre zero-padding) and normalised to `float32` in **[0, 1]**. Tensors are `(N, 64, 64, 1)` or `(N, 64, 64, 3)`.
3. **Labels.** Labels are encoded as integers `0…K-1`. The class-name mapping is returned as `class_to_index`. Folder input keeps the `target_labels` order, and other inputs use natural sort.
4. **Representations.** From the same tensor it builds flattened vectors (4,096 gray / 12,288 RGB features) for LR, DT, RF, SVM and the MLP, and image tensors for the CNN.
5. **One split for all.** `train_test_split(test_size=0.20, stratify=y, random_state=42)` runs **once, on indices**. The same indices select rows from both representations. A split fingerprint (SHA-256 of the indices) is stored with every model's result to prove they all used the same split.
6. **Training and evaluation.** Each model is fitted on the training portion only, then evaluated on the untouched test portion. A model that crashes is reported as `failed` with its error message. It stays in the table rather than being dropped.

### Leakage prevention

- The `StandardScaler` for LR, SVM and MLP sits inside a scikit-learn `Pipeline`, so it is fitted on training data only.
- The MLP's early-stopping validation set and the CNN's validation set (10 %, stratified) are carved **from the training portion only**.
- There is no augmentation, no pretrained weights, no feature selection and no tuning against the test set. Configuration is identical for every dataset.

## 5. Fixed benchmark protocol

| Setting | Value |
|---|---|
| Image size | 64 × 64, letterboxed (aspect ratio preserved) |
| Pixel range | [0, 1] |
| Split | 80 % train / 20 % test, stratified, `random_state=42` |
| Logistic Regression | `Pipeline(StandardScaler, LogisticRegression(max_iter=1000, random_state=42))` |
| Decision Tree | `DecisionTreeClassifier(random_state=42)` |
| Random Forest | `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)` |
| SVM | `Pipeline(StandardScaler, SVC(kernel="rbf"))` |
| Neural Network | `Pipeline(StandardScaler, MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=100, early_stopping=True, random_state=42))` |
| Simple CNN | Conv(32,3×3,ReLU) → MaxPool 2×2 → Conv(64,3×3,ReLU) → MaxPool 2×2 → Flatten → Dense 128 ReLU → Dropout 0.30 → Dense K + Softmax |
| CNN training | PyTorch on CPU · Adam (lr 1e-3) · cross-entropy · ≤ 20 epochs · batch 32 · early stopping patience 3 on validation loss (best weights restored) · seed 42 |
| Metrics | Accuracy, Macro Precision/Recall/F1, Weighted F1 (`zero_division=0`), training time (s), inference time (ms per test image), confusion matrix, per-class report |
| Ranking | Macro F1 descending; ties go to the lower inference time |

The CNN emits logits during training because `CrossEntropyLoss` applies log-softmax internally. `predict_proba` applies the softmax explicitly.

## 6. Returned dictionary and saved files

```python
{
  "package_information": {"name": "Ariful_Haque_CV_Benchmarking", "version": "1.0.0"},
  "summary": <pandas.DataFrame, ranked>,
  "best_model": "Simple CNN",
  "dataset_information": {"dataset_type", "number_of_images", "number_of_classes", "class_names",
                          "class_to_index", "color_mode", "image_shape", "flattened_features",
                          "number_of_skipped_samples"},
  "split_information": {"training_samples", "testing_samples", "test_size", "random_seed", "stratified",
                        "split_fingerprint", "train_indices", "test_indices", "test_sources"},
  "class_distribution": {"full": {...}, "train": {...}, "test": {...}},
  "model_results": {model: {metrics, times, status, error, predictions, configuration, ...}},
  "confusion_matrices": {model: ndarray},
  "classification_reports": {model: DataFrame},
  "warnings": [...],
  "skipped_samples": [{"path", "reason"}, ...],
  "output_directory": ".../benchmark_results",
}
```

Outputs are written to `./benchmark_results/` in the current working directory:

```
benchmark_results/
├── benchmark_summary.csv
├── benchmark_metrics.json
├── run_configuration.json
├── class_distribution.png
├── model_comparison.png          # accuracy, macro F1, train time, inference time
├── prediction_examples.png       # correct / incorrect test predictions of the best model
├── test_predictions.csv          # every test image with each model's prediction
├── confusion_matrices/{logistic_regression,decision_tree,random_forest,svm,neural_network,simple_cnn}.png
└── classification_reports/{...same six names...}.csv
```

## 7. Repository layout

```
Ariful_Haque_CV_Benchmarking/
├── pyproject.toml · README.md · LICENSE
├── src/ariful_haque_cv_benchmarking/
│   ├── __init__.py            # public import + __version__
│   ├── _config.py             # fixed internal constants
│   ├── benchmark.py           # benchmark_image_classification()
│   ├── data_loader.py         # 4 loaders + validation
│   ├── preprocessing.py       # colour, letterbox resize, normalise, encode, split
│   ├── classical_models.py    # LR, DT, RF, SVM, MLP
│   ├── neural_models.py       # Simple CNN (PyTorch)
│   ├── evaluation.py          # metrics, reports, ranking
│   └── visualization.py       # all figures
├── examples/                  # 6 runnable examples + dataset download helper
├── tests/                     # pytest suite (50 tests)
└── results/                   # generated outputs of every example (committed)
```

## 8. Demonstrations

All examples are run from the repository root. They download their data on first use into `examples/data/` and write results into `results/<name>/benchmark_results/` (plus `console_output.txt`).

```bash
python examples/grayscale_example.py      # Demo 1: Fashion-MNIST, grayscale, NumPy array input
python examples/rgb_example.py            # Demo 2: CIFAR-10, RGB, CSV manifest input
python examples/folder_input_example.py   # class-folder input (cat/dog/horse)
python examples/csv_input_example.py      # CSV input, RGB images -> grayscale mode
python examples/json_input_example.py     # JSONL manifest input
python examples/array_input_example.py    # (N,28,28,1) array -> rgb mode
python examples/run_all_examples.py       # everything
```

| Input organisation | Demonstrated by |
|---|---|
| folder | `folder_input_example.py`, `tests/test_data_loaders.py`, `tests/test_benchmark.py` |
| csv | `rgb_example.py` (full benchmark), `csv_input_example.py`, tests |
| json / jsonl | `json_input_example.py`, tests (both `.json` and `.jsonl`) |
| array / DataFrame | `grayscale_example.py` (full benchmark), `array_input_example.py`, tests |

Reported numbers come from a Linux x86-64 CPU run (Python 3.13, scikit-learn 1.9, PyTorch 2.14). Metrics are reproducible across runs (seed 42). Timings depend on the machine.

### Demo 1: Fashion-MNIST (single channel, 10 classes)

**Data.** Fashion-MNIST official test split (10,000 images, 28×28 grayscale, MIT licence), downloaded from the `zalandoresearch/fashion-mnist` GitHub repository. **Subset:** 3,000 images, a stratified sample (`train_test_split(train_size=3000, stratify=labels, random_state=42)`), so 300 per class.

```python
X_images, y_labels = load_fashion_mnist_subset(n_samples=3000, seed=42)   # (3000, 28, 28) uint8
results = benchmark_image_classification(
    dataset=X_images, dataset_type="array", target_labels=y_labels, color_mode="grayscale")
```

**Size and distribution.** 3,000 images and 10 classes, 300 per class. The split is 2,400 train (240 per class) and 600 test (60 per class), with no skipped samples. See `class_distribution.png`.

| # | Model | Acc. | Macro Prec. | Macro Rec. | Macro F1 | Weighted F1 | Train (s) | Infer (ms/img) |
|---|---|---|---|---|---|---|---|---|
| 1 | **Simple CNN** | **0.817** | 0.821 | 0.817 | **0.815** | 0.815 | 34.0 | 0.68 |
| 2 | Neural Network | 0.808 | 0.808 | 0.808 | 0.807 | 0.807 | 4.6 | 0.015 |
| 3 | SVM | 0.808 | 0.808 | 0.808 | 0.803 | 0.803 | 4.7 | 3.22 |
| 4 | Random Forest | 0.805 | 0.799 | 0.805 | 0.799 | 0.799 | 4.5 | 0.091 |
| 5 | Logistic Regression | 0.750 | 0.755 | 0.750 | 0.750 | 0.750 | 15.6 | 0.024 |
| 6 | Decision Tree | 0.688 | 0.687 | 0.688 | 0.686 | 0.686 | 4.5 | 0.008 |

**Best model: Simple CNN.** Figures: [`model_comparison.png`](results/fashion_mnist_grayscale/benchmark_results/model_comparison.png), [`confusion_matrices/`](results/fashion_mnist_grayscale/benchmark_results/confusion_matrices), [`prediction_examples.png`](results/fashion_mnist_grayscale/benchmark_results/prediction_examples.png).

**Interpretation.**

- *Accuracy and Macro F1.* The classes are balanced, so accuracy ≈ Macro F1 ≈ Weighted F1. The CNN (0.815 Macro F1) wins, but the MLP, SVM and Random Forest are within 1.5 points. On centred, background-free 28×28 garments, raw pixel intensities already separate most classes. The single Decision Tree overfits (0.686), and Logistic Regression is limited by its linear boundary (0.750).
- *Computational cost.* The CNN is the most expensive to train (~34 s; early stopping kicked in after 12 epochs, with the best at epoch 9). The MLP reaches 99 % of its F1 at ~13 % of the training time and is ~45× faster at inference. The SVM has the slowest inference (3.2 ms/img), because it compares every test image with all support vectors.
- *Common confusions.* The upper-body garments get mixed up: Shirt → T-shirt/top (24 of 60), Coat ↔ Shirt, Pullover → Coat/Shirt. Trousers, bags, sneakers, sandals and ankle boots are nearly perfect.

### Demo 2: CIFAR-10 (RGB, 10 classes, CSV manifest)

**Data.** CIFAR-10 test images (32×32 RGB) as individual JPEGs from the `YoongiKim/CIFAR-10-images` GitHub mirror. **Subset:** the first 300 images (`0000.jpg`–`0299.jpg`) of each class, so 3,000 images. This is deterministic and balanced. The helper writes `labels.csv` (`image_path,class_name`, relative paths), `labels.json` and `labels.jsonl`.

```python
results = benchmark_image_classification(
    dataset="examples/data/cifar10_subset/labels.csv", dataset_type="csv",
    target_labels="class_name", color_mode="rgb")
```

**Size and distribution.** 3,000 images and 10 classes, 300 per class. The split is 2,400 train (240 per class) and 600 test (60 per class), with no skipped samples.

| # | Model | Acc. | Macro Prec. | Macro Rec. | Macro F1 | Weighted F1 | Train (s) | Infer (ms/img) |
|---|---|---|---|---|---|---|---|---|
| 1 | **SVM** | 0.412 | 0.413 | 0.412 | **0.408** | 0.408 | 47.6 | 45.75 |
| 2 | Simple CNN | **0.423** | 0.400 | 0.423 | 0.405 | 0.405 | 43.8 | 1.23 |
| 3 | Random Forest | 0.388 | 0.383 | 0.388 | 0.383 | 0.383 | 28.1 | 0.13 |
| 4 | Neural Network | 0.332 | 0.333 | 0.332 | 0.331 | 0.331 | 9.2 | 0.039 |
| 5 | Decision Tree | 0.253 | 0.258 | 0.253 | 0.254 | 0.254 | 23.8 | 0.015 |
| 6 | Logistic Regression | 0.235 | 0.241 | 0.235 | 0.237 | 0.237 | 77.4 | 0.095 |

**Best model by Macro F1: SVM.** The CNN has the highest accuracy, but its per-class precision is less balanced (Macro Precision 0.400 vs 0.413), so its Macro F1 is 0.003 lower.

**Interpretation.**

- *Accuracy and Macro F1.* Natural RGB scenes are much harder than Fashion-MNIST. Every model sits far below its Demo 1 score (chance = 0.10). With only 240 training images per class and 12,288 raw features, no model has enough data. The RBF-SVM and the from-scratch CNN tie at the top (~0.41). Logistic Regression is at the bottom: with 12,288 features and only 2,400 samples a linear model on raw pixels overfits pixel-level noise and generalises poorly. It is also the slowest to train (77 s).
- *Computational cost.* The SVM and CNN are similar in accuracy but very different to deploy. The SVM needs **~46 ms per image** (kernel evaluations against many support vectors), while the CNN needs ~1.2 ms. Random Forest is a good speed/accuracy compromise (0.38 F1 at 0.13 ms/img). For deployment the CNN is the better choice, and it would benefit most from more data or augmentation (excluded here by design).
- *Common confusions.* For the best model: dog → cat (17 of 60) and cat → dog (13), airplane → ship (15, shared blue backgrounds), deer → frog (15) and bird → deer (14). These are animals with similar colours, textures and poses at 32×32 resolution.

### Smaller input-organisation examples (3 classes, 900 images each)

| Example | Input | Mode | Best model (Macro F1) |
|---|---|---|---|
| `folder_input_example.py` | folder: cat / dog / horse | rgb | Simple CNN (0.596) |
| `csv_input_example.py` | CSV: airplane / automobile / ship | grayscale (from RGB files) | SVM (0.653) |
| `json_input_example.py` | JSONL: bird / deer / frog | rgb | Simple CNN (0.562) |
| `array_input_example.py` | `(900, 28, 28, 1)` array: Trouser / Sneaker / Bag | rgb (from 1 channel) | Random Forest (0.994) |

In the array example Random Forest and Simple CNN have **identical** Macro F1 (0.9944). Random Forest ranks first because of the tie-break rule (lower inference time: 0.32 vs 0.99 ms/img).

## 9. Tests

```bash
pytest tests/
```

There are 50 tests (≈ 1.5 min on CPU). They cover:

- folder, CSV, DataFrame, JSON, JSONL and all three array shapes being accepted;
- missing, corrupted, empty, unsupported and NaN samples being skipped and reported;
- type-mismatch, missing-column, label-count, single-class and impossible-split errors;
- 1 channel for grayscale and 3 for RGB, identical 64×64 dimensions, [0, 1] range, letterbox padding;
- label encoding round-trip;
- no train/test overlap, stratified proportions and reproducibility;
- scaler fitted on training data only, and the CNN architecture and hyper-parameters;
- the summary having six rows sorted by Macro F1, the same split fingerprint for all models, and every model predicting every test image;
- all output files being generated and failed models being reported;
- the `ariful_haque_cv_benchmarking` import path and the package name/version metadata.

## 10. Building and publishing (maintainer notes)

```bash
pip install build twine
python -m build                       # creates dist/*.tar.gz and dist/*.whl
twine check dist/*
twine upload --repository testpypi dist/*   # optional rehearsal
twine upload dist/*                   # publish to PyPI (needs a PyPI API token)
```

Then, in a clean environment, check the release:

```bash
python -m venv /tmp/cleanenv && source /tmp/cleanenv/bin/activate
pip install Ariful_Haque_CV_Benchmarking
python -c "from ariful_haque_cv_benchmarking import benchmark_image_classification, __version__; print(__version__)"
```

## 11. Dataset licences

- **Fashion-MNIST** © Zalando SE, MIT License.
- **CIFAR-10** by Krizhevsky, Nair and Hinton (2009), *Learning Multiple Layers of Features from Tiny Images*. The images are used for academic, non-commercial benchmarking.

## License

MIT © 2026 Mohd Ariful Haque
