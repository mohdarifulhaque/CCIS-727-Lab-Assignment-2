# Submission checklist – Lab Assignment 2

| # | Requirement | Status / action |
|---|---|---|
| 1 | Public GitHub repository | Committed locally – push to https://github.com/mohdarifulhaque/CCIS-727-Lab-Assignment-2 (make the repo public) |
| 2 | Public PyPI package | **TODO** – `python -m build && twine check dist/* && twine upload dist/*` (needs a PyPI account + API token). Project link: https://pypi.org/project/Ariful_Haque_CV_Benchmarking/ · Version 1.0.0 · `pip install Ariful_Haque_CV_Benchmarking` |
| 3 | README (install, 4 dataset organisations, API, examples, interpretation) | Done – `README.md` |
| 4 | pyproject.toml, version, license, dependencies, build metadata | Done – `twine check` passes |
| 5 | Two full demonstrations (1-channel + RGB) | Done – `results/fashion_mnist_grayscale/`, `results/cifar10_rgb/` (CSV manifest) |
| 6 | Folder / CSV / JSON(L) / array support shown | Done – 4 examples + tests |
| 7 | Unit tests + generated result files | Done – `pytest tests/` (50 passed), `results/` |
| 8 | 5–7 min demo video | **TODO** – show `pip install`, import, running an example, `results/` outputs, repo layout |

Final quality check (after publishing): fresh venv → `pip install Ariful_Haque_CV_Benchmarking` →
`python -c "from ariful_haque_cv_benchmarking import benchmark_image_classification"` → `pytest tests/` →
`python examples/run_all_examples.py`.
