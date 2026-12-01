# Reliable ML Under Distribution Shift

A reproducible benchmark for studying **classification reliability under input distribution shift**. The project compares classical and neural models, evaluates confidence calibration, and tests confidence-based out-of-distribution (OOD) detection on Fashion-MNIST.

> **Research status:** This repository contains the experiment code and automated tests. Previous result files were removed because the earlier data pipeline mixed Fashion-MNIST's official training and test partitions before splitting. Results must be regenerated with the corrected protocol before quantitative claims are made.

## Research questions

1. How does classification performance change under controlled image corruptions?
2. Does post-hoc probability calibration improve confidence reliability on clean and shifted inputs?
3. Can confidence-derived scores distinguish in-distribution images from corrupted inputs?
4. How do the conclusions differ between classical machine-learning models and neural networks?

## Methods

### Dataset and split protocol

- **Primary dataset:** Fashion-MNIST (70,000 grayscale 28×28 images across 10 classes).
- **Official split is preserved:** the canonical 60,000-image training partition is split into train and validation subsets using stratified sampling; the canonical 10,000-image test partition remains untouched for final evaluation.
- **Training cap:** `max_train_size` optionally subsamples only the training subset, using stratified sampling. The default configuration caps it at 30,000 examples.
- **Fallback:** scikit-learn's `digits` dataset is used only if Fashion-MNIST cannot be downloaded and `allow_fallback` is enabled. Fallback use is recorded in result provenance and must not be compared as if it were Fashion-MNIST.
- Pixel values are converted to `float32` in `[0, 1]`.

The official test set is not used for training, validation, calibration fitting, hyperparameter selection, or early stopping. For the digits fallback (which has no predefined official test split), deterministic stratified train/validation/test partitions are created.

### Models

| Model | Family | Implementation |
|---|---|---|
| Multinomial Logistic Regression | Linear | scikit-learn |
| Random Forest | Tree ensemble | scikit-learn |
| MLP | Neural network | PyTorch |
| CNN | Neural network | PyTorch |

### Calibration

- Uncalibrated model probabilities
- Temperature scaling where model logits are available
- Multiclass one-vs-rest isotonic regression

Calibration is fitted on validation data only. Reported calibration metrics include expected calibration error (ECE), maximum calibration error (MCE), Brier score, and negative log-likelihood (NLL).

### Distribution shift

The benchmark applies five deterministic synthetic corruptions at severity levels 1–5:

- Gaussian noise
- Brightness change
- Contrast change
- Gaussian blur
- Pixel dropout

These transformations represent controlled corruption, not the full range of real-world or semantic distribution shifts.

### OOD detection

The OOD protocol compares clean test images (in-distribution) with a configured corrupted version of the test images (OOD). It evaluates:

- Negative maximum softmax probability (MSP)
- Predictive entropy
- Free energy / energy score when logits are available

Metrics include AUROC, AUPR (OOD treated as the positive class), and FPR at 95% TPR. A corruption-based OOD benchmark should not be interpreted as evidence of performance on arbitrary unknown classes or real-world OOD data.

## Repository structure

```text
reliable-ml-under-distribution-shift/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── requirements-dev.txt
├── run_all.py
├── configs/
│   └── experiment_config.json
├── data/
│   └── .gitkeep
├── results/
│   └── .gitkeep
├── src/
│   ├── calibration.py
│   ├── config.py
│   ├── data_pipeline.py
│   ├── distribution_shift.py
│   ├── evaluate.py
│   ├── models.py
│   ├── ood_detection.py
│   └── visualization.py
└── tests/
    ├── conftest.py
    ├── test_calibration.py
    ├── test_data_pipeline.py
    ├── test_evaluation.py
    └── test_models.py
```

## Setup

Python 3.10–3.12 is recommended.

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### macOS / Linux

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

If you need a CUDA-enabled PyTorch build, install the appropriate PyTorch wheel for your CUDA version using the official PyTorch installation selector, then install the remaining dependencies from `requirements.txt`.

## Run tests

```bash
python -m pytest -q
```

Tests use the small scikit-learn digits fixture where possible and do not require downloading Fashion-MNIST.

## Run the benchmark

```bash
python run_all.py
```

On the first run, Fashion-MNIST is downloaded to `data/fashion_mnist_raw/`. The benchmark writes machine-readable metrics to `results/results.json` and figures to `results/plots/`. Runtime depends on hardware, especially for neural network training. Do not report results from a run that used the `digits` fallback as Fashion-MNIST results; check `dataset.source` in the JSON output.

## Reproducibility

All experiment settings are stored in `configs/experiment_config.json`. The configuration includes random seeds, model hyperparameters, calibration settings, corruption types, severity levels, and OOD settings. The result JSON records dataset provenance and split sizes. For a publishable comparison, report the exact configuration, software versions, hardware, seed aggregation method, and whether the primary dataset or fallback was used.

## Limitations and threats to validity

- Fashion-MNIST is a small grayscale image benchmark and does not represent complex production data.
- Corruptions are synthetic and do not cover semantic shifts, domain changes, or adversarial examples.
- Confidence-based OOD detection can fail on unfamiliar inputs; results depend on the chosen corruption and score.
- Calibration metrics such as ECE depend on binning choices.
- The default training cap and epoch budget trade compute cost for iteration speed; they are not intended to establish state-of-the-art accuracy.
- Results should be regenerated and independently checked before being used in a paper, application, or public claim.

## Responsible reporting

This repository is an educational and experimental benchmark, not a certified safety system. A model's confidence score is not a guarantee that a prediction is correct. Keep the official test partition isolated and describe the limitations of synthetic corruption and the selected OOD protocol when presenting findings.

## Citation

See [`CITATION.cff`](CITATION.cff). If you build on this work, cite the repository version you used and cite the original Fashion-MNIST dataset paper.

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
