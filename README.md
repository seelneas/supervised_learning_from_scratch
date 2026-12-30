# Supervised Learning from Scratch — HTRU2 Pulsar Detection

Selamawit Elias

Pure-NumPy implementations of **K-Nearest Neighbors (KNN)** and a **single-unit Linear Classifier** (with 8 activation functions), complete with leak-free preprocessing, binary classification metrics, reproducible experiments, a saved model bundle, a CLI predictor, and a Streamlit web interface.

All core ML algorithms, splitting, scaling, and evaluation metrics are implemented from scratch using **Python and NumPy only** (no scikit-learn, PyTorch, or TensorFlow).

---

## Highlights

- **Pure-NumPy core (`src/`):** `StandardScaler`, stratified train/val/test splitting, zero-division-safe binary metrics, chunked/batched `KNNClassifier`, and `LinearClassifier` supporting 8 activations.
- **Strict validation discipline:** A single seeded (`seed=42`) stratified 70/15/15 split is used throughout. Scaling statistics are fitted **only on the training set**; all hyperparameter sweeps, scaling ablations, and threshold tuning use the **validation set only**; the held-out **test set** is evaluated once on locked configurations.
- **Safe model persistence:** Trained models and the fitted `StandardScaler` are saved as a compressed pure-NumPy archive (`models/htru2_models.npz`, loaded with `allow_pickle=False`).
- **Ready to run:** Precomputed experiment results (`experiments/results/`), figures, and the trained model bundle are included, so you can immediately run tests, CLI predictions, or the Streamlit app—or re-run `experiments/run_experiments.py` to regenerate everything.

---

## Repository Structure

```text
.
├── app.py                          # Minimal Streamlit UI for interactive candidate classification
├── predict.py                      # CLI inference tool (random CSV row or 8 raw feature values)
├── requirements.txt                # Project dependencies
├── LICENSE                         # MIT License
├── data/
│   └── HTRU_2.csv                  # UCI HTRU2 Pulsar Candidate dataset (17,898 rows, no header)
├── models/
│   └── htru2_models.npz            # Saved scaler + best KNN, Linear, and Sigmoid models (no pickle)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # CSV loader, stratified split, train-only StandardScaler
│   ├── metrics.py                  # Confusion matrix, accuracy, precision, recall, F1, macro F1
│   ├── knn.py                      # Pure-NumPy KNN (Euclidean/Manhattan, batched, deterministic ties)
│   └── linear_classifier.py        # Pure-NumPy single-unit linear classifier (8 activations)
├── experiments/
│   ├── run_experiments.py          # End-to-end tuning, ablation, evaluation, plotting, and saving
│   └── results/                    # Generated CSV tables, PNG plots, and run_metadata.json
└── tests/
    └── test_models.py              # 21 unit tests covering preprocessing, metrics, KNN, and Linear
```

**Dependency roles:** `numpy` powers the entire `src/` package and inference pipeline; `pandas` and `matplotlib` are used only in `experiments/run_experiments.py` for saving tables and figures; `pytest` runs unit tests; `streamlit` powers `app.py`.

---

## Dataset: HTRU2 Pulsar Candidates

`data/HTRU_2.csv` contains **17,898** pulsar candidates with **8 continuous features** (no header row) and a binary target (`0 = RFI / Noise`, `1 = Real Pulsar`).

### Stratified Split (`seed=42`)

| Split | Samples | Class 0 (Noise) | Class 1 (Pulsar) | Positive Rate |
| :--- | ---: | ---: | ---: | ---: |
| Train (70%) | 12,528 | 11,381 | 1,147 | 9.16% |
| Validation (15%) | 2,685 | 2,439 | 246 | 9.16% |
| Test (15%) | 2,685 | 2,439 | 246 | 9.16% |
| **Total** | **17,898** | **16,259** | **1,639** | **9.16%** |

Because only **9.16%** of candidates are real pulsars, accuracy alone is misleading (a dummy classifier that always predicts `0` gets **90.84%** accuracy with **0.00** F1). This project selects models using **positive-class F1** and also reports **Macro F1**, **Precision**, and **Recall**.

### Features & Scale Disparity

| Feature | Full Min | Full Max | Full Std | Train Mean | Train Std |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Profile_mean` | 5.81 | 192.62 | 25.65 | 111.04 | 25.61 |
| `Profile_stdev` | 24.77 | 98.78 | 6.84 | 46.53 | 6.85 |
| `Profile_skewness` | -1.88 | 8.07 | 1.06 | 0.48 | 1.06 |
| `Profile_kurtosis` | -1.79 | 68.10 | 6.17 | 1.77 | 6.14 |
| `DM_mean` | 0.21 | 223.39 | 29.47 | 12.58 | 29.41 |
| `DM_stdev` | 7.37 | 110.64 | 19.47 | 26.36 | 19.46 |
| `DM_skewness` | -3.14 | 34.54 | 4.51 | 8.28 | 4.48 |
| `DM_kurtosis` | -1.98 | 1191.00 | 106.51 | 104.15 | 105.01 |

Feature standard deviations span roughly **100×** (from `1.06` to `106.51`), making train-only Z-score standardization critical for both distance-based KNN and gradient-based linear models.

---

## Implemented Modules (`src/`)

### `src/preprocessing.py`
- `load_htru2(csv_path)` — loads `HTRU_2.csv` as `float64` features and `int64` binary labels with schema, NaN, and label checks.
- `stratified_split(X, y, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42)` — shuffles indices independently per class, producing disjoint and exhaustive splits that preserve class balance.
- `StandardScaler` — computes population mean and std (`ddof=0`) on `X_train` only, guards zero-variance columns by dividing by `1.0`, and provides `fit`, `transform`, `fit_transform`, and `inverse_transform`.
- `prepare_htru2_splits(...)` — returns `(raw_split, scaled_split, scaler)`.

### `src/metrics.py`
- Pure-NumPy binary metrics with positive class `1` (Real Pulsar): `confusion_matrix_counts`, `confusion_matrix_array` (`[[TN, FP], [FN, TP]]`), `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `macro_f1_score`, `evaluate_predictions`, and `format_metrics_report`.
- All divisions safely return `0.0` when the denominator is zero.

### `src/knn.py` — `KNNClassifier`
- Supports `distance="euclidean"` (L2 via expanded squared-norm identity clamped at `0.0`) and `distance="manhattan"` (L1 with sub-chunking targeting `<= 64 MB` temporary difference buffer).
- Processes queries in configurable batches (`batch_size=250` by default) to bound peak memory.
- **Deterministic tie-breaking:**
  1. Equal-distance ties during neighbor selection are resolved by smaller training index (via `lexsort` and stable `mergesort` fallback when ties cross the *K*-th boundary).
  2. Vote ties among the *K* nearest neighbors are resolved by predicting the label of the single closest neighbor belonging to the tied classes.
- Exposes `fit`, `kneighbors`, `predict`, and `predict_positive_vote_fraction`.

### `src/linear_classifier.py` — `LinearClassifier`
Single-unit linear model (`z = X @ w + b`, `a = f(z)`) trained with full-batch gradient updates from deterministic zero initialization, with logit magnitude clipping (`clip_z=500.0`) for numerical stability.

| Activation | Group | Target Encoding | Loss Objective | Default Threshold |
| :--- | :--- | :---: | :--- | :---: |
| `step` | Primary | `{0, 1}` | 0-1 error rate (batch-averaged Perceptron rule) | `0.5` |
| `sigmoid` | Primary | `{0, 1}` | Binary Cross-Entropy | `0.5` |
| `tanh` | Primary | `{-1, +1}` | Mean Squared Error | `0.0` |
| `softsign` | Bonus | `{-1, +1}` | Mean Squared Error | `0.0` |
| `relu` | Bonus | `{0, 1}` | Mean Squared Error (subgradient `1` at `z=0`) | `0.5` |
| `leaky_relu` | Bonus | `{0, 1}` | Mean Squared Error (`leaky_alpha=0.01`) | `0.5` |
| `gelu` | Bonus | `{0, 1}` | Mean Squared Error (tanh approximation) | `0.5` |
| `softmax` | Bonus | one-hot `{0, 1}` | Categorical Cross-Entropy (2 logit outputs) | `0.5` |

Exposes `fit` (tracks per-epoch `train_loss` and optional `val_loss` in `history_`), `predict_raw`, `predict_scores`, and `predict(X, threshold=...)`.

---

## Setup & Usage

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run unit tests

```bash
pytest
```

The suite in `tests/test_models.py` runs **21 test cases** covering Euclidean/Manhattan math, deterministic KNN tie-breaking, batch-size invariance, scaler leakage prevention, zero-std handling, stratified split determinism, metric edge cases, loss monotonicity, extreme-input stability, custom thresholds, and linear separability across all 8 activations.

### 3. Run the full experiment pipeline

```bash
python experiments/run_experiments.py
```

This script:
1. Loads `data/HTRU_2.csv` and performs the stratified 70/15/15 split with train-only Z-score scaling.
2. Evaluates the dummy always-0 baseline on validation.
3. Runs the KNN scaling ablation (unscaled vs. scaled, `K=5`, Euclidean & Manhattan).
4. Tunes KNN across 2 distance metrics × 7 `K` values (`1, 3, 5, 7, 11, 15, 21`).
5. Tunes `LinearClassifier` across all 8 activations × 3 learning rates (`0.001, 0.01, 0.1`) × 3 epoch counts (`50, 100, 200`).
6. Sweeps Sigmoid decision thresholds from `0.20` to `0.80` (step `0.05`) on validation.
7. Locks the validation winners and evaluates them **once** on the held-out test set.
8. Saves test-set error analysis (5 confident FP + 5 confident FN examples per model), CSVs, figures, `run_metadata.json`, and `models/htru2_models.npz`.

### 4. Classify a candidate via CLI (`predict.py`)

```bash
# Random row from data/HTRU_2.csv using the validation winner (KNN)
python predict.py --random

# Reproducible random row using a specific saved model (best | knn | linear | sigmoid)
python predict.py --random --seed 42 --model sigmoid
python predict.py --random --model linear

# Custom 8 raw (unscaled) feature values
python predict.py --features 140.56 55.68 -0.23 -0.70 3.20 19.11 7.98 74.24
```

Optional flags: `--bundle <path>` (default `models/htru2_models.npz`) and `--data <path>` (default `data/HTRU_2.csv`). The CLI prints the model used, raw input features, predicted class, confidence score (neighbor vote fraction for KNN or activation output for linear models), and actual label comparison when `--random` is passed.

### 5. Launch the interactive Streamlit UI (`app.py`)

```bash
streamlit run app.py
```

The UI reuses `load_bundle` and `predict_single` from `predict.py` and provides quick-fill buttons (**Random Row**, **Random Noise (0)**, **Random Pulsar (1)**), a model selector (`best`, `knn`, `linear`, `sigmoid`), 8 raw feature inputs, the predicted label and model description, and actual-label verification when the inputs still match a loaded CSV row.

---

## Experiment Results

### Scaling Ablation (Validation Set, `KNN K=5`)

| Distance | Preprocessing | Accuracy | Precision | Recall | F1 (pos) | Macro F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Euclidean | Unscaled | 0.9706 | 0.8995 | 0.7642 | 0.8264 | 0.9052 |
| Euclidean | Train-only Z-score | 0.9780 | 0.9349 | 0.8171 | **0.8720** (+0.0456) | 0.9300 |
| Manhattan | Unscaled | 0.9728 | 0.9179 | 0.7724 | 0.8389 | 0.9120 |
| Manhattan | Train-only Z-score | 0.9788 | 0.9355 | 0.8252 | **0.8769** (+0.0380) | 0.9326 |

Train-only Z-score standardization improves pulsar recall by roughly **+5.3 percentage points** for both metrics and lifts F1 by **+0.0456** (Euclidean) and **+0.0380** (Manhattan).

![Scaling Ablation](experiments/results/scaling_ablation.png)

### Validation Tuning Summary

- **KNN winner:** `distance="manhattan", K=5` — Validation F1 **0.8769** (runner-up: Manhattan `K=7` at 0.8745; best Euclidean: `K=5` at 0.8720).
- **Best configuration per linear activation (validation set):**

| Activation | Group | Best `(lr, epochs)` | Threshold | Precision | Recall | F1 (pos) | Macro F1 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `step` | Primary | `(0.001*, 50)` | 0.50 | 0.9095 | 0.8171 | **0.8608** | 0.9238 |
| `softsign` | Bonus | `(0.01, 100)` | 0.00 | 0.9463 | 0.7886 | 0.8603 | 0.9238 |
| `tanh` | Primary | `(0.01, 50)` | 0.00 | 0.9333 | 0.7967 | 0.8596 | 0.9233 |
| `softmax` | Bonus | `(0.01, 200)` | 0.50 | 0.9045 | 0.8089 | 0.8541 | 0.9201 |
| `sigmoid` | Primary | `(0.1, 50)` | 0.50 | 0.9202 | 0.7967 | 0.8540 | 0.9202 |
| `relu` | Bonus | `(0.1, 200)` | 0.50 | 0.9676 | 0.7276 | 0.8306 | 0.9079 |
| `leaky_relu` | Bonus | `(0.1, 200)` | 0.50 | 0.9676 | 0.7276 | 0.8306 | 0.9079 |
| `gelu` | Bonus | `(0.1, 200)` | 0.50 | 0.9770 | 0.6911 | 0.8095 | 0.8967 |

*\*Because `step` starts from zero weights and `step(z) = 1 if z >= 0 else 0` is scale-invariant for positive learning rates, `lr=0.001`, `0.01`, and `0.1` produce identical validation metrics.*

- **Sigmoid threshold sweep (`0.20`–`0.80` on validation):** Maximum F1 (**0.8540**) occurred at the default threshold **`0.50`**, so `0.50` was locked. Lowering to `0.20` raises recall to `0.9553` at the cost of precision (`0.2381`); raising to `0.80` reaches `0.9925` precision with `0.5366` recall.

![KNN Validation Curve](experiments/results/knn_validation_curve.png)

### Final Held-Out Test Set Results (2,685 Samples)

| Model | Accuracy | Precision | Recall | F1 (pos) | Macro F1 | TP / FP / FN / TN | Inference Time |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Dummy (always 0) | 0.9084 | 0.0000 | 0.0000 | 0.0000 | 0.4760 | 0 / 0 / 246 / 2,439 | 0.004 ms |
| **KNN (`K=5`, Manhattan)** | **0.9814** | **0.9414** | **0.8496** | **0.8932** | **0.9415** | 209 / 13 / 37 / 2,426 | 934.4 ms |
| Linear (`step`, `thr=0.50`) | 0.9750 | 0.8809 | 0.8415 | 0.8607 | 0.9235 | 207 / 28 / 39 / 2,411 | 0.015 ms |
| Sigmoid (`thr=0.50`) | 0.9769 | 0.8966 | 0.8455 | 0.8703 | 0.9288 | 208 / 24 / 38 / 2,415 | 0.033 ms |

- **Best accuracy & F1:** **KNN (`K=5`, Manhattan)** wins on both validation F1 (`0.8769`) and held-out test F1 (**`0.8932`**), cutting false positives nearly in half compared with Sigmoid (`13` vs. `24`) and beating `step` (`28`).
- **Best inference speed:** Linear models are **~28,000×** (Sigmoid) to **~62,000×** (Step) faster at inference on the 2,685 test samples (`0.015–0.033 ms` vs. `934.4 ms`), while achieving competitive test F1 (`0.8607–0.8703`).
- **Saved bundle:** `models/htru2_models.npz` (751 KB) stores `best_model_name="knn"`, the train-only `StandardScaler`, the locked KNN model, the locked `step` linear model, and the locked `sigmoid` model.

![Final Test Confusion Matrices](experiments/results/final_test_confusion_matrices.png)

![Runtime and Metrics Comparison](experiments/results/runtime_and_metrics_comparison.png)

### Saved Experiment Artifacts (`experiments/results/`)

- **Tables (CSV):** `dataset_summary.csv`, `feature_stats.csv`, `scaling_ablation.csv`, `knn_validation_grid.csv`, `linear_validation_grid.csv`, `linear_bonus_activations.csv`, `sigmoid_threshold_sweep.csv`, `final_test_results.csv`, `error_analysis_knn.csv`, `error_analysis_linear.csv` (uses `step` since its val F1 beat tuned Sigmoid), `feature_class_means_and_weights.csv`
- **Figures (PNG):** `eda_imbalance_and_scales.png`, `scaling_ablation.png`, `knn_validation_curve.png`, `linear_loss_curves.png`, `sigmoid_threshold_sweep.png`, `final_test_confusion_matrices.png`, `runtime_and_metrics_comparison.png`, `error_analysis_scatter.png`
- **Metadata:** `run_metadata.json`

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
