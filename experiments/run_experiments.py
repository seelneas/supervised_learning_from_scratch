"""Reproducible end-to-end experiments for HTRU2 Pulsar Detection (from scratch).

Usage:
    python experiments/run_experiments.py

Strictly enforces validation discipline:
- All hyperparameter tuning, scaling ablations, and threshold selection use the
  VALIDATION split only.
- The held-out TEST split is untouched until final configurations are locked.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knn import KNNClassifier
from src.linear_classifier import LinearClassifier
from src.metrics import (
    confusion_matrix_array,
    evaluate_predictions,
    format_metrics_report,
)
from src.preprocessing import FEATURE_NAMES, prepare_htru2_splits

SEED = 42
DATA_PATH = PROJECT_ROOT / "data" / "HTRU_2.csv"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "results"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_BUNDLE_PATH = MODELS_DIR / "htru2_models.npz"

# Global matplotlib styling for clean, publication-ready figures.
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 180,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

NAVY = "#1B2A4A"
TEAL = "#0E7C7B"
AMBER = "#D97706"
CORAL = "#C84B31"
SLATE = "#64748B"


def save_feature_and_split_summaries(raw_split, scaler) -> Dict[str, dict]:
    """Save dataset summary, split stats, and train-only scaler stats as CSVs."""
    # Feature stats across the full dataset (descriptive EDA only — NOT used in scaling).
    X_all = np.vstack([raw_split.X_train, raw_split.X_val, raw_split.X_test])
    feat_rows = []
    for j, name in enumerate(FEATURE_NAMES):
        col = X_all[:, j]
        feat_rows.append(
            {
                "feature": name,
                "min": float(np.min(col)),
                "max": float(np.max(col)),
                "mean_full": float(np.mean(col)),
                "std_full": float(np.std(col)),
                "mean_train": float(scaler.mean_[j]),
                "std_train": float(scaler.std_[j]),
            }
        )
    pd.DataFrame(feat_rows).to_csv(RESULTS_DIR / "feature_stats.csv", index=False)

    split_info: Dict[str, dict] = {}
    rows = []
    for split_name, y_sub in [
        ("train", raw_split.y_train),
        ("validation", raw_split.y_val),
        ("test", raw_split.y_test),
    ]:
        n_total = int(len(y_sub))
        n_pos = int(np.sum(y_sub == 1))
        n_neg = int(np.sum(y_sub == 0))
        info = {
            "split": split_name,
            "n_samples": n_total,
            "n_neg": n_neg,
            "n_pos": n_pos,
            "pos_rate_pct": round(100.0 * n_pos / n_total, 2),
        }
        split_info[split_name] = info
        rows.append(info)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "dataset_summary.csv", index=False)
    return split_info


def plot_class_and_scale_overview(raw_split) -> None:
    """Create a 2-panel EDA plot showing class imbalance and feature scale disparity."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

    y_all = np.concatenate([raw_split.y_train, raw_split.y_val, raw_split.y_test])
    counts = [int(np.sum(y_all == 0)), int(np.sum(y_all == 1))]
    bars = ax1.bar(["RFI / Noise (0)", "Real Pulsar (1)"], counts, color=[SLATE, CORAL], width=0.55)
    for bar, c in zip(bars, counts):
        pct = 100.0 * c / len(y_all)
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            c + 350,
            f"{c:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax1.set_ylim(0, max(counts) * 1.18)
    ax1.set_ylabel("Number of Candidates")
    ax1.set_title("HTRU2 Class Imbalance (n = 17,898)")
    ax1.grid(axis="x", visible=False)

    X_all = np.vstack([raw_split.X_train, raw_split.X_val, raw_split.X_test])
    stds = [float(np.std(X_all[:, j])) for j in range(X_all.shape[1])]
    y_pos = np.arange(len(FEATURE_NAMES))
    ax2.barh(y_pos, stds, color=TEAL)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(FEATURE_NAMES, fontsize=9)
    ax2.set_xscale("log")
    ax2.set_xlabel("Standard Deviation (log scale)")
    ax2.set_title("Feature Scale Disparity (~100x Range)")
    for i, s in enumerate(stds):
        ax2.text(s * 1.12, i, f"{s:.2f}", va="center", fontsize=8)
    ax2.set_xlim(0.5, max(stds) * 3.0)
    ax2.grid(axis="y", visible=False)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "eda_imbalance_and_scales.png")
    plt.close(fig)


def run_scaling_ablation(raw_split, scaled_split) -> pd.DataFrame:
    """Compare unscaled vs. train-only Z-score scaled KNN on the validation set."""
    rows = []
    for distance in ("euclidean", "manhattan"):
        for k in (5,):
            for mode, split in [("unscaled", raw_split), ("scaled", scaled_split)]:
                knn = KNNClassifier(k=k, distance=distance, batch_size=250).fit(
                    split.X_train, split.y_train
                )
                t0 = time.perf_counter()
                preds = knn.predict(split.X_val)
                elapsed = time.perf_counter() - t0
                m = evaluate_predictions(split.y_val, preds)
                rows.append(
                    {
                        "distance": distance,
                        "k": k,
                        "preprocessing": mode,
                        "accuracy": m["accuracy"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                        "f1": m["f1"],
                        "macro_f1": m["macro_f1"],
                        "tp": m["tp"],
                        "fp": m["fp"],
                        "fn": m["fn"],
                        "tn": m["tn"],
                        "val_time_s": elapsed,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "scaling_ablation.csv", index=False)

    # Plot before/after scaling comparison.
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    metrics_to_plot = ["precision", "recall", "f1", "accuracy"]
    labels = ["Precision", "Recall", "F1 (pos)", "Accuracy"]
    x = np.arange(len(metrics_to_plot))
    width = 0.36

    for ax, dist in zip(axes, ("euclidean", "manhattan")):
        sub = df[df["distance"] == dist]
        unscaled_vals = [float(sub[sub["preprocessing"] == "unscaled"][c].iloc[0]) for c in metrics_to_plot]
        scaled_vals = [float(sub[sub["preprocessing"] == "scaled"][c].iloc[0]) for c in metrics_to_plot]

        b1 = ax.bar(x - width / 2, unscaled_vals, width, label="Unscaled", color=SLATE)
        b2 = ax.bar(x + width / 2, scaled_vals, width, label="Train-only Z-score", color=TEAL)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.55, 1.07)
        ax.set_title(f"KNN (K=5, {dist.title()}) — Scaling Impact")
        ax.set_ylabel("Validation Score" if dist == "euclidean" else "")
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", loc="lower right", fontsize=8.5)
        ax.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "scaling_ablation.png")
    plt.close(fig)
    return df


def run_knn_validation_grid(scaled_split) -> pd.DataFrame:
    """Tune KNN distance metric and K on the validation set only."""
    k_values = [1, 3, 5, 7, 11, 15, 21]
    max_k = max(k_values)
    rows = []

    for distance in ("euclidean", "manhattan"):
        # Compute sorted top-max_k neighbors once per metric for speed;
        # slicing [:k] matches KNNClassifier(k=k) exactly by design.
        knn_max = KNNClassifier(k=max_k, distance=distance, batch_size=250).fit(
            scaled_split.X_train, scaled_split.y_train
        )
        t0 = time.perf_counter()
        _, indices_max = knn_max.kneighbors(scaled_split.X_val)
        dist_time = time.perf_counter() - t0

        for k in k_values:
            nn_labels = scaled_split.y_train[indices_max[:, :k]]
            preds = KNNClassifier._majority_vote_with_tie_break(nn_labels)
            m = evaluate_predictions(scaled_split.y_val, preds)
            rows.append(
                {
                    "distance": distance,
                    "k": k,
                    "accuracy": m["accuracy"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "f1": m["f1"],
                    "macro_f1": m["macro_f1"],
                    "tp": m["tp"],
                    "fp": m["fp"],
                    "fn": m["fn"],
                    "tn": m["tn"],
                    "batch_search_time_s": dist_time,
                }
            )

    df = pd.DataFrame(rows).sort_values(["f1", "macro_f1"], ascending=False).reset_index(drop=True)
    df.to_csv(RESULTS_DIR / "knn_validation_grid.csv", index=False)

    # Plot F1, Precision, Recall vs K for both distance metrics.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, dist in zip(axes, ("euclidean", "manhattan")):
        sub = df[df["distance"] == dist].sort_values("k")
        ax.plot(sub["k"], sub["f1"], marker="o", linewidth=2.2, color=NAVY, label="F1 (pos)")
        ax.plot(sub["k"], sub["precision"], marker="s", linestyle="--", color=TEAL, label="Precision")
        ax.plot(sub["k"], sub["recall"], marker="^", linestyle=":", color=CORAL, label="Recall")

        best_row = sub.loc[sub["f1"].idxmax()]
        ax.scatter([best_row["k"]], [best_row["f1"]], s=130, facecolors="none", edgecolors=AMBER, linewidths=2.2, zorder=5)
        ax.annotate(
            f"Best K={int(best_row['k'])}\nF1={best_row['f1']:.4f}",
            xy=(best_row["k"], best_row["f1"]),
            xytext=(best_row["k"] + 1.0, best_row["f1"] - 0.035),
            fontsize=8.5,
            fontweight="bold",
            color=NAVY,
        )
        ax.set_xticks(k_values)
        ax.set_xlabel("Number of Neighbors (K)")
        ax.set_ylabel("Validation Score" if dist == "euclidean" else "")
        ax.set_title(f"KNN Validation Curve ({dist.title()})")
        ax.set_ylim(0.78, 0.96)
        ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "knn_validation_curve.png")
    plt.close(fig)
    return df


def run_linear_validation_grid(scaled_split):
    """Tune LinearClassifier across activations, learning rates, and epochs (val only)."""
    primary_activations = ["step", "sigmoid", "tanh"]
    bonus_activations = ["softsign", "relu", "leaky_relu", "gelu", "softmax"]
    learning_rates = [0.001, 0.01, 0.1]
    epochs_list = [50, 100, 200]

    def sweep(activations: List[str]):
        rows = []
        best_models: Dict[str, tuple[dict, LinearClassifier]] = {}
        for act in activations:
            for lr in learning_rates:
                for ep in epochs_list:
                    clf = LinearClassifier(activation=act, learning_rate=lr, epochs=ep)
                    t0 = time.perf_counter()
                    clf.fit(
                        scaled_split.X_train,
                        scaled_split.y_train,
                        scaled_split.X_val,
                        scaled_split.y_val,
                    )
                    train_time = time.perf_counter() - t0
                    preds = clf.predict(scaled_split.X_val)
                    m = evaluate_predictions(scaled_split.y_val, preds)
                    row = {
                        "activation": act,
                        "learning_rate": lr,
                        "epochs": ep,
                        "threshold": clf.threshold,
                        "accuracy": m["accuracy"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                        "f1": m["f1"],
                        "macro_f1": m["macro_f1"],
                        "tp": m["tp"],
                        "fp": m["fp"],
                        "fn": m["fn"],
                        "tn": m["tn"],
                        "final_train_loss": clf.history_["train_loss"][-1],
                        "final_val_loss": clf.history_["val_loss"][-1],
                        "train_time_s": train_time,
                    }
                    rows.append(row)
                    if act not in best_models or row["f1"] > best_models[act][0]["f1"]:
                        best_models[act] = (row, clf)
        df = pd.DataFrame(rows).sort_values(["f1", "macro_f1"], ascending=False).reset_index(drop=True)
        return df, best_models

    primary_df, primary_best_models = sweep(primary_activations)
    primary_df.to_csv(RESULTS_DIR / "linear_validation_grid.csv", index=False)

    bonus_df, _ = sweep(bonus_activations)
    bonus_df.to_csv(RESULTS_DIR / "linear_bonus_activations.csv", index=False)

    all_linear_df = (
        pd.concat([primary_df, bonus_df], ignore_index=True)
        .sort_values(["f1", "macro_f1"], ascending=False)
        .reset_index(drop=True)
    )

    # Plot training & validation loss curves for the best config of each primary activation.
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    loss_labels = {
        "step": "0-1 Error Rate",
        "sigmoid": "Binary Cross-Entropy Loss",
        "tanh": "Mean Squared Error (y in {-1, +1})",
    }
    for ax, act in zip(axes, primary_activations):
        row, clf = primary_best_models[act]
        ep_axis = np.arange(1, len(clf.history_["train_loss"]) + 1)
        ax.plot(ep_axis, clf.history_["train_loss"], label="Train Loss", color=NAVY, linewidth=2.0)
        ax.plot(ep_axis, clf.history_["val_loss"], label="Validation Loss", color=CORAL, linestyle="--", linewidth=1.8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(loss_labels[act])
        ax.set_title(
            f"{act.title()} (lr={row['learning_rate']}, ep={int(row['epochs'])})\n"
            f"Val F1 = {row['f1']:.4f}"
        )
        ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "linear_loss_curves.png")
    plt.close(fig)

    return primary_df, bonus_df, all_linear_df, primary_best_models


def run_sigmoid_threshold_sweep(scaled_split, best_sigmoid_clf: LinearClassifier):
    """Sweep decision thresholds 0.20..0.80 on validation set only for best Sigmoid model."""
    val_probs = best_sigmoid_clf.predict_scores(scaled_split.X_val)
    thresholds = np.round(np.arange(0.20, 0.801, 0.05), 2)
    rows = []
    for thr in thresholds:
        preds = (val_probs >= thr).astype(np.int64)
        m = evaluate_predictions(scaled_split.y_val, preds)
        rows.append(
            {
                "threshold": float(thr),
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "macro_f1": m["macro_f1"],
                "tp": m["tp"],
                "fp": m["fp"],
                "fn": m["fn"],
                "tn": m["tn"],
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "sigmoid_threshold_sweep.csv", index=False)

    # Pick threshold with highest validation F1; tie-break closest to 0.50.
    max_f1 = df["f1"].max()
    candidates = df[np.isclose(df["f1"], max_f1)].copy()
    candidates["dist_05"] = np.abs(candidates["threshold"] - 0.50)
    best_row = candidates.sort_values("dist_05").iloc[0]

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.plot(df["threshold"], df["precision"], marker="s", color=TEAL, linewidth=2.0, label="Precision")
    ax.plot(df["threshold"], df["recall"], marker="^", color=CORAL, linewidth=2.0, label="Recall")
    ax.plot(df["threshold"], df["f1"], marker="o", color=NAVY, linewidth=2.4, label="F1 (pos)")
    ax.axvline(0.50, color=SLATE, linestyle=":", linewidth=1.3, label="Default (0.50)")
    ax.axvline(best_row["threshold"], color=AMBER, linestyle="--", linewidth=1.8, label=f"Best Val F1 ({best_row['threshold']:.2f})")
    ax.scatter([best_row["threshold"]], [best_row["f1"]], color=AMBER, s=90, zorder=5)
    ax.set_xlabel("Decision Threshold on Sigmoid Probability")
    ax.set_ylabel("Validation Score")
    ax.set_title("Sigmoid Threshold Sweep (Validation Set Only)")
    ax.set_xticks(thresholds)
    ax.set_ylim(0.50, 1.02)
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CBD5E1", ncol=3, loc="lower center", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sigmoid_threshold_sweep.png")
    plt.close(fig)
    return df, best_row


def plot_final_confusion_matrices(final_cms: List[tuple[str, np.ndarray]]) -> None:
    """Plot side-by-side confusion matrices for the final locked test-set models."""
    n = len(final_cms)
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 3.8))
    if n == 1:
        axes = [axes]

    for ax, (title, cm) in zip(axes, final_cms):
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=np.max(cm))
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0\n(Noise)", "Pred 1\n(Pulsar)"])
        ax.set_yticklabels(["Actual 0\n(Noise)", "Actual 1\n(Pulsar)"])
        ax.set_title(title, fontsize=10.5, pad=10)
        ax.grid(False)

        labels = [["TN", "FP"], ["FN", "TP"]]
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                color = "white" if val > thresh else NAVY
                ax.text(
                    j,
                    i,
                    f"{val:,}\n({labels[i][j]})",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=11,
                    fontweight="bold",
                )

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(RESULTS_DIR / "final_test_confusion_matrices.png")
    plt.close(fig)


def plot_runtime_and_metrics(final_df: pd.DataFrame) -> None:
    """Plot grouped test metrics and log-scale prediction runtime comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), gridspec_kw={"width_ratios": [1.55, 1.0]})

    models = final_df["model"].tolist()
    short_names = []
    for m in models:
        if m.startswith("Dummy"):
            short_names.append("Dummy\n(always 0)")
        elif m.startswith("KNN"):
            short_names.append(m.replace("KNN ", "KNN\n"))
        elif m.startswith("Linear"):
            short_names.append("Linear (step)\nthr=0.50")
        elif m.startswith("Sigmoid"):
            short_names.append(m.replace("Sigmoid (tuned ", "Sigmoid\n("))
        else:
            short_names.append(m)
    metric_cols = ["precision", "recall", "f1", "accuracy"]
    metric_labels = ["Precision", "Recall", "F1 (pos)", "Accuracy"]
    colors = [TEAL, CORAL, NAVY, SLATE]

    x = np.arange(len(models))
    width = 0.19
    for idx, (col, lbl, clr) in enumerate(zip(metric_cols, metric_labels, colors)):
        vals = final_df[col].to_numpy()
        bars = ax1.bar(x + (idx - 1.5) * width, vals, width, label=lbl, color=clr)
        for bar, v in zip(bars, vals):
            if v > 0.05:
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.8, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, fontsize=8.5)
    ax1.set_ylim(0, 1.22)
    ax1.set_ylabel("Held-Out Test Score")
    ax1.set_title("Final Test-Set Metrics Comparison")
    ax1.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.00), fontsize=8.5)
    ax1.grid(axis="x", visible=False)

    # Prediction runtime (ms) on log scale for all models (including fast linear & dummy).
    rt_df = final_df[final_df["pred_time_ms"] > 0].copy()
    rt_labels = [
        short_names[i] for i, val in enumerate(final_df["pred_time_ms"]) if val > 0
    ]
    rt_colors = [
        SLATE if m.startswith("Dummy") else (TEAL if "KNN" in m else AMBER)
        for m in rt_df["model"]
    ]
    bars_rt = ax2.bar(np.arange(len(rt_df)), rt_df["pred_time_ms"], color=rt_colors, width=0.52)
    for bar, ms in zip(bars_rt, rt_df["pred_time_ms"]):
        label_txt = f"{ms:.3f} ms" if ms < 1.0 else f"{ms:.1f} ms"
        ax2.text(bar.get_x() + bar.get_width() / 2, ms * 1.45, label_txt, ha="center", fontsize=8.0, fontweight="bold")
    ax2.set_yscale("log")
    ax2.set_xticks(np.arange(len(rt_df)))
    ax2.set_xticklabels(rt_labels, fontsize=8.2)
    ax2.set_ylabel("Test Prediction Runtime (ms, log scale)")
    ax2.set_title("Inference Cost (2,685 Test Samples)")
    ax2.set_ylim(0.001, max(rt_df["pred_time_ms"]) * 7.0)
    ax2.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "runtime_and_metrics_comparison.png")
    plt.close(fig)


def perform_error_analysis(
    raw_split,
    scaled_split,
    best_knn: KNNClassifier,
    knn_test_preds: np.ndarray,
    best_linear: LinearClassifier,
    linear_test_preds: np.ndarray,
    linear_thr: float,
) -> Dict[str, list]:
    """Extract 5 specific FP and 5 specific FN examples from the test set per model."""
    y_test = raw_split.y_test
    X_test_raw = raw_split.X_test
    X_test_scaled = scaled_split.X_test
    orig_indices = raw_split.test_idx

    # Class means on training set (raw units) for domain comparison.
    train_pos_mean = np.mean(raw_split.X_train[raw_split.y_train == 1], axis=0)
    train_neg_mean = np.mean(raw_split.X_train[raw_split.y_train == 0], axis=0)

    # KNN error details.
    nn_dists, nn_idx = best_knn.kneighbors(X_test_scaled)
    nn_labels = scaled_split.y_train[nn_idx]
    knn_pos_votes = np.sum(nn_labels == 1, axis=1)

    knn_fp_pos = np.flatnonzero((y_test == 0) & (knn_test_preds == 1))
    knn_fn_pos = np.flatnonzero((y_test == 1) & (knn_test_preds == 0))
    # Sort to highlight representative / confident mistakes first (highest vote frac for FP, lowest for FN).
    knn_fp_sel = knn_fp_pos[np.argsort(-knn_pos_votes[knn_fp_pos])][:5]
    knn_fn_sel = knn_fn_pos[np.argsort(knn_pos_votes[knn_fn_pos])][:5]

    knn_rows = []
    for err_type, sel in [("FP", knn_fp_sel), ("FN", knn_fn_sel)]:
        for pos in sel:
            row = {
                "error_type": err_type,
                "original_csv_row": int(orig_indices[pos]),
                "actual": int(y_test[pos]),
                "predicted": int(knn_test_preds[pos]),
                "pos_neighbor_votes": f"{int(knn_pos_votes[pos])}/{best_knn.k}",
                "nearest_neighbor_dist": float(nn_dists[pos, 0]),
                "nearest_neighbor_label": int(nn_labels[pos, 0]),
            }
            for j, fname in enumerate(FEATURE_NAMES):
                row[fname] = float(X_test_raw[pos, j])
            knn_rows.append(row)
    pd.DataFrame(knn_rows).to_csv(RESULTS_DIR / "error_analysis_knn.csv", index=False)

    # Linear error details.
    lin_z = best_linear.predict_raw(X_test_scaled)
    if lin_z.ndim == 2:
        # For 2-class softmax, use the class-1 vs class-0 logit margin.
        lin_z = lin_z[:, 1] - lin_z[:, 0]
    lin_scores = best_linear.predict_scores(X_test_scaled)
    lin_fp_pos = np.flatnonzero((y_test == 0) & (linear_test_preds == 1))
    lin_fn_pos = np.flatnonzero((y_test == 1) & (linear_test_preds == 0))
    # Select confident mistakes (highest score for FP, lowest score for FN).
    lin_fp_sel = lin_fp_pos[np.argsort(-lin_scores[lin_fp_pos])][:5]
    lin_fn_sel = lin_fn_pos[np.argsort(lin_scores[lin_fn_pos])][:5]

    lin_rows = []
    for err_type, sel in [("FP", lin_fp_sel), ("FN", lin_fn_sel)]:
        for pos in sel:
            row = {
                "error_type": err_type,
                "original_csv_row": int(orig_indices[pos]),
                "actual": int(y_test[pos]),
                "predicted": int(linear_test_preds[pos]),
                "linear_logit_z": float(lin_z[pos]),
                "activation_score": float(lin_scores[pos]),
                "decision_threshold": float(linear_thr),
            }
            for j, fname in enumerate(FEATURE_NAMES):
                row[fname] = float(X_test_raw[pos, j])
            lin_rows.append(row)
    pd.DataFrame(lin_rows).to_csv(RESULTS_DIR / "error_analysis_linear.csv", index=False)

    # Save training class means for reference.
    lin_w = (
        best_linear.w_[:, 1] - best_linear.w_[:, 0]
        if best_linear.w_ is not None and best_linear.w_.ndim == 2
        else best_linear.w_
    )
    mean_df = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "train_noise_mean": train_neg_mean,
            "train_pulsar_mean": train_pos_mean,
            "linear_weight_w": lin_w,
        }
    )
    mean_df.to_csv(RESULTS_DIR / "feature_class_means_and_weights.csv", index=False)

    # 2D scatter error visualization in two key features (indices 0 and 2).
    feat_x_name = FEATURE_NAMES[0]
    feat_y_name = FEATURE_NAMES[2]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharex=True, sharey=True)
    for ax, title, preds in [
        (axes[0], f"Best KNN Errors (K={best_knn.k}, {best_knn.distance})", knn_test_preds),
        (axes[1], f"Best Linear Errors ({best_linear.activation}, thr={linear_thr:.2f})", linear_test_preds),
    ]:
        tn = (y_test == 0) & (preds == 0)
        tp = (y_test == 1) & (preds == 1)
        fp = (y_test == 0) & (preds == 1)
        fn = (y_test == 1) & (preds == 0)

        ax.scatter(X_test_raw[tn, 0], X_test_raw[tn, 2], s=8, alpha=0.22, color="#94A3B8", label=f"TN ({int(tn.sum())})")
        ax.scatter(X_test_raw[tp, 0], X_test_raw[tp, 2], s=14, alpha=0.55, color=TEAL, label=f"TP ({int(tp.sum())})")
        ax.scatter(X_test_raw[fp, 0], X_test_raw[fp, 2], s=42, marker="X", color=AMBER, edgecolor="black", linewidth=0.4, label=f"FP ({int(fp.sum())})")
        ax.scatter(X_test_raw[fn, 0], X_test_raw[fn, 2], s=42, marker="^", color=CORAL, edgecolor="black", linewidth=0.4, label=f"FN ({int(fn.sum())})")
        ax.set_xlabel(f"{feat_x_name} (Mean of Integrated Profile)")
        ax.set_ylabel(feat_y_name if title.startswith("Best KNN") else "")
        ax.set_title(title)
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "error_analysis_scatter.png")
    plt.close(fig)

    return {"knn_errors": knn_rows, "linear_errors": lin_rows}


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Loading HTRU2 from {DATA_PATH} (seed={SEED})...")
    raw_split, scaled_split, scaler = prepare_htru2_splits(
        DATA_PATH, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=SEED
    )

    split_info = save_feature_and_split_summaries(raw_split, scaler)
    plot_class_and_scale_overview(raw_split)

    print("\n--- Stratified Split Summary ---")
    for name in ("train", "validation", "test"):
        info = split_info[name]
        print(
            f"  {name:10s}: {info['n_samples']:5d} rows | "
            f"0 (Noise): {info['n_neg']:5d} | 1 (Pulsar): {info['n_pos']:4d} "
            f"({info['pos_rate_pct']:.2f}%)"
        )

    # 1. Dummy baseline on validation set.
    dummy_val_preds = np.zeros_like(scaled_split.y_val)
    dummy_val_m = evaluate_predictions(scaled_split.y_val, dummy_val_preds)
    print("\n" + format_metrics_report(dummy_val_m, "Dummy Baseline (always 0) — VALIDATION"))

    # 2. Scaling ablation on validation set.
    print("\nRunning scaling ablation (unscaled vs. train-only Z-score) on validation...")
    scaling_df = run_scaling_ablation(raw_split, scaled_split)
    print(scaling_df[["distance", "k", "preprocessing", "accuracy", "precision", "recall", "f1"]].to_string(index=False))

    # 3. KNN validation grid.
    print("\nRunning KNN validation grid (2 metrics x 7 K values)...")
    knn_grid_df = run_knn_validation_grid(scaled_split)
    print(knn_grid_df[["distance", "k", "accuracy", "precision", "recall", "f1", "macro_f1"]].head(10).to_string(index=False))

    best_knn_cfg = knn_grid_df.iloc[0]
    best_knn_dist = str(best_knn_cfg["distance"])
    best_knn_k = int(best_knn_cfg["k"])

    # 4. Linear Classifier validation grid (all 8 activations eligible for selection).
    print("\nRunning Linear Classifier validation grid (8 activations x 3 lrs x 3 epochs)...")
    linear_grid_df, bonus_df, all_linear_df, primary_best_models = run_linear_validation_grid(scaled_split)
    print("Primary activations top 10 (validation):")
    print(linear_grid_df[["activation", "learning_rate", "epochs", "accuracy", "precision", "recall", "f1", "macro_f1"]].head(10).to_string(index=False))
    print("\nBonus activations top 10 (validation):")
    print(bonus_df[["activation", "learning_rate", "epochs", "precision", "recall", "f1", "macro_f1"]].head(10).to_string(index=False))
    print("\nOverall linear ranking across ALL 8 activations (top 10, validation):")
    print(all_linear_df[["activation", "learning_rate", "epochs", "precision", "recall", "f1", "macro_f1"]].head(10).to_string(index=False))

    best_lin_cfg = all_linear_df.iloc[0]
    best_lin_act = str(best_lin_cfg["activation"])
    best_lin_lr = float(best_lin_cfg["learning_rate"])
    best_lin_ep = int(best_lin_cfg["epochs"])

    # 5. Bonus Sigmoid threshold sweep (validation set only).
    best_sig_row, best_sig_clf = primary_best_models["sigmoid"]
    print("\nRunning Sigmoid validation threshold sweep (0.20..0.80)...")
    thr_df, best_thr_row = run_sigmoid_threshold_sweep(scaled_split, best_sig_clf)
    best_sig_thr = float(best_thr_row["threshold"])
    print(thr_df[["threshold", "precision", "recall", "f1", "accuracy"]].to_string(index=False))
    print(
        f"Locked Sigmoid threshold: {best_sig_thr:.2f} "
        f"(val F1={best_thr_row['f1']:.4f} vs default 0.50 val F1={float(thr_df.loc[np.isclose(thr_df['threshold'], 0.50), 'f1'].iloc[0]):.4f})"
    )

    # =========================================================================
    # LOCK FINAL CONFIGURATIONS — EVALUATE HELD-OUT TEST SET EXACTLY ONCE
    # =========================================================================
    print("\n" + "=" * 72)
    print("LOCKED CONFIGURATIONS (SELECTED STRICTLY ON VALIDATION SET):")
    print(f"  1. Best KNN              : distance='{best_knn_dist}', K={best_knn_k}")
    print(f"  2. Best Linear (default) : activation='{best_lin_act}', lr={best_lin_lr}, epochs={best_lin_ep}, thr={best_lin_cfg['threshold']:.2f}")
    print(f"  3. Best Sigmoid (tuned)  : activation='sigmoid', lr={best_sig_row['learning_rate']}, epochs={int(best_sig_row['epochs'])}, thr={best_sig_thr:.2f}")
    print("=" * 72)

    final_rows = []
    final_cms: List[tuple[str, np.ndarray]] = []

    # Model 0: Dummy Baseline (always 0).
    t0 = time.perf_counter()
    dummy_test_preds = np.zeros_like(scaled_split.y_test)
    dummy_ms = (time.perf_counter() - t0) * 1000.0
    m_dummy = evaluate_predictions(scaled_split.y_test, dummy_test_preds)
    final_rows.append(
        {"model": "Dummy (always 0)", "config": "predict 0", "pred_time_ms": dummy_ms, **m_dummy}
    )
    final_cms.append(("Dummy (always 0)", confusion_matrix_array(scaled_split.y_test, dummy_test_preds)))
    print("\n" + format_metrics_report(m_dummy, "Dummy Baseline (always 0) — TEST"))

    # Model 1: Best KNN.
    best_knn_model = KNNClassifier(k=best_knn_k, distance=best_knn_dist, batch_size=250).fit(
        scaled_split.X_train, scaled_split.y_train
    )
    t0 = time.perf_counter()
    knn_test_preds = best_knn_model.predict(scaled_split.X_test)
    knn_ms = (time.perf_counter() - t0) * 1000.0
    m_knn = evaluate_predictions(scaled_split.y_test, knn_test_preds)
    final_rows.append(
        {
            "model": f"KNN (K={best_knn_k}, {best_knn_dist})",
            "config": f"scaled, {best_knn_dist}, K={best_knn_k}",
            "pred_time_ms": knn_ms,
            **m_knn,
        }
    )
    final_cms.append((f"KNN\n(K={best_knn_k}, {best_knn_dist})", confusion_matrix_array(scaled_split.y_test, knn_test_preds)))
    print("\n" + format_metrics_report(m_knn, f"Best KNN (K={best_knn_k}, {best_knn_dist}) — TEST"))

    # Model 2: Best Linear Classifier (default threshold).
    best_lin_model = LinearClassifier(
        activation=best_lin_act, learning_rate=best_lin_lr, epochs=best_lin_ep
    ).fit(scaled_split.X_train, scaled_split.y_train)
    t0 = time.perf_counter()
    lin_test_preds = best_lin_model.predict(scaled_split.X_test)
    lin_ms = (time.perf_counter() - t0) * 1000.0
    m_lin = evaluate_predictions(scaled_split.y_test, lin_test_preds)
    final_rows.append(
        {
            "model": f"Linear ({best_lin_act}, default {best_lin_model.threshold:.2f})",
            "config": f"{best_lin_act}, lr={best_lin_lr}, ep={best_lin_ep}, thr={best_lin_model.threshold:.2f}",
            "pred_time_ms": lin_ms,
            **m_lin,
        }
    )
    final_cms.append(
        (
            f"Linear ({best_lin_act})\nthr={best_lin_model.threshold:.2f}",
            confusion_matrix_array(scaled_split.y_test, lin_test_preds),
        )
    )
    print("\n" + format_metrics_report(m_lin, f"Best Linear ({best_lin_act}, default thr) — TEST"))

    # Model 3: Best Sigmoid Linear Classifier with validation-tuned threshold.
    sig_locked = LinearClassifier(
        activation="sigmoid",
        learning_rate=float(best_sig_row["learning_rate"]),
        epochs=int(best_sig_row["epochs"]),
        threshold=best_sig_thr,
    ).fit(scaled_split.X_train, scaled_split.y_train)
    t0 = time.perf_counter()
    sig_test_preds = sig_locked.predict(scaled_split.X_test, threshold=best_sig_thr)
    sig_ms = (time.perf_counter() - t0) * 1000.0
    m_sig = evaluate_predictions(scaled_split.y_test, sig_test_preds)
    final_rows.append(
        {
            "model": f"Sigmoid (tuned thr={best_sig_thr:.2f})",
            "config": f"sigmoid, lr={best_sig_row['learning_rate']}, ep={int(best_sig_row['epochs'])}, thr={best_sig_thr:.2f}",
            "pred_time_ms": sig_ms,
            **m_sig,
        }
    )
    final_cms.append(
        (
            f"Sigmoid\n(tuned thr={best_sig_thr:.2f})",
            confusion_matrix_array(scaled_split.y_test, sig_test_preds),
        )
    )
    print("\n" + format_metrics_report(m_sig, f"Sigmoid (tuned thr={best_sig_thr:.2f}) — TEST"))

    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(RESULTS_DIR / "final_test_results.csv", index=False)
    plot_final_confusion_matrices(final_cms)
    plot_runtime_and_metrics(final_df)

    # 6. Error analysis on held-out test set.
    print("\nGenerating test-set error analysis (5 FP + 5 FN per model)...")
    # Use the best linear model for error analysis (sigmoid tuned if it achieved higher val F1).
    use_sig_tuned = float(best_thr_row["f1"]) >= float(best_lin_cfg["f1"])
    err_lin_model = sig_locked if use_sig_tuned else best_lin_model
    err_lin_preds = sig_test_preds if use_sig_tuned else lin_test_preds
    err_lin_thr = best_sig_thr if use_sig_tuned else best_lin_model.threshold

    error_payload = perform_error_analysis(
        raw_split,
        scaled_split,
        best_knn_model,
        knn_test_preds,
        err_lin_model,
        err_lin_preds,
        err_lin_thr,
    )

    # 7. Save trained models + train-only scaler for standalone inference (pure NumPy, no pickle).
    val_f1_candidates = {
        "knn": float(best_knn_cfg["f1"]),
        "linear": float(best_lin_cfg["f1"]),
        "sigmoid": float(best_thr_row["f1"]),
    }
    overall_best_model = max(val_f1_candidates, key=val_f1_candidates.get)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        MODEL_BUNDLE_PATH,
        # Metadata
        best_model_name=np.array(overall_best_model),
        feature_names=np.array(FEATURE_NAMES),
        # Train-only StandardScaler
        scaler_mean=scaler.mean_,
        scaler_std=scaler.std_,
        scaler_std_safe=scaler.std_safe_,
        # Best KNN model
        knn_X_train=best_knn_model.X_train_,
        knn_y_train=best_knn_model.y_train_,
        knn_k=np.array(best_knn_model.k, dtype=np.int64),
        knn_distance=np.array(best_knn_model.distance),
        # Best Linear model (selected across all 8 activations on validation)
        linear_activation=np.array(best_lin_model.activation),
        linear_threshold=np.array(best_lin_model.threshold, dtype=np.float64),
        linear_w=best_lin_model.w_,
        linear_b=np.asarray(best_lin_model.b_, dtype=np.float64),
        # Validation-tuned Sigmoid model
        sigmoid_threshold=np.array(best_sig_thr, dtype=np.float64),
        sigmoid_w=sig_locked.w_,
        sigmoid_b=np.asarray(sig_locked.b_, dtype=np.float64),
    )

    # Print final head-to-head comparison summary.
    print("\n" + "=" * 72)
    print("FINAL COMPARISON — KNN vs LINEAR CLASSIFIER (HELD-OUT TEST SET):")
    print(final_df[["model", "accuracy", "precision", "recall", "f1", "macro_f1", "pred_time_ms"]].to_string(index=False))
    print(f"\nOverall Winner (by validation F1): '{overall_best_model}' (val F1={val_f1_candidates[overall_best_model]:.4f})")
    print(f"Saved model bundle (no pickle): {MODEL_BUNDLE_PATH}")
    print("=" * 72)

    # Save metadata JSON for slide generation & auditability.
    metadata = {
        "seed": SEED,
        "best_model_name": overall_best_model,
        "model_bundle_path": str(MODEL_BUNDLE_PATH.relative_to(PROJECT_ROOT)),
        "split_info": split_info,
        "dummy_val_metrics": dummy_val_m,
        "locked_configs": {
            "knn": {"distance": best_knn_dist, "k": best_knn_k},
            "linear_default": {
                "activation": best_lin_act,
                "learning_rate": best_lin_lr,
                "epochs": best_lin_ep,
                "threshold": best_lin_model.threshold,
            },
            "sigmoid_tuned": {
                "activation": "sigmoid",
                "learning_rate": float(best_sig_row["learning_rate"]),
                "epochs": int(best_sig_row["epochs"]),
                "threshold": best_sig_thr,
                "val_f1_at_default_050": float(
                    thr_df.loc[np.isclose(thr_df["threshold"], 0.50), "f1"].iloc[0]
                ),
                "val_f1_at_tuned_thr": float(best_thr_row["f1"]),
            },
        },
        "error_analysis_linear_model": (
            f"sigmoid (tuned thr={best_sig_thr:.2f})"
            if use_sig_tuned
            else f"{best_lin_act} (default thr={best_lin_model.threshold:.2f})"
        ),
        "test_results": final_rows,
        "error_analysis_counts": {
            "knn_saved_rows": len(error_payload["knn_errors"]),
            "linear_saved_rows": len(error_payload["linear_errors"]),
        },
    }
    (RESULTS_DIR / "run_metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nAll CSVs, figures, and metadata saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
