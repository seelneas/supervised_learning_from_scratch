"""Pure-NumPy binary classification evaluation metrics.

Convention: positive class is 1 (Real Pulsar), negative class is 0 (RFI/Noise).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def _validate_binary_inputs(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert labels to 1D int64 arrays and verify matching shapes and binary values."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)

    if yt.ndim != 1 or yp.ndim != 1:
        raise ValueError(f"Expected 1D arrays, got shapes {yt.shape} and {yp.shape}.")
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"Length mismatch: y_true={yt.shape[0]}, y_pred={yp.shape[0]}.")
    if yt.shape[0] == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")

    valid = np.array([0, 1], dtype=np.int64)
    if not np.all(np.isin(yt, valid)):
        raise ValueError(f"y_true must contain only {{0, 1}}, got {np.unique(yt)}.")
    if not np.all(np.isin(yp, valid)):
        raise ValueError(f"y_pred must contain only {{0, 1}}, got {np.unique(yp)}.")

    return yt, yp


def _safe_div(numerator: float, denominator: float) -> float:
    """Divide safely, returning 0.0 whenever the denominator is 0."""
    return float(numerator / denominator) if denominator != 0 else 0.0


def confusion_matrix_counts(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    pos_label: int = 1,
) -> Dict[str, int]:
    """Compute TP, FP, FN, and TN counts for binary predictions."""
    yt, yp = _validate_binary_inputs(y_true, y_pred)
    pos = int(pos_label)
    neg = 1 - pos

    tp = int(np.sum((yt == pos) & (yp == pos)))
    fp = int(np.sum((yt == neg) & (yp == pos)))
    fn = int(np.sum((yt == pos) & (yp == neg)))
    tn = int(np.sum((yt == neg) & (yp == neg)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def confusion_matrix_array(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return 2x2 confusion matrix [[TN, FP], [FN, TP]] (rows=actual, cols=predicted)."""
    c = confusion_matrix_counts(y_true, y_pred, pos_label=1)
    return np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=np.int64)


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute overall accuracy = (TP + TN) / (TP + TN + FP + FN)."""
    c = confusion_matrix_counts(y_true, y_pred, pos_label=1)
    total = c["tp"] + c["tn"] + c["fp"] + c["fn"]
    return _safe_div(c["tp"] + c["tn"], total)


def precision_score(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    """Compute precision = TP / (TP + FP), returning 0.0 when TP + FP == 0."""
    c = confusion_matrix_counts(y_true, y_pred, pos_label=pos_label)
    return _safe_div(c["tp"], c["tp"] + c["fp"])


def recall_score(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    """Compute recall = TP / (TP + FN), returning 0.0 when TP + FN == 0."""
    c = confusion_matrix_counts(y_true, y_pred, pos_label=pos_label)
    return _safe_div(c["tp"], c["tp"] + c["fn"])


def f1_score(y_true: np.ndarray, y_pred: np.ndarray, pos_label: int = 1) -> float:
    """Compute F1 = 2 * P * R / (P + R), returning 0.0 when P + R == 0."""
    p = precision_score(y_true, y_pred, pos_label=pos_label)
    r = recall_score(y_true, y_pred, pos_label=pos_label)
    return _safe_div(2.0 * p * r, p + r)


def macro_f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute unweighted average of class-0 F1 and class-1 F1."""
    f1_neg = f1_score(y_true, y_pred, pos_label=0)
    f1_pos = f1_score(y_true, y_pred, pos_label=1)
    return 0.5 * (f1_neg + f1_pos)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float | int]:
    """Return full binary evaluation bundle with positive class = 1."""
    c = confusion_matrix_counts(y_true, y_pred, pos_label=1)
    total = c["tp"] + c["tn"] + c["fp"] + c["fn"]

    acc = _safe_div(c["tp"] + c["tn"], total)
    prec = _safe_div(c["tp"], c["tp"] + c["fp"])
    rec = _safe_div(c["tp"], c["tp"] + c["fn"])
    f1_pos = _safe_div(2.0 * prec * rec, prec + rec)

    # Class-0 F1 for macro-F1 transparency under class imbalance.
    c0 = confusion_matrix_counts(y_true, y_pred, pos_label=0)
    prec_0 = _safe_div(c0["tp"], c0["tp"] + c0["fp"])
    rec_0 = _safe_div(c0["tp"], c0["tp"] + c0["fn"])
    f1_0 = _safe_div(2.0 * prec_0 * rec_0, prec_0 + rec_0)
    macro_f1 = 0.5 * (f1_0 + f1_pos)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1_pos,
        "macro_f1": macro_f1,
        "f1_neg": f1_0,
        "tp": c["tp"],
        "fp": c["fp"],
        "fn": c["fn"],
        "tn": c["tn"],
    }


def format_metrics_report(metrics: Dict[str, float | int], title: str = "Evaluation") -> str:
    """Format a metrics dictionary and its 2x2 confusion matrix for console display."""
    lines = [
        f"=== {title} ===",
        f"  Accuracy : {metrics['accuracy']:.4f}",
        f"  Precision: {metrics['precision']:.4f}",
        f"  Recall   : {metrics['recall']:.4f}",
        f"  F1 (pos) : {metrics['f1']:.4f}",
        f"  Macro F1 : {metrics['macro_f1']:.4f}",
        "  Confusion Matrix (rows=Actual, cols=Predicted):",
        f"    Actual 0 (Noise)  -> Pred 0: {metrics['tn']:5d} (TN) | Pred 1: {metrics['fp']:5d} (FP)",
        f"    Actual 1 (Pulsar) -> Pred 0: {metrics['fn']:5d} (FN) | Pred 1: {metrics['tp']:5d} (TP)",
    ]
    return "\n".join(lines)
