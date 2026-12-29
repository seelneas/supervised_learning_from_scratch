"""Unit tests for preprocessing, metrics, KNN, and LinearClassifier."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knn import KNNClassifier
from src.linear_classifier import LinearClassifier
from src.metrics import (
    accuracy_score,
    confusion_matrix_array,
    confusion_matrix_counts,
    evaluate_predictions,
    f1_score,
    macro_f1_score,
    precision_score,
    recall_score,
)
from src.preprocessing import StandardScaler, stratified_split


# ---------------------------------------------------------------------------
# Distance math & KNN tie-breaking tests
# ---------------------------------------------------------------------------
def test_knn_euclidean_and_manhattan_toy_distances() -> None:
    X_train = np.array(
        [
            [0.0, 0.0],
            [3.0, 4.0],   # L2 = 5, L1 = 7 from origin
            [1.0, 1.0],   # L2 = sqrt(2), L1 = 2 from origin
        ]
    )
    y_train = np.array([0, 1, 1])
    query = np.array([[0.0, 0.0]])

    knn_l2 = KNNClassifier(k=3, distance="euclidean", batch_size=2).fit(X_train, y_train)
    d2, idx2 = knn_l2.kneighbors(query)
    assert np.allclose(d2[0], [0.0, np.sqrt(2.0), 5.0])
    assert idx2[0].tolist() == [0, 2, 1]

    knn_l1 = KNNClassifier(k=3, distance="manhattan", batch_size=2).fit(X_train, y_train)
    d1, idx1 = knn_l1.kneighbors(query)
    assert np.allclose(d1[0], [0.0, 2.0, 7.0])
    assert idx1[0].tolist() == [0, 2, 1]


def test_knn_deterministic_tie_breaking_uses_nearest_neighbor() -> None:
    # Query at (0, 0) has K=4 neighbors: two class-1 and two class-0 (2-2 vote tie).
    # The single closest neighbor is class 1 at distance 1.0, so tie-break must pick 1.
    X_train = np.array(
        [
            [1.0, 0.0],   # dist 1.0, class 1
            [2.0, 0.0],   # dist 2.0, class 0
            [3.0, 0.0],   # dist 3.0, class 0
            [4.0, 0.0],   # dist 4.0, class 1
        ]
    )
    y_train = np.array([1, 0, 0, 1])
    query = np.array([[0.0, 0.0]])

    knn = KNNClassifier(k=4, distance="euclidean").fit(X_train, y_train)
    assert knn.predict(query).tolist() == [1]

    # Flip closest neighbor to class 0 while keeping 2-2 vote tie -> must predict 0.
    y_train_flipped = np.array([0, 1, 1, 0])
    knn_flipped = KNNClassifier(k=4, distance="euclidean").fit(X_train, y_train_flipped)
    assert knn_flipped.predict(query).tolist() == [0]


def test_knn_exact_distance_tie_is_deterministic() -> None:
    X_train = np.array([[-1.0, 0.0], [1.0, 0.0]])
    y_train = np.array([0, 1])
    query = np.array([[0.0, 0.0]])

    # Both points are at distance 1.0; smaller index (0, label 0) must come first.
    knn = KNNClassifier(k=2, distance="manhattan").fit(X_train, y_train)
    dists, idx = knn.kneighbors(query)
    assert np.allclose(dists[0], [1.0, 1.0])
    assert idx[0].tolist() == [0, 1]
    assert knn.predict(query).tolist() == [0]


def test_knn_batch_size_invariance() -> None:
    rng = np.random.default_rng(7)
    X_train = rng.normal(size=(80, 5))
    y_train = rng.integers(0, 2, size=80)
    X_query = rng.normal(size=(23, 5))

    for metric in ("euclidean", "manhattan"):
        preds_small = KNNClassifier(k=5, distance=metric, batch_size=3).fit(X_train, y_train).predict(X_query)
        preds_large = KNNClassifier(k=5, distance=metric, batch_size=50).fit(X_train, y_train).predict(X_query)
        assert np.array_equal(preds_small, preds_large)


# ---------------------------------------------------------------------------
# Scaler leakage & stratified split tests
# ---------------------------------------------------------------------------
def test_standard_scaler_no_leakage_and_zero_std_guard() -> None:
    X_train = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    # Huge outliers in validation/test must NOT affect fitted mean_ or std_.
    X_val = np.array([[1000.0, 999.0], [-500.0, -999.0]])

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    expected_mean = np.array([3.0, 5.0])
    expected_std = np.array([np.std([1.0, 3.0, 5.0]), 0.0])

    assert np.allclose(scaler.mean_, expected_mean)
    assert np.allclose(scaler.std_, expected_std)
    # Zero-variance column should be centered to 0.0 without NaN or inf.
    assert np.all(np.isfinite(X_train_s))
    assert np.allclose(X_train_s[:, 1], 0.0)

    X_val_s = scaler.transform(X_val)
    assert np.allclose(scaler.mean_, expected_mean)
    assert np.allclose(scaler.std_, expected_std)
    assert np.all(np.isfinite(X_val_s))

    # Inverse transform recovers original values.
    assert np.allclose(scaler.inverse_transform(X_train_s), X_train)


def test_standard_scaler_transform_before_fit_raises() -> None:
    with pytest.raises(RuntimeError):
        StandardScaler().transform(np.array([[1.0, 2.0]]))


def test_stratified_split_disjoint_and_preserves_ratio() -> None:
    rng = np.random.default_rng(42)
    n = 1000
    y = np.zeros(n, dtype=np.int64)
    y[:92] = 1  # ~9.2% positives
    rng.shuffle(y)
    X = rng.normal(size=(n, 4))

    split_a = stratified_split(X, y, 0.70, 0.15, 0.15, seed=42)
    split_b = stratified_split(X, y, 0.70, 0.15, 0.15, seed=42)

    # Deterministic across repeated calls.
    assert np.array_equal(split_a.train_idx, split_b.train_idx)
    assert np.array_equal(split_a.val_idx, split_b.val_idx)
    assert np.array_equal(split_a.test_idx, split_b.test_idx)

    # Disjoint and exhaustive.
    combined = np.concatenate([split_a.train_idx, split_a.val_idx, split_a.test_idx])
    assert len(combined) == n
    assert len(np.unique(combined)) == n

    # Stratification preserves class ratio tightly.
    base_rate = y.mean()
    for name, subset_y in [
        ("train", split_a.y_train),
        ("val", split_a.y_val),
        ("test", split_a.y_test),
    ]:
        assert abs(subset_y.mean() - base_rate) < 0.005, f"Ratio drifted in {name}"


# ---------------------------------------------------------------------------
# Metrics tests
# ---------------------------------------------------------------------------
def test_metrics_known_values_and_confusion_matrix() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_pred = np.array([0, 0, 1, 0, 1, 1])  # TN=2, FP=1, FN=1, TP=2

    counts = confusion_matrix_counts(y_true, y_pred)
    assert counts == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}
    assert np.array_equal(confusion_matrix_array(y_true, y_pred), np.array([[2, 1], [1, 2]]))

    assert np.isclose(accuracy_score(y_true, y_pred), 4 / 6)
    assert np.isclose(precision_score(y_true, y_pred), 2 / 3)
    assert np.isclose(recall_score(y_true, y_pred), 2 / 3)
    assert np.isclose(f1_score(y_true, y_pred), 2 / 3)
    assert np.isclose(macro_f1_score(y_true, y_pred), 2 / 3)


def test_metrics_edge_cases_no_zero_division() -> None:
    y_true = np.array([0, 0, 0, 1])
    y_all_zero = np.zeros_like(y_true)

    res = evaluate_predictions(y_true, y_all_zero)
    assert np.isclose(res["accuracy"], 0.75)
    assert res["precision"] == 0.0
    assert res["recall"] == 0.0
    assert res["f1"] == 0.0
    assert res["tp"] == 0 and res["fp"] == 0 and res["fn"] == 1 and res["tn"] == 3

    # Perfect predictions.
    perfect = evaluate_predictions(y_true, y_true)
    assert perfect["accuracy"] == 1.0
    assert perfect["precision"] == 1.0
    assert perfect["recall"] == 1.0
    assert perfect["f1"] == 1.0
    assert perfect["macro_f1"] == 1.0


# ---------------------------------------------------------------------------
# Linear classifier tests
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "activation",
    ["step", "sigmoid", "tanh", "softsign", "relu", "leaky_relu", "gelu", "softmax"],
)
def test_linear_classifier_learns_separable_toy_data(activation: str) -> None:
    rng = np.random.default_rng(123)
    X_neg = rng.normal(loc=-2.0, scale=0.4, size=(40, 2))
    X_pos = rng.normal(loc=+2.0, scale=0.4, size=(40, 2))
    X = np.vstack([X_neg, X_pos])
    y = np.array([0] * 40 + [1] * 40)

    clf = LinearClassifier(activation=activation, learning_rate=0.1, epochs=100)
    clf.fit(X, y, X, y)

    preds = clf.predict(X)
    assert accuracy_score(y, preds) == 1.0
    assert len(clf.history_["train_loss"]) == 100
    assert len(clf.history_["val_loss"]) == 100


def test_linear_classifier_sigmoid_loss_decreases_and_clipping_is_stable() -> None:
    X = np.array([[-3.0, -3.0], [-2.0, -1.0], [2.0, 1.0], [3.0, 3.0]])
    y = np.array([0, 0, 1, 1])

    clf = LinearClassifier(activation="sigmoid", learning_rate=0.2, epochs=40).fit(X, y)
    losses = clf.history_["train_loss"]
    assert losses[-1] < losses[0]
    assert all(losses[i] <= losses[i - 1] + 1e-12 for i in range(1, len(losses)))

    # Extreme inputs must not produce NaN or inf.
    X_extreme = np.array([[-1e5, -1e5], [1e5, 1e5]])
    scores = clf.predict_scores(X_extreme)
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_linear_classifier_custom_threshold() -> None:
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0, 1, 1])
    clf = LinearClassifier(activation="sigmoid", learning_rate=0.5, epochs=50).fit(X, y)
    scores = clf.predict_scores(X)
    assert np.array_equal(clf.predict(X, threshold=0.01), np.ones(3, dtype=np.int64))
    assert np.array_equal(clf.predict(X, threshold=0.9999), (scores >= 0.9999).astype(np.int64))


def test_linear_classifier_softmax_loss_decreases_and_clipping_is_stable() -> None:
    X = np.array([[-3.0, -3.0], [-2.0, -1.0], [2.0, 1.0], [3.0, 3.0]])
    y = np.array([0, 0, 1, 1])

    clf = LinearClassifier(activation="softmax", learning_rate=0.2, epochs=40).fit(X, y)
    assert clf.w_ is not None and clf.w_.shape == (2, 2)
    assert isinstance(clf.b_, np.ndarray) and clf.b_.shape == (2,)
    assert clf.predict_raw(X).shape == (4, 2)

    losses = clf.history_["train_loss"]
    assert losses[-1] < losses[0]
    assert all(losses[i] <= losses[i - 1] + 1e-12 for i in range(1, len(losses)))

    X_extreme = np.array([[-1e5, -1e5], [1e5, 1e5]])
    scores = clf.predict_scores(X_extreme)
    assert np.all(np.isfinite(scores))
    assert np.all((scores >= 0.0) & (scores <= 1.0))


def test_linear_classifier_rejects_invalid_args() -> None:
    with pytest.raises(ValueError):
        LinearClassifier(activation="unknown")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        LinearClassifier(learning_rate=0.0)
    with pytest.raises(ValueError):
        LinearClassifier(epochs=0)
