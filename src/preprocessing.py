"""Data loading, stratified splitting, and train-only Z-score standardization.

All core splitting and scaling logic uses pure Python and NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

FEATURE_NAMES: Tuple[str, ...] = (
    "Profile_mean",
    "Profile_stdev",
    "Profile_skewness",
    "Profile_kurtosis",
    "DM_mean",
    "DM_stdev",
    "DM_skewness",
    "DM_kurtosis",
)

TARGET_NAME: str = "class"


@dataclass(frozen=True)
class DatasetSplit:
    """Container holding stratified train, validation, and test arrays."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    feature_names: Tuple[str, ...] = FEATURE_NAMES


def load_htru2(csv_path: str | Path) -> Tuple[np.ndarray, np.ndarray, Tuple[str, ...]]:
    """Load HTRU_2.csv (no header row) into NumPy feature matrix X and label vector y.

    Parameters
    ----------
    csv_path : str | Path
        Path to ``data/HTRU_2.csv``.

    Returns
    -------
    X : np.ndarray, shape (n_samples, 8), dtype float64
        Continuous pulsar candidate features.
    y : np.ndarray, shape (n_samples,), dtype int64
        Binary target labels (0 = RFI/Noise, 1 = Real Pulsar).
    feature_names : tuple[str, ...]
        Explicitly assigned column names matching the UCI HTRU2 schema.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    raw = np.loadtxt(path, delimiter=",", dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != len(FEATURE_NAMES) + 1:
        raise ValueError(
            f"Expected shape (n_samples, {len(FEATURE_NAMES) + 1}), got {raw.shape}."
        )
    if np.isnan(raw).any():
        raise ValueError("HTRU2 dataset unexpectedly contains NaN values.")

    X = raw[:, :-1].astype(np.float64)
    y = raw[:, -1].astype(np.int64)

    unique_labels = np.unique(y)
    if not np.array_equal(unique_labels, np.array([0, 1], dtype=np.int64)):
        raise ValueError(f"Expected binary labels [0, 1], got {unique_labels}.")

    return X, y, FEATURE_NAMES


def stratified_split(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplit:
    """Split (X, y) into stratified train/validation/test subsets.

    Shuffles row indices independently inside each class using a seeded NumPy
    generator so that every subset preserves the overall class balance.

    Parameters
    ----------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, shape (n_samples,)
    train_ratio, val_ratio, test_ratio : float
        Positive fractions that must sum to 1.0.
    seed : int, default=42
        Fixed random seed for reproducibility.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)

    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}.")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must be 1D with the same length as X.")
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("Split ratios must all be strictly positive.")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-9):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    rng = np.random.default_rng(seed)

    train_parts: list[np.ndarray] = []
    val_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []

    for cls in np.unique(y):
        cls_indices = np.flatnonzero(y == cls)
        rng.shuffle(cls_indices)

        n_cls = len(cls_indices)
        n_train = int(np.round(n_cls * train_ratio))
        n_val = int(np.round(n_cls * val_ratio))
        # Assign remaining class samples to test so every sample is used once.
        n_test = n_cls - n_train - n_val
        if n_test < 0:
            n_val += n_test
            n_test = 0

        train_parts.append(cls_indices[:n_train])
        val_parts.append(cls_indices[n_train : n_train + n_val])
        test_parts.append(cls_indices[n_train + n_val :])

    train_idx = np.concatenate(train_parts)
    val_idx = np.concatenate(val_parts)
    test_idx = np.concatenate(test_parts)

    # Shuffle combined indices inside each split so classes are not grouped together.
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)

    return DatasetSplit(
        X_train=X[train_idx],
        y_train=y[train_idx],
        X_val=X[val_idx],
        y_val=y[val_idx],
        X_test=X[test_idx],
        y_test=y[test_idx],
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
    )


class StandardScaler:
    """Train-only Z-score standardizer: (X - mu_train) / sigma_train.

    Zero-variance features are safely divided by 1.0 instead of 0.0 so
    constant columns remain 0.0 after centering without producing NaN or inf.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.std_safe_: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "StandardScaler":
        """Compute per-feature mean and population standard deviation on X_train only."""
        X_arr = np.asarray(X_train, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError(f"X_train must be a non-empty 2D array, got {X_arr.shape}.")

        self.mean_ = np.mean(X_arr, axis=0)
        self.std_ = np.std(X_arr, axis=0, ddof=0)
        # Guard against zero standard deviation.
        self.std_safe_ = np.where(self.std_ == 0.0, 1.0, self.std_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply fitted training statistics to X without updating mean_ or std_."""
        if self.mean_ is None or self.std_safe_ is None:
            raise RuntimeError("StandardScaler must be fitted before calling transform().")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(
                f"Expected X with {self.mean_.shape[0]} features, got shape {X_arr.shape}."
            )
        return (X_arr - self.mean_) / self.std_safe_

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        """Fit on X_train and return the standardized training matrix."""
        return self.fit(X_train).transform(X_train)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """Convert standardized values back to original feature units."""
        if self.mean_ is None or self.std_safe_ is None:
            raise RuntimeError("StandardScaler must be fitted before calling inverse_transform().")
        X_arr = np.asarray(X_scaled, dtype=np.float64)
        return X_arr * self.std_safe_ + self.mean_


def prepare_htru2_splits(
    csv_path: str | Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[DatasetSplit, DatasetSplit, StandardScaler]:
    """Load HTRU2, perform stratified 70/15/15 split, and apply train-only scaling.

    Returns
    -------
    raw_split : DatasetSplit
        Unscaled stratified split.
    scaled_split : DatasetSplit
        Split transformed using a ``StandardScaler`` fitted ONLY on ``X_train``.
    scaler : StandardScaler
        The fitted scaler (containing ``mean_`` and ``std_`` from training rows only).
    """
    X, y, _ = load_htru2(csv_path)
    raw_split = stratified_split(
        X,
        y,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(raw_split.X_train)
    X_val_scaled = scaler.transform(raw_split.X_val)
    X_test_scaled = scaler.transform(raw_split.X_test)

    scaled_split = DatasetSplit(
        X_train=X_train_scaled,
        y_train=raw_split.y_train.copy(),
        X_val=X_val_scaled,
        y_val=raw_split.y_val.copy(),
        X_test=X_test_scaled,
        y_test=raw_split.y_test.copy(),
        train_idx=raw_split.train_idx.copy(),
        val_idx=raw_split.val_idx.copy(),
        test_idx=raw_split.test_idx.copy(),
        feature_names=raw_split.feature_names,
    )
    return raw_split, scaled_split, scaler
