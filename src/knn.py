"""From-scratch K-Nearest Neighbors (KNN) binary classifier in pure NumPy.

Features:
- Euclidean (L2) and Manhattan (L1) distances.
- Chunked/batched vectorized distance computation for low RAM usage.
- Majority voting with an explicit deterministic tie-breaking rule:
  whenever class vote counts are tied, predict the class of the single
  nearest neighbor (K=1 among the tied classes). Equal-distance ties
  during neighbor selection are broken deterministically by smaller
  training index (stable sort).
"""

from __future__ import annotations

from typing import Literal, Tuple

import numpy as np

DistanceMetric = Literal["euclidean", "manhattan"]


class KNNClassifier:
    """Memory-safe, pure-NumPy K-Nearest Neighbors classifier.

    Parameters
    ----------
    k : int, default=5
        Number of nearest neighbors to vote over (must be >= 1).
    distance : {"euclidean", "manhattan"}, default="euclidean"
        Distance metric used to rank training samples.
    batch_size : int, default=250
        Number of query rows processed per vectorized distance batch.
    """

    def __init__(
        self,
        k: int = 5,
        distance: DistanceMetric = "euclidean",
        batch_size: int = 250,
    ) -> None:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}.")
        if distance not in ("euclidean", "manhattan"):
            raise ValueError(
                f"Unsupported distance metric '{distance}'. Choose 'euclidean' or 'manhattan'."
            )
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        self.k = int(k)
        self.distance: DistanceMetric = distance
        self.batch_size = int(batch_size)

        self.X_train_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self._train_sq_norms: np.ndarray | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "KNNClassifier":
        """Store training samples (lazy learner; no parametric fitting step)."""
        X_arr = np.asarray(X_train, dtype=np.float64)
        y_arr = np.asarray(y_train, dtype=np.int64)

        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError(f"X_train must be a non-empty 2D array, got {X_arr.shape}.")
        if y_arr.ndim != 1 or len(y_arr) != len(X_arr):
            raise ValueError("y_train must be 1D with the same length as X_train.")
        if self.k > X_arr.shape[0]:
            raise ValueError(
                f"k={self.k} cannot exceed number of training samples ({X_arr.shape[0]})."
            )

        self.X_train_ = np.ascontiguousarray(X_arr)
        self.y_train_ = y_arr.copy()
        # Precompute squared L2 norms once for fast Euclidean batch evaluation.
        self._train_sq_norms = np.sum(self.X_train_ * self.X_train_, axis=1)
        return self

    def _require_fitted(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.X_train_ is None or self.y_train_ is None or self._train_sq_norms is None:
            raise RuntimeError("KNNClassifier must be fitted before calling predict().")
        return self.X_train_, self.y_train_, self._train_sq_norms

    def _pairwise_distances_batch(self, X_batch: np.ndarray) -> np.ndarray:
        """Compute (batch_size, n_train) distances for one query batch."""
        X_train, _, train_sq = self._require_fitted()

        if self.distance == "euclidean":
            # Expanded identity ||q - x||^2 = ||q||^2 + ||x||^2 - 2 q·x^T
            # clamped at 0.0 to prevent tiny negative floating-point rounding noise.
            q_sq = np.sum(X_batch * X_batch, axis=1, keepdims=True)
            sq_dists = q_sq + train_sq[None, :] - 2.0 * (X_batch @ X_train.T)
            return np.sqrt(np.maximum(sq_dists, 0.0))

        # Manhattan (L1): sub-chunk inside the batch if needed to keep peak RAM bounded.
        n_q = X_batch.shape[0]
        n_train = X_train.shape[0]
        n_features = X_train.shape[1]
        # Target <= ~64 MB temporary diff buffer (float64 = 8 bytes).
        bytes_per_query = max(1, n_train * n_features * 8)
        sub_step = max(1, min(n_q, (64 * 1024 * 1024) // bytes_per_query))

        dists = np.empty((n_q, n_train), dtype=np.float64)
        for s in range(0, n_q, sub_step):
            e = min(s + sub_step, n_q)
            diff = np.abs(X_batch[s:e, None, :] - X_train[None, :, :])
            dists[s:e] = np.sum(diff, axis=2)
        return dists

    def _top_k_indices_and_dists(self, dist_batch: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (top_k_indices, top_k_distances) sorted deterministically by (dist, index)."""
        n_q = dist_batch.shape[0]
        k = self.k

        # argpartition narrows candidates quickly; explicit tie-safe sort guarantees
        # smaller training index wins when two training points share identical distance.
        cand_idx = np.argpartition(dist_batch, kth=k - 1, axis=1)[:, :k]
        row_arange = np.arange(n_q)[:, None]
        cand_dist = dist_batch[row_arange, cand_idx]

        # Wait: if another training point outside the first k has an EXACTLY equal
        # distance to the k-th boundary, collect full stable argsort for that row only.
        kth_dist = np.max(cand_dist, axis=1)
        exact_ties = np.sum(dist_batch == kth_dist[:, None], axis=1) > np.sum(
            cand_dist == kth_dist[:, None], axis=1
        )

        # Primary ordering within the k candidates: (distance ascending, train_idx ascending).
        order = np.lexsort((cand_idx, cand_dist), axis=1)
        top_idx = cand_idx[row_arange, order]
        top_dist = cand_dist[row_arange, order]

        if np.any(exact_ties):
            for r in np.flatnonzero(exact_ties):
                stable_order = np.argsort(dist_batch[r], kind="mergesort")[:k]
                top_idx[r] = stable_order
                top_dist[r] = dist_batch[r, stable_order]

        return top_idx, top_dist

    @staticmethod
    def _majority_vote_with_tie_break(neighbor_labels: np.ndarray) -> np.ndarray:
        """Predict class labels using majority vote with deterministic tie-breaking.

        Tie-Breaking Rule:
            Count votes for each class among the K nearest neighbors.
            If there is a unique highest-count class, predict it.
            If two (or more) classes are tied for the highest vote count,
            predict the class of the single nearest neighbor among the tied
            classes (i.e., K=1 tie-break along the distance-sorted neighbors).
        """
        n_q = neighbor_labels.shape[0]
        preds = np.empty(n_q, dtype=np.int64)

        for i in range(n_q):
            labels = neighbor_labels[i]
            classes, counts = np.unique(labels, return_counts=True)
            max_count = np.max(counts)
            tied_classes = classes[counts == max_count]

            if len(tied_classes) == 1:
                preds[i] = tied_classes[0]
            else:
                # Choose the first neighbor (closest by distance, then smallest train idx)
                # whose label belongs to the tied majority classes.
                for lbl in labels:
                    if lbl in tied_classes:
                        preds[i] = lbl
                        break
        return preds

    def kneighbors(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (distances, train_indices) of shape (n_queries, k) for query rows X."""
        X_train, _, _ = self._require_fitted()
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != X_train.shape[1]:
            raise ValueError(f"Expected X with {X_train.shape[1]} features, got {X_arr.shape}.")

        n_q = X_arr.shape[0]
        all_dists = np.empty((n_q, self.k), dtype=np.float64)
        all_indices = np.empty((n_q, self.k), dtype=np.int64)

        for start in range(0, n_q, self.batch_size):
            end = min(start + self.batch_size, n_q)
            dist_batch = self._pairwise_distances_batch(X_arr[start:end])
            idx_batch, top_dist_batch = self._top_k_indices_and_dists(dist_batch)
            all_indices[start:end] = idx_batch
            all_dists[start:end] = top_dist_batch

        return all_dists, all_indices

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary class labels for X in chunks of batch_size."""
        _, y_train, _ = self._require_fitted()
        _, indices = self.kneighbors(X)
        neighbor_labels = y_train[indices]
        return self._majority_vote_with_tie_break(neighbor_labels)

    def predict_positive_vote_fraction(self, X: np.ndarray) -> np.ndarray:
        """Return fraction of the K nearest neighbors belonging to class 1."""
        _, y_train, _ = self._require_fitted()
        _, indices = self.kneighbors(X)
        neighbor_labels = y_train[indices]
        return np.mean(neighbor_labels == 1, axis=1)
