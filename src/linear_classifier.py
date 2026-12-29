"""From-scratch Single-Unit Linear Classifier in pure NumPy.

Forward pass:
    z = X @ w + b
    a = f(z)

Supported activations and training rules:
- "step"       : Perceptron rule (f(z) = 1 if z >= 0 else 0, threshold 0.5).
                 Batch-averaged perceptron update minimizes 0-1 misclassifications;
                 tracked loss is the 0-1 classification error rate.
- "sigmoid"    : Logistic activation (f(z) = 1 / (1 + exp(-clip(z, -500, 500)))).
                 Binary Cross-Entropy (BCE) loss with gradient descent;
                 default threshold 0.5.
- "tanh"       : Hyperbolic tangent (f(z) = tanh(clip(z, -500, 500))).
                 Labels mapped 0 -> -1, 1 -> +1; MSE loss with gradient descent;
                 default threshold 0.0.
- "softsign"   : Optional bonus activation (f(z) = z / (1 + |z|)).
                 Labels mapped 0 -> -1, 1 -> +1; MSE loss with gradient descent;
                 default threshold 0.0.
- "relu"       : Rectified Linear Unit (f(z) = max(0, z)).
                 Binary {0, 1} labels; MSE loss with gradient descent
                 (subgradient 1 at z = 0 to avoid dead-at-init weights);
                 default threshold 0.5.
- "leaky_relu" : Optional bonus activation (f(z) = z if z >= 0 else 0.01 * z).
                 Binary {0, 1} labels; MSE loss with gradient descent;
                 default threshold 0.5.
- "gelu"       : Gaussian Error Linear Unit (tanh approximation).
                 Binary {0, 1} labels; MSE loss with gradient descent;
                 default threshold 0.5.
- "softmax"    : 2-class linear Softmax (two logit outputs Z = X @ W + b).
                 Categorical Cross-Entropy loss with gradient descent;
                 predict_scores() returns class-1 probability; default threshold 0.5.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

import numpy as np

ActivationType = Literal[
    "step",
    "sigmoid",
    "tanh",
    "softsign",
    "relu",
    "leaky_relu",
    "gelu",
    "softmax",
]

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "step": 0.5,
    "sigmoid": 0.5,
    "tanh": 0.0,
    "softsign": 0.0,
    "relu": 0.5,
    "leaky_relu": 0.5,
    "gelu": 0.5,
    "softmax": 0.5,
}

_GELU_SQRT_2_OVER_PI = float(np.sqrt(2.0 / np.pi))
_GELU_COEFF = 0.044715


class LinearClassifier:
    """Single-unit linear binary classifier trained with iterative gradient updates.

    Parameters
    ----------
    activation : {"step", "sigmoid", "tanh", "softsign", "relu", "leaky_relu", "gelu", "softmax"}, default="sigmoid"
        Output activation function f(z).
    learning_rate : float, default=0.01
        Step size eta used in every epoch's weight and bias update.
    epochs : int, default=100
        Number of full passes over the training set.
    threshold : float | None, default=None
        Decision threshold on activation output f(z). If None, uses the
        activation's canonical threshold (0.5 for step/sigmoid/relu/leaky_relu/gelu/softmax,
        0.0 for tanh/softsign).
    leaky_alpha : float, default=0.01
        Negative slope used when ``activation="leaky_relu"``.
    clip_z : float, default=500.0
        Magnitude limit for linear logits z before exp/tanh evaluation.
    """

    def __init__(
        self,
        activation: ActivationType = "sigmoid",
        learning_rate: float = 0.01,
        epochs: int = 100,
        threshold: Optional[float] = None,
        leaky_alpha: float = 0.01,
        clip_z: float = 500.0,
    ) -> None:
        if activation not in DEFAULT_THRESHOLDS:
            raise ValueError(
                f"Unsupported activation '{activation}'. "
                f"Choose one of {sorted(DEFAULT_THRESHOLDS.keys())}."
            )
        if learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}.")
        if clip_z <= 0:
            raise ValueError(f"clip_z must be > 0, got {clip_z}.")

        self.activation: ActivationType = activation
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)
        self.threshold = (
            DEFAULT_THRESHOLDS[activation] if threshold is None else float(threshold)
        )
        self.leaky_alpha = float(leaky_alpha)
        self.clip_z = float(clip_z)

        self.w_: np.ndarray | None = None
        self.b_: float | np.ndarray = 0.0
        self.history_: Dict[str, List[float]] = {
            "train_loss": [],
            "val_loss": [],
        }

    def _softmax_probs(self, Z: np.ndarray) -> np.ndarray:
        """Compute numerically stable 2-class softmax probabilities, shape (n, 2)."""
        Z_clipped = np.clip(Z, -self.clip_z, self.clip_z)
        Z_shift = Z_clipped - np.max(Z_clipped, axis=1, keepdims=True)
        exp_Z = np.exp(Z_shift)
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def _activate(self, z: np.ndarray) -> np.ndarray:
        """Apply f(z) with numerical stability clipping."""
        if self.activation == "softmax":
            # Return class-1 probability so predict_scores() matches other activations.
            return self._softmax_probs(z)[:, 1]

        z_clipped = np.clip(z, -self.clip_z, self.clip_z)

        if self.activation == "step":
            return (z_clipped >= 0.0).astype(np.float64)
        if self.activation == "sigmoid":
            return 1.0 / (1.0 + np.exp(-z_clipped))
        if self.activation == "tanh":
            return np.tanh(z_clipped)
        if self.activation == "softsign":
            return z_clipped / (1.0 + np.abs(z_clipped))
        if self.activation == "relu":
            return np.maximum(0.0, z_clipped)
        if self.activation == "gelu":
            u = _GELU_SQRT_2_OVER_PI * (z_clipped + _GELU_COEFF * (z_clipped ** 3))
            u_clipped = np.clip(u, -self.clip_z, self.clip_z)
            return 0.5 * z_clipped * (1.0 + np.tanh(u_clipped))
        # leaky_relu
        return np.where(z_clipped >= 0.0, z_clipped, self.leaky_alpha * z_clipped)

    def _encode_targets(self, y: np.ndarray) -> np.ndarray:
        """Convert {0, 1} labels to the activation's target range."""
        y_arr = np.asarray(y, dtype=np.float64)
        if self.activation in ("tanh", "softsign"):
            return 2.0 * y_arr - 1.0  # 0 -> -1, 1 -> +1
        return y_arr

    def _compute_loss(self, y_binary: np.ndarray, a: np.ndarray) -> float:
        """Compute training/validation objective matching the chosen activation."""
        if self.activation == "step":
            # 0-1 classification error rate.
            return float(np.mean((a >= self.threshold).astype(np.float64) != y_binary))
        if self.activation == "sigmoid":
            eps = 1e-12
            a_safe = np.clip(a, eps, 1.0 - eps)
            return float(
                -np.mean(y_binary * np.log(a_safe) + (1.0 - y_binary) * np.log(1.0 - a_safe))
            )
        if self.activation == "softmax":
            # Categorical Cross-Entropy with 2-class probabilities [1 - p1, p1].
            eps = 1e-12
            p1 = np.clip(a, eps, 1.0 - eps)
            p0 = 1.0 - p1
            return float(-np.mean(y_binary * np.log(p1) + (1.0 - y_binary) * np.log(p0)))
        # tanh, softsign, relu, leaky_relu, gelu use Mean Squared Error on encoded targets.
        y_enc = self._encode_targets(y_binary)
        return float(np.mean((a - y_enc) ** 2))

    def _compute_gradients(
        self,
        X: np.ndarray,
        y_binary: np.ndarray,
        z: np.ndarray,
        a: np.ndarray,
    ) -> tuple[np.ndarray, float | np.ndarray]:
        """Compute (dw, db) update directions for one full batch."""
        n = X.shape[0]
        if self.activation == "step":
            # Batch-averaged Perceptron update: move toward misclassified points.
            error = y_binary - a
            grad_w = -(X.T @ error) / n
            grad_b = float(-np.mean(error))
            return grad_w, grad_b

        if self.activation == "sigmoid":
            # BCE + Sigmoid derivative simplifies cleanly to (a - y) / n.
            diff = (a - y_binary) / n
            grad_w = X.T @ diff
            grad_b = float(np.sum(diff))
            return grad_w, grad_b

        if self.activation == "softmax":
            # 2-class Softmax + Categorical Cross-Entropy: dZ = (P - Y_onehot) / n.
            probs = self._softmax_probs(z)
            y_int = y_binary.astype(np.int64)
            y_onehot = np.zeros_like(probs)
            y_onehot[np.arange(n), y_int] = 1.0
            dZ = (probs - y_onehot) / n
            grad_w = X.T @ dZ
            grad_b = np.sum(dZ, axis=0)
            return grad_w, grad_b

        y_enc = self._encode_targets(y_binary)
        if self.activation == "tanh":
            # d/dz [mean((tanh(z) - y)^2)] = (2/n) * (a - y) * (1 - a^2)
            dz = (2.0 / n) * (a - y_enc) * (1.0 - a * a)
        elif self.activation == "softsign":
            # d/dz [z / (1 + |z|)] = 1 / (1 + |z|)^2
            z_clipped = np.clip(z, -self.clip_z, self.clip_z)
            deriv = 1.0 / ((1.0 + np.abs(z_clipped)) ** 2)
            dz = (2.0 / n) * (a - y_enc) * deriv
        elif self.activation == "relu":
            # Subgradient 1 at z = 0 avoids permanently dead weights from zero init.
            z_clipped = np.clip(z, -self.clip_z, self.clip_z)
            deriv = (z_clipped >= 0.0).astype(np.float64)
            dz = (2.0 / n) * (a - y_enc) * deriv
        elif self.activation == "gelu":
            z_clipped = np.clip(z, -self.clip_z, self.clip_z)
            u = _GELU_SQRT_2_OVER_PI * (z_clipped + _GELU_COEFF * (z_clipped ** 3))
            u_clipped = np.clip(u, -self.clip_z, self.clip_z)
            tanh_u = np.tanh(u_clipped)
            sech2_u = 1.0 - tanh_u * tanh_u
            du_dz = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_COEFF * (z_clipped ** 2))
            deriv = 0.5 * (1.0 + tanh_u) + 0.5 * z_clipped * sech2_u * du_dz
            dz = (2.0 / n) * (a - y_enc) * deriv
        else:
            # leaky_relu
            z_clipped = np.clip(z, -self.clip_z, self.clip_z)
            deriv = np.where(z_clipped >= 0.0, 1.0, self.leaky_alpha)
            dz = (2.0 / n) * (a - y_enc) * deriv

        grad_w = X.T @ dz
        grad_b = float(np.sum(dz))
        return grad_w, grad_b

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "LinearClassifier":
        """Train weights w and bias b via iterative gradient/perceptron updates."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64)

        if X_tr.ndim != 2 or X_tr.shape[0] == 0:
            raise ValueError(f"X_train must be a non-empty 2D array, got {X_tr.shape}.")
        if y_tr.ndim != 1 or len(y_tr) != len(X_tr):
            raise ValueError("y_train must be 1D with the same length as X_train.")

        has_val = X_val is not None and y_val is not None
        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val, or neither.")
        X_va = np.asarray(X_val, dtype=np.float64) if has_val else None
        y_va = np.asarray(y_val, dtype=np.float64) if has_val else None

        # Deterministic zero initialization avoids random seed sensitivity.
        n_features = X_tr.shape[1]
        if self.activation == "softmax":
            if not np.all(np.isin(y_tr, [0.0, 1.0])):
                raise ValueError("softmax requires binary labels in {0, 1}.")
            if has_val and y_va is not None and not np.all(np.isin(y_va, [0.0, 1.0])):
                raise ValueError("softmax validation labels must be binary in {0, 1}.")
            self.w_ = np.zeros((n_features, 2), dtype=np.float64)
            self.b_ = np.zeros(2, dtype=np.float64)
        else:
            self.w_ = np.zeros(n_features, dtype=np.float64)
            self.b_ = 0.0
        self.history_ = {"train_loss": [], "val_loss": []}

        for _ in range(self.epochs):
            z_tr = X_tr @ self.w_ + self.b_
            a_tr = self._activate(z_tr)
            train_loss = self._compute_loss(y_tr, a_tr)
            self.history_["train_loss"].append(train_loss)

            if has_val and X_va is not None and y_va is not None:
                z_va = X_va @ self.w_ + self.b_
                a_va = self._activate(z_va)
                self.history_["val_loss"].append(self._compute_loss(y_va, a_va))

            grad_w, grad_b = self._compute_gradients(X_tr, y_tr, z_tr, a_tr)
            self.w_ = self.w_ - self.learning_rate * grad_w
            if self.activation == "softmax":
                self.b_ = self.b_ - self.learning_rate * grad_b
            else:
                self.b_ = float(self.b_ - self.learning_rate * grad_b)

        return self

    def predict_raw(self, X: np.ndarray) -> np.ndarray:
        """Compute raw linear scores z = X @ w + b."""
        if self.w_ is None:
            raise RuntimeError("LinearClassifier must be fitted before calling predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.w_.shape[0]:
            raise ValueError(f"Expected X with {self.w_.shape[0]} features, got {X_arr.shape}.")
        return X_arr @ self.w_ + self.b_

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        """Compute activated outputs a = f(X @ w + b)."""
        return self._activate(self.predict_raw(X))

    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Predict binary labels {0, 1} by thresholding activation outputs f(z)."""
        thr = self.threshold if threshold is None else float(threshold)
        scores = self.predict_scores(X)
        return (scores >= thr).astype(np.int64)
