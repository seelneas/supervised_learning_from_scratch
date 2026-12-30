"""Load the saved HTRU2 model bundle and classify any custom or random candidate.

Examples
--------
# Classify a random candidate from data/HTRU_2.csv using the best saved model (KNN):
python predict.py --random

# Classify a random candidate using the Linear or Sigmoid model:
python predict.py --random --model linear
python predict.py --random --model sigmoid

# Classify a custom 8-feature candidate (raw, unscaled values):
python predict.py --features 140.56 55.68 -0.23 -0.70 3.20 19.11 7.98 74.24
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knn import KNNClassifier
from src.linear_classifier import LinearClassifier
from src.preprocessing import FEATURE_NAMES, StandardScaler, load_htru2

DEFAULT_BUNDLE = PROJECT_ROOT / "models" / "htru2_models.npz"
DEFAULT_DATA = PROJECT_ROOT / "data" / "HTRU_2.csv"
CLASS_LABELS = {0: "RFI / Noise (0)", 1: "Real Pulsar (1)"}


def load_bundle(bundle_path: Path) -> dict:
    """Load saved scaler and classifiers from a pure-NumPy .npz archive."""
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Saved model bundle not found: {bundle_path}\n"
            "Run `python experiments/run_experiments.py` first to train and save it."
        )

    with np.load(bundle_path, allow_pickle=False) as data:
        scaler = StandardScaler()
        scaler.mean_ = data["scaler_mean"].astype(np.float64)
        scaler.std_ = data["scaler_std"].astype(np.float64)
        scaler.std_safe_ = data["scaler_std_safe"].astype(np.float64)

        knn = KNNClassifier(
            k=int(data["knn_k"]),
            distance=str(data["knn_distance"]),
        )
        knn.X_train_ = np.ascontiguousarray(data["knn_X_train"].astype(np.float64))
        knn.y_train_ = data["knn_y_train"].astype(np.int64)
        knn._train_sq_norms = np.sum(knn.X_train_ * knn.X_train_, axis=1)

        lin_act = str(data["linear_activation"])
        lin_thr = float(data["linear_threshold"])
        linear = LinearClassifier(activation=lin_act, threshold=lin_thr)
        linear.w_ = data["linear_w"].astype(np.float64)
        lin_b = data["linear_b"].astype(np.float64)
        linear.b_ = lin_b if lin_act == "softmax" else float(lin_b)

        sig_thr = float(data["sigmoid_threshold"])
        sigmoid = LinearClassifier(activation="sigmoid", threshold=sig_thr)
        sigmoid.w_ = data["sigmoid_w"].astype(np.float64)
        sigmoid.b_ = float(data["sigmoid_b"])

        return {
            "best_model_name": str(data["best_model_name"]),
            "scaler": scaler,
            "knn": knn,
            "linear": linear,
            "sigmoid": sigmoid,
        }


def predict_single(bundle: dict, raw_features: np.ndarray, model_choice: str) -> dict:
    """Scale one 8-feature candidate and classify it with the selected saved model."""
    x_raw = np.asarray(raw_features, dtype=np.float64).reshape(1, -1)
    if x_raw.shape[1] != len(FEATURE_NAMES):
        raise ValueError(
            f"Expected {len(FEATURE_NAMES)} features, got {x_raw.shape[1]}."
        )

    x_scaled = bundle["scaler"].transform(x_raw)
    name = bundle["best_model_name"] if model_choice == "best" else model_choice
    model = bundle[name]

    if name == "knn":
        pred = int(model.predict(x_scaled)[0])
        score = float(model.predict_positive_vote_fraction(x_scaled)[0])
        score_label = f"pulsar neighbor vote fraction ({int(round(score * model.k))}/{model.k})"
        desc = f"KNN (k={model.k}, distance={model.distance})"
    else:
        pred = int(model.predict(x_scaled)[0])
        score = float(model.predict_scores(x_scaled)[0])
        score_label = f"activation score (threshold={model.threshold:.2f})"
        desc = f"Linear ({model.activation}, threshold={model.threshold:.2f})"

    return {
        "model_key": name,
        "model_desc": desc,
        "prediction": pred,
        "label": CLASS_LABELS[pred],
        "score": score,
        "score_label": score_label,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify a pulsar candidate using the saved HTRU2 model bundle."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--random",
        action="store_true",
        help="Pick a random row from data/HTRU_2.csv and compare prediction vs true label.",
    )
    group.add_argument(
        "--features",
        nargs=len(FEATURE_NAMES),
        type=float,
        metavar=tuple(FEATURE_NAMES),
        help="Eight raw (unscaled) candidate feature values.",
    )
    parser.add_argument(
        "--model",
        choices=("best", "knn", "linear", "sigmoid"),
        default="best",
        help="Which saved model to use (default: best model by validation F1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for --random.",
    )
    parser.add_argument(
        "--bundle",
        type=Path,
        default=DEFAULT_BUNDLE,
        help=f"Path to saved .npz bundle (default: {DEFAULT_BUNDLE.name}).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help=f"Path to HTRU_2.csv for --random (default: {DEFAULT_DATA.name}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_bundle(args.bundle)

    true_label = None
    row_idx = None
    if args.random:
        X_all, y_all, _ = load_htru2(args.data)
        rng = np.random.default_rng(args.seed)
        row_idx = int(rng.integers(0, len(X_all)))
        raw_features = X_all[row_idx]
        true_label = int(y_all[row_idx])
    else:
        raw_features = np.array(args.features, dtype=np.float64)

    result = predict_single(bundle, raw_features, args.model)

    print("=== HTRU2 Candidate Prediction ===")
    if row_idx is not None:
        print(f"Sample CSV row : {row_idx}")
    print(f"Model used     : {result['model_desc']}")
    print("Input features :", {k: round(float(v), 4) for k, v in zip(FEATURE_NAMES, raw_features)})
    print(f"Prediction     : {result['label']}")
    print(f"Confidence     : {result['score']:.4f} ({result['score_label']})")
    if true_label is not None:
        status = "CORRECT" if result["prediction"] == true_label else "WRONG"
        print(f"Actual label   : {CLASS_LABELS[true_label]} -> {status}")


if __name__ == "__main__":
    main()
