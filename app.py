"""Minimal Streamlit UI for HTRU2 Pulsar Candidate Classification.

Reuses the saved pure-NumPy model bundle and predict_single() from predict.py.

Usage:
    pip install streamlit
    streamlit run app.py
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from predict import CLASS_LABELS, DEFAULT_BUNDLE, DEFAULT_DATA, load_bundle, predict_single
from src.preprocessing import FEATURE_NAMES, load_htru2

st.set_page_config(page_title="HTRU2 Pulsar Detector", layout="centered")


@st.cache_resource
def get_bundle():
    return load_bundle(DEFAULT_BUNDLE)


@st.cache_data
def get_dataset():
    return load_htru2(DEFAULT_DATA)


st.title("HTRU2 Pulsar Candidate Detector")


try:
    bundle = get_bundle()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

best_name = bundle["best_model_name"]
default_values = bundle["scaler"].mean_.astype(float).tolist()

# Initialize session state for the 8 inputs and optional sample metadata.
if "feature_vals" not in st.session_state:
    st.session_state.feature_vals = default_values
    st.session_state.sample_info = None

# Quick-fill buttons for live demos.
X_all, y_all, _ = get_dataset()
col_btn1, col_btn2, col_btn3 = st.columns(3)


def _load_sample(target_class: int | None) -> None:
    rng = np.random.default_rng()
    pool = np.arange(len(y_all)) if target_class is None else np.flatnonzero(y_all == target_class)
    idx = int(rng.choice(pool))
    st.session_state.feature_vals = X_all[idx].astype(float).tolist()
    st.session_state.sample_info = (idx, int(y_all[idx]))
    for i, val in enumerate(st.session_state.feature_vals):
        st.session_state[f"feat_{i}"] = val


col_btn1.button("Random Row", use_container_width=True, on_click=_load_sample, args=(None,))
col_btn2.button("Random Noise (0)", use_container_width=True, on_click=_load_sample, args=(0,))
col_btn3.button("Random Pulsar (1)", use_container_width=True, on_click=_load_sample, args=(1,))

model_choice = st.selectbox(
    "Model",
    options=["best", "knn", "linear", "sigmoid"],
    format_func=lambda k: (
        f"Best (validation winner: {best_name.upper()})"
        if k == "best"
        else {
            "knn": f"KNN (k={bundle['knn'].k}, {bundle['knn'].distance})",
            "linear": f"Linear ({bundle['linear'].activation}, thr={bundle['linear'].threshold:.2f})",
            "sigmoid": f"Sigmoid (thr={bundle['sigmoid'].threshold:.2f})",
        }[k]
    ),
)

st.subheader("Candidate Features (raw, unscaled)")
inputs = []
left, right = st.columns(2)
for i, fname in enumerate(FEATURE_NAMES):
    target_col = left if i < 4 else right
    if f"feat_{i}" not in st.session_state:
        st.session_state[f"feat_{i}"] = float(st.session_state.feature_vals[i])
    val = target_col.number_input(fname, key=f"feat_{i}", format="%.4f")
    inputs.append(val)

if st.button("Predict", type="primary", use_container_width=True):
    res = predict_single(bundle, np.array(inputs, dtype=np.float64), model_choice)

    st.divider()
    if res["prediction"] == 1:
        st.success(f"Prediction: **{res['label']}**")
    else:
        st.info(f"Prediction: **{res['label']}**")

    st.write(f"**Model:** {res['model_desc']}")
   

    if st.session_state.sample_info is not None:
        idx, true_lbl = st.session_state.sample_info
        # Only display true label comparison if inputs still match the loaded row.
        if np.allclose(inputs, X_all[idx], atol=1e-4):
            match = "CORRECT" if res["prediction"] == true_lbl else "WRONG"
            st.caption(f"CSV row `{idx}` actual label: **{CLASS_LABELS[true_lbl]}** → **{match}**")
