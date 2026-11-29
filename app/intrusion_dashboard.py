"""Streamlit demo for per-flow network intrusion classification.

The bundled dashboard uses a trained Random Forest checkpoint. It classifies
one flow at a time and is intended for education and experimentation only.

    streamlit run app/intrusion_dashboard.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config

st.set_page_config(page_title="Network Intrusion Detection", page_icon="🛡️", layout="wide")

RF_PATH = config.MODELS_DIR / "rf_baseline.pkl"


@st.cache_resource
def load_artifacts():
    """Load the trusted, repository-provided model and preprocessing assets."""
    required = (
        RF_PATH,
        config.SCALER_PATH,
        config.LABEL_MAP_PATH,
        config.FEATURE_COLUMNS_PATH,
    )
    missing = [str(path.relative_to(config.ROOT)) for path in required if not path.exists()]
    if missing:
        return None, missing

    # Pickle/joblib files can execute code when loaded. Only load artifacts from
    # a repository/source that you trust.
    rf = joblib.load(RF_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    with open(config.LABEL_MAP_PATH, encoding="utf-8") as f:
        label_map = json.load(f)
    with open(config.FEATURE_COLUMNS_PATH, encoding="utf-8") as f:
        feature_columns = json.load(f)

    names = [name for name, _ in sorted(label_map.items(), key=lambda item: item[1])]
    if len(feature_columns) != config.NUM_FEATURES:
        raise ValueError(
            f"Feature schema has {len(feature_columns)} columns; expected {config.NUM_FEATURES}."
        )
    if getattr(rf, "n_features_in_", None) != len(feature_columns):
        raise ValueError("The saved Random Forest does not match the feature schema.")
    return (rf, scaler, names, feature_columns), []


def predict(rf, names: list[str], flow_scaled: np.ndarray):
    """Return the predicted class, confidence, and aligned class probabilities."""
    raw_probabilities = rf.predict_proba(flow_scaled)[0]
    probabilities = np.zeros(len(names), dtype=float)
    for column, class_id in enumerate(rf.classes_):
        probabilities[int(class_id)] = raw_probabilities[column]
    predicted_index = int(probabilities.argmax())
    return names[predicted_index], float(probabilities[predicted_index]), probabilities


st.title("🛡️ Network Intrusion Detection")
st.caption(
    f"Educational per-flow classifier using Random Forest; each input row contains "
    f"{config.NUM_FEATURES} numeric features. This is not a live network sensor."
)
st.warning(
    "Research/demo only. The bundled experiment uses synthetic data and must not "
    "be treated as a production security control."
)

artifacts, missing = load_artifacts()
if artifacts is None:
    st.error("Required model/preprocessing files are missing:")
    for item in missing:
        st.write(f"- `{item}`")
    st.info("Run the preprocessing and training pipeline to generate the missing files.")
    st.stop()

rf, scaler, class_names, feature_columns = artifacts

with st.sidebar:
    st.header("Input")
    mode = st.radio(
        "Flow source",
        ["Sample from bundled test set", "Upload CSV", "Synthetic demonstration"],
    )

flow_scaled = None
true_label = None

if mode == "Sample from bundled test set":
    x_path = config.PROCESSED_DIR / "X_test.npy"
    y_path = config.PROCESSED_DIR / "y_test.npy"
    if not x_path.exists() or not y_path.exists():
        st.error("The bundled test sample is unavailable. Run the preprocessing pipeline first.")
        st.stop()
    X_test = np.load(x_path)
    y_test = np.load(y_path)
    if len(X_test) == 0 or len(X_test) != len(y_test):
        st.error("The saved test split is empty or inconsistent.")
        st.stop()
    index = st.sidebar.slider("Test flow index", 0, len(X_test) - 1, 0)
    flow_scaled = np.asarray(X_test[index:index + 1], dtype=np.float32)
    true_label = class_names[int(y_test[index])]
    st.sidebar.info(f"Known test label: **{true_label}**")

elif mode == "Upload CSV":
    uploaded = st.sidebar.file_uploader(
        "CSV containing the expected feature columns", type=["csv"]
    )
    if uploaded is None:
        st.info("Upload a CSV file. The dashboard scores its first row.")
        st.stop()

    try:
        frame = pd.read_csv(uploaded)
        frame.columns = [str(column).strip() for column in frame.columns]
        missing_columns = [column for column in feature_columns if column not in frame.columns]
        if missing_columns:
            st.error(
                "The CSV does not contain the full feature schema. Missing columns: "
                + ", ".join(missing_columns[:8])
                + (" …" if len(missing_columns) > 8 else "")
            )
            st.stop()
        if frame.empty:
            st.error("The uploaded CSV contains no rows.")
            st.stop()
        feature_frame = frame.loc[:, feature_columns].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(feature_frame.to_numpy(dtype=float)).all():
            st.error("The selected feature columns contain missing or non-finite values.")
            st.stop()
        raw_flow = feature_frame.iloc[[0]].to_numpy(dtype=np.float32)
        flow_scaled = scaler.transform(raw_flow).astype(np.float32)
        st.caption("Only the first CSV row is scored in this demo.")
    except Exception as exc:
        st.error(f"Could not read or validate the uploaded CSV: {exc}")
        st.stop()

else:
    # This is an arbitrary vector in the model's scaled input space, not a
    # realistic network flow and not a substitute for real traffic data.
    rng = np.random.default_rng(42)
    flow_scaled = rng.uniform(0.0, 1.0, size=(1, len(feature_columns))).astype(np.float32)
    st.info("This mode uses a random illustrative feature vector, not real network traffic.")

if flow_scaled is None or flow_scaled.shape != (1, len(feature_columns)):
    st.error("Input shape does not match the model's expected feature schema.")
    st.stop()

label, confidence, probabilities = predict(rf, class_names, flow_scaled)
is_attack = label != "Benign"

left, right = st.columns(2)
with left:
    if is_attack:
        st.error(f"### 🚨 Predicted class: {label}")
    else:
        st.success("### ✅ Predicted class: Benign")
with right:
    st.metric("Top-class probability", f"{confidence:.1%}")

if true_label is not None:
    st.write(f"**Ground-truth label:** {true_label}")
    st.write(f"**Prediction matches test label:** {'Yes' if label == true_label else 'No'}")

st.subheader("Class probabilities")
probability_frame = pd.DataFrame(
    {"Probability": probabilities}, index=class_names
).sort_values("Probability", ascending=False)
st.bar_chart(probability_frame)
st.dataframe(probability_frame.style.format("{:.2%}"), use_container_width=True)

with st.expander("Show model input (scaled feature values)"):
    st.dataframe(
        pd.DataFrame(flow_scaled, columns=feature_columns),
        use_container_width=True,
    )
