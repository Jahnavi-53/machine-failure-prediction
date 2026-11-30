"""Streamlit dashboard.  Run:  streamlit run app/dashboard.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import config
from src.predict import FailurePredictor

st.set_page_config(page_title="Machine Failure Prediction", layout="wide")


@st.cache_resource
def load_predictor():
    return FailurePredictor()


try:
    predictor = load_predictor()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

st.title("Machine Failure Prediction")

with st.sidebar:
    st.header("Sensor reading")
    reading = {
        "Type": st.selectbox("Product type", ["L", "M", "H"]),
        "Air temperature [K]": st.slider("Air temperature [K]", 295.0, 305.0, 302.0, 0.1),
        "Process temperature [K]": st.slider("Process temperature [K]", 305.0, 314.0, 310.2, 0.1),
        "Rotational speed [rpm]": st.slider("Rotational speed [rpm]", 1150, 2900, 1320, 10),
        "Torque [Nm]": st.slider("Torque [Nm]", 3.0, 80.0, 62.5, 0.5),
        "Tool wear [min]": st.slider("Tool wear [min]", 0, 255, 210, 1),
    }

predict_tab, performance_tab = st.tabs(["Prediction", "Model performance"])

with predict_tab:
    result = predictor.predict(reading, top_k=6)
    left, right = st.columns(2)
    left.metric("Failure score", f"{result['failure_score']:.3f}")
    right.metric("Decision threshold", f"{result['threshold']:.3f}")
    if result["failure_predicted"]:
        st.error("Failure predicted: inspect this machine.")
    else:
        st.success("No failure predicted.")

    st.subheader("Why the model says this")
    st.caption("SHAP values: above zero pushes towards failure, below zero pushes away.")
    contributions = pd.DataFrame(result["explanation"])
    st.bar_chart(contributions, x="feature", y="shap_value", horizontal=True, sort=False)
    contributions["value"] = contributions["value"].astype(str)
    st.dataframe(contributions, hide_index=True)

with performance_tab:
    st.write(f"Selected model: **{predictor.model_name}**. Results on the held-out test set:")
    columns = st.columns(len(predictor.test_metrics))
    for column, (name, value) in zip(columns, predictor.test_metrics.items()):
        column.metric(name.replace("_", "-").upper(), f"{value:.3f}")

    comparison = config.REPORTS_DIR / "cv_comparison.csv"
    if comparison.exists():
        st.subheader("Cross-validation comparison (training set)")
        st.dataframe(pd.read_csv(comparison), hide_index=True)

    images = st.columns(2)
    for column, name in zip(images, ["confusion_matrix.png", "precision_recall_curve.png"]):
        if (config.REPORTS_DIR / name).exists():
            column.image(str(config.REPORTS_DIR / name))
    if (config.REPORTS_DIR / "shap_summary.png").exists():
        st.image(str(config.REPORTS_DIR / "shap_summary.png"), width=800)
