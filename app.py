"""Streamlit production app: live inference, model lineage, data drift."""
from __future__ import annotations

import json

import joblib
import pandas as pd
import streamlit as st

from src.common import CHAMPION_PATH, PROCESSED_DIR, REPORTS_DIR, feature_columns, load_params
from src.monitor_drift import append_inference_log, load_inference_log, run_drift_check

st.set_page_config(page_title="Mental Tiredness Predictor", page_icon="🧠", layout="wide")
params = load_params()


@st.cache_resource
def load_model():
    return joblib.load(CHAMPION_PATH)


@st.cache_data
def load_schema() -> dict:
    with open(PROCESSED_DIR / "feature_schema.json", encoding="utf-8") as f:
        return json.load(f)


def read_json(name: str):
    p = REPORTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


st.title("🧠 Mental Tiredness Score Predictor")
st.caption("End-to-end MLOps demo: DVC + Optuna + MLflow + Docker + drift monitoring")

if not CHAMPION_PATH.exists():
    st.error("No trained model found. Run `dvc repro` first.")
    st.stop()

model, schema = load_model(), load_schema()
tab_infer, tab_lineage, tab_drift = st.tabs(["🧠 Live Inference", "📊 Model Lineage", "🛡️ Data Drift"])

# ----------------------------------------------------------------------------- inference
with tab_infer:
    st.subheader("Describe the work day")
    with st.form("inference_form"):
        cols = st.columns(3)
        values: dict = {}
        for i, (name, s) in enumerate(schema["numeric"].items()):
            label = name.replace("_", " ").title()
            with cols[i % 3]:
                if s["dtype"] == "int":
                    values[name] = st.slider(label, int(s["min"]), int(s["max"]), int(round(s["median"])), step=1)
                else:
                    step = 0.1 if (s["max"] - s["min"]) <= 50 else 1.0
                    values[name] = st.slider(label, float(s["min"]), float(s["max"]), float(round(s["median"], 1)), step=step)
        cat_cols = st.columns(len(schema["categorical"]))
        for col, (name, s) in zip(cat_cols, schema["categorical"].items()):
            with col:
                opts = s["categories"]
                values[name] = st.selectbox(name.replace("_", " ").title(), opts, index=opts.index(s["mode"]))
        submitted = st.form_submit_button("Predict tiredness score", type="primary")

    if submitted:
        X = pd.DataFrame([values])[feature_columns(params)]
        score = float(model.predict(X)[0])
        t = schema["target"]
        score_c = min(max(score, t["min"]), t["max"])
        band = "Low" if score_c < t["p25"] else ("High" if score_c > t["p75"] else "Moderate")
        c1, c2 = st.columns([1, 2])
        c1.metric("Predicted mental tiredness score", f"{score_c:.1f}")
        c2.progress(min(max((score_c - t["min"]) / (t["max"] - t["min"]), 0.0), 1.0),
                    text=f"{band} tiredness (relative to the training population)")
        append_inference_log({**values, "predicted_score": score_c}, params)
        st.caption("Prediction logged for drift monitoring.")

# ----------------------------------------------------------------------------- lineage
with tab_lineage:
    sel, metrics = read_json("model_selection.json"), read_json("metrics.json")
    if sel and metrics:
        m = st.columns(4)
        m[0].metric("Champion", sel["champion"])
        m[1].metric("Test RMSE", metrics["test_rmse"])
        m[2].metric("Test R²", metrics["test_r2"])
        m[3].metric("Latency (ms)", metrics["latency_ms"])
        cmp_path = REPORTS_DIR / "model_comparison.csv"
        if cmp_path.exists():
            st.subheader("Candidate benchmark (5-fold CV on training split)")
            st.dataframe(pd.read_csv(cmp_path), use_container_width=True)
        with st.expander("Selection rationale"):
            st.write(f"1. Overfitting filter: train R² − CV R² < {sel['max_overfit_gap_r2']}")
            st.write(f"2. Finalists within {sel['rmse_tolerance_pct']}% of the best validation RMSE")
            st.write(f"3. Lowest normalised cost with weights {sel['weights']}")
            st.json(sel["rejected"])
    else:
        st.info("Run `dvc repro` to generate model reports.")

# ----------------------------------------------------------------------------- drift
with tab_drift:
    logs = load_inference_log(params)
    st.metric("Production predictions logged", len(logs))
    if st.button("Run drift detection"):
        res = run_drift_check(params)
        if res["status"] == "insufficient_data":
            st.warning(res["message"])
        else:
            (st.error if res["dataset_drift"] else st.success)(
                f"{res['n_drifted']}/{res['n_columns']} columns drifted ({res['drift_share']:.0%})")
            st.dataframe(pd.DataFrame(res["columns"]), use_container_width=True)
    if not logs.empty:
        st.subheader("Latest logged requests")
        st.dataframe(logs.tail(20), use_container_width=True)
