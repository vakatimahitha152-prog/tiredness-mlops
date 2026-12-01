"""Stage 5 - evaluate the champion ONCE on the quarantined test set."""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from src.common import CHAMPION_PATH, PROCESSED_DIR, REPORTS_DIR, load_params, rmse


def main(params_path=None):
    load_params(params_path)
    model = joblib.load(CHAMPION_PATH)
    X = pd.read_csv(PROCESSED_DIR / "X_test.csv")
    y = pd.read_csv(PROCESSED_DIR / "y_test.csv")["target"]
    with open(REPORTS_DIR / "model_selection.json", encoding="utf-8") as f:
        sel = json.load(f)
    cm = sel["champion_metrics"]

    pred = model.predict(X)
    test_r2 = float(r2_score(y, pred))
    metrics = {
        "champion": sel["champion"],
        "test_rmse": round(rmse(y, pred), 4),
        "test_mae": round(float(mean_absolute_error(y, pred)), 4),
        "test_r2": round(test_r2, 4),
        "cv_val_rmse": round(cm["val_rmse"], 4),
        "cv_val_r2": round(cm["val_r2"], 4),
        "overfit_gap_r2": round(cm["r2_gap"], 4),
        "latency_ms": round(cm["latency_ms"], 3),
        "model_size_mb": round(cm["size_mb"], 4),
        "fallback_used": bool(sel["fallback_used"]),
        "n_test": int(len(y)),
    }

    resid = y.to_numpy() - pred
    bands = pd.qcut(y, q=4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
    per_band = {str(b): {"rmse": round(rmse(y[bands == b], pred[bands == b]), 4), "n": int((bands == b).sum())}
                for b in bands.cat.categories}
    details = {
        "residuals": {"mean": round(float(resid.mean()), 4), "std": round(float(resid.std()), 4),
                      "p5": round(float(np.percentile(resid, 5)), 4), "p95": round(float(np.percentile(resid, 95)), 4)},
        "rmse_by_target_quartile": per_band,
        "baseline_rmse_predict_mean": round(rmse(y, np.full(len(y), y.mean())), 4),
    }

    with open(REPORTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(REPORTS_DIR / "evaluation_details.json", "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2)
    print("[evaluation]", json.dumps(metrics))


if __name__ == "__main__":
    main()
