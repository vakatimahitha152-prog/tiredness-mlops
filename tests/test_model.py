"""Champion model loading, inference, determinism and metrics contract."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src.common import CHAMPION_PATH, PROCESSED_DIR, REPORTS_DIR, feature_columns, load_params

P = load_params()


@pytest.fixture(scope="module")
def model():
    return joblib.load(CHAMPION_PATH)


@pytest.fixture(scope="module")
def X():
    return pd.read_csv(PROCESSED_DIR / "X_test.csv")


def test_model_is_pipeline_with_preprocessing(model):
    assert list(model.named_steps) == ["prep", "model"]


def test_single_prediction_is_finite_and_plausible(model, X):
    pred = model.predict(X.iloc[[0]])
    assert pred.shape == (1,) and np.isfinite(pred).all()
    assert -20 < pred[0] < 120


def test_batch_prediction_shape(model, X):
    assert model.predict(X.head(50)).shape == (50,)


def test_predictions_are_deterministic(model, X):
    np.testing.assert_allclose(model.predict(X.head(20)), model.predict(X.head(20)))


def test_unseen_category_does_not_crash(model, X):
    row = X.iloc[[0]].copy()
    row["work_type"] = "Astronaut"
    assert np.isfinite(model.predict(row)).all()


def test_missing_value_is_imputed(model, X):
    row = X.iloc[[0]].copy()
    row["sleep_hours"] = np.nan
    assert np.isfinite(model.predict(row)).all()


def test_metrics_contract():
    with open(REPORTS_DIR / "metrics.json") as f:
        m = json.load(f)
    for key in ["test_rmse", "test_mae", "test_r2", "overfit_gap_r2", "champion", "fallback_used"]:
        assert key in m
    assert m["test_rmse"] > 0


def test_model_beats_mean_baseline():
    with open(REPORTS_DIR / "metrics.json") as f:
        m = json.load(f)
    with open(REPORTS_DIR / "evaluation_details.json") as f:
        d = json.load(f)
    assert m["test_rmse"] < d["baseline_rmse_predict_mean"]
