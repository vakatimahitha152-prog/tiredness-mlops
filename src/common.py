"""Shared helpers: paths, params, schema and the sklearn Pipeline used everywhere."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:          # lets `python src/x.py` and `import src.x` both work
    sys.path.insert(0, str(ROOT))

PARAMS_PATH = ROOT / "params.yaml"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
MONITORING_DIR = ROOT / "data" / "monitoring"
INFERENCE_LOG = MONITORING_DIR / "inference_logs.csv"
CHAMPION_PATH = MODELS_DIR / "model.pkl"


def load_params(path=None) -> dict:
    with open(path or PARAMS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(relative: str | Path) -> Path:
    return ROOT / relative


def feature_columns(params: dict) -> list[str]:
    return list(params["data"]["numeric_features"]) + list(params["data"]["categorical_features"])


def inference_log_columns(params: dict) -> list[str]:
    """Canonical schema of the production inference log."""
    return ["timestamp"] + feature_columns(params) + ["predicted_score"]


def rmse(y_true, y_pred) -> float:
    from sklearn.metrics import mean_squared_error
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def build_preprocessor(params: dict):
    """Imputation + scaling + one-hot. Fitted INSIDE the Pipeline -> no train/test leakage."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num, params["data"]["numeric_features"]),
        ("cat", cat, params["data"]["categorical_features"]),
    ])


def build_pipeline(estimator, params: dict):
    from sklearn.pipeline import Pipeline
    return Pipeline([("prep", build_preprocessor(params)), ("model", estimator)])
