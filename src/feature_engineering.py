"""Stage 3 - separate X / y, quarantine the test set and export a feature schema.

Scaling / encoding is deliberately NOT done here: it lives in the sklearn Pipeline so it is
fitted on training folds only (leakage-free) and ships inside models/model.pkl.
"""
from __future__ import annotations

import json

import pandas as pd

from src.common import PROCESSED_DIR, feature_columns, load_params


def build_schema(train: pd.DataFrame, params: dict) -> dict:
    d = params["data"]
    schema = {"numeric": {}, "categorical": {}, "target": {}}
    for c in d["numeric_features"]:
        s = train[c]
        is_int = bool((s.dropna() % 1 == 0).all())
        schema["numeric"][c] = {
            "min": float(s.min()), "max": float(s.max()),
            "median": float(s.median()), "mean": float(s.mean()),
            "dtype": "int" if is_int else "float",
        }
    for c in d["categorical_features"]:
        counts = train[c].value_counts()
        schema["categorical"][c] = {"categories": sorted(counts.index.tolist()), "mode": str(counts.idxmax())}
    t = train[d["target"]]
    schema["target"] = {
        "name": d["target"], "min": float(t.min()), "max": float(t.max()),
        "mean": float(t.mean()), "p25": float(t.quantile(0.25)), "p75": float(t.quantile(0.75)),
    }
    return schema


def main(params_path=None):
    params = load_params(params_path)
    target = params["data"]["target"]
    cols = feature_columns(params)

    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")

    train[cols].to_csv(PROCESSED_DIR / "X_train.csv", index=False)
    train[[target]].rename(columns={target: "target"}).to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    test[cols].to_csv(PROCESSED_DIR / "X_test.csv", index=False)
    test[[target]].rename(columns={target: "target"}).to_csv(PROCESSED_DIR / "y_test.csv", index=False)

    with open(PROCESSED_DIR / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(build_schema(train, params), f, indent=2)
    print(f"[features] {len(cols)} features | X_train={train.shape} | X_test(quarantined)={test.shape}")


if __name__ == "__main__":
    main()
