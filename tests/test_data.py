"""Data validation, schema and split checks (run after `dvc repro`)."""
import json

import pandas as pd
import pytest

from src.common import PROCESSED_DIR, feature_columns, load_params, resolve

P = load_params()
TARGET = P["data"]["target"]


def test_raw_schema_has_all_columns():
    raw = pd.read_csv(resolve(P["data"]["raw_path"]), nrows=5)
    assert set(feature_columns(P) + [TARGET]) <= set(raw.columns)


def test_ingested_data_clean():
    df = pd.read_csv(resolve(P["data"]["ingested_path"]))
    assert df[TARGET].notna().all()
    assert df[P["data"]["numeric_features"]].dtypes.apply(pd.api.types.is_numeric_dtype).all()
    assert df[TARGET].between(0, 100).all()


def test_split_sizes_and_no_row_overlap():
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")
    ratio = len(test) / (len(train) + len(test))
    assert abs(ratio - P["split"]["test_size"]) < 0.01
    merged = pd.concat([train, test])
    assert len(merged) == len(merged.drop_duplicates())      # no leakage of identical rows


def test_features_never_contain_target():
    X = pd.read_csv(PROCESSED_DIR / "X_train.csv")
    assert TARGET not in X.columns and list(X.columns) == feature_columns(P)


def test_feature_schema_complete():
    with open(PROCESSED_DIR / "feature_schema.json") as f:
        schema = json.load(f)
    assert set(schema["numeric"]) == set(P["data"]["numeric_features"])
    assert set(schema["categorical"]) == set(P["data"]["categorical_features"])
    assert schema["target"]["p25"] < schema["target"]["p75"]
