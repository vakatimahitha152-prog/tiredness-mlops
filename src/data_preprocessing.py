"""Stage 2 - de-duplicate and make a stratified train/test split (stratified on target deciles)."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.common import PROCESSED_DIR, load_params, resolve


def main(params_path=None):
    params = load_params(params_path)
    target = params["data"]["target"]
    s = params["split"]

    df = pd.read_csv(resolve(params["data"]["ingested_path"]))
    n0 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"[preprocess] Removed {n0 - len(df)} duplicate rows")

    bins = pd.qcut(df[target], q=s["target_bins"], labels=False, duplicates="drop")
    train, test = train_test_split(
        df, test_size=s["test_size"], random_state=s["random_state"], stratify=bins, shuffle=True
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
    print(f"[preprocess] train={len(train)}  test={len(test)}")
    return train, test


if __name__ == "__main__":
    main()
