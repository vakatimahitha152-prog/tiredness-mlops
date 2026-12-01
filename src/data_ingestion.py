"""Stage 1 - ingest the raw CSV, validate the schema and write a clean copy."""
from __future__ import annotations

import pandas as pd

from src.common import load_params, resolve


def main(params_path=None) -> pd.DataFrame:
    params = load_params(params_path)
    d = params["data"]
    num, cat, target = d["numeric_features"], d["categorical_features"], d["target"]

    df = pd.read_csv(resolve(d["raw_path"]))
    expected = num + cat + [target]

    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Raw data is missing required columns: {missing}")
    extra = [c for c in df.columns if c not in expected]
    if extra:
        print(f"[ingestion] Dropping unused columns: {extra}")
    df = df[expected].copy()

    for c in num + [target]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in cat:
        df[c] = df[c].astype("string").str.strip()

    before = len(df)
    df = df.dropna(subset=[target]).reset_index(drop=True)
    print(f"[ingestion] Rows: {before} -> {len(df)} (dropped {before - len(df)} with missing target)")
    print(f"[ingestion] Feature nulls (imputed later inside the Pipeline): {int(df[num + cat].isna().sum().sum())}")

    out = resolve(d["ingested_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"[ingestion] Wrote {out}")
    return df


if __name__ == "__main__":
    main()
