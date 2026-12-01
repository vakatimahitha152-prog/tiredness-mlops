"""Multi-criteria champion selection (pure functions - no heavy deps, easy to unit-test)."""
from __future__ import annotations


def _minmax(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    return [0.0 if hi == lo else (v - lo) / (hi - lo) for v in values]


def select_champion(results: list[dict], sel: dict) -> dict:
    """results: one dict per model with val_rmse, r2_gap, size_mb, train_time_s, latency_ms.

    Rules
      1. Hard overfitting filter:  r2_gap < max_overfit_gap_r2
      2. Accuracy tolerance:       finalists are within rmse_tolerance_pct of the best val RMSE
      3. Normalised cost:          w_size*size + w_time*train_time + w_latency*latency  (lowest wins)
    """
    if not results:
        raise ValueError("No model results to select from")
    max_gap = sel["max_overfit_gap_r2"]
    tol = sel["rmse_tolerance_pct"] / 100.0
    w = sel["weights"]

    eligible = [r for r in results if r["r2_gap"] < max_gap]
    rejected = [{"model": r["model"], "reason": f"overfit gap {r['r2_gap']:.3f} >= {max_gap}"}
                for r in results if r["r2_gap"] >= max_gap]
    fallback = False
    if not eligible:                       # nothing passes the filter -> least-overfit model, flagged
        fallback = True
        eligible = [min(results, key=lambda r: r["r2_gap"])]

    best_rmse = min(r["val_rmse"] for r in eligible)
    finalists = [dict(r) for r in eligible if r["val_rmse"] <= best_rmse * (1 + tol)]

    size_n = _minmax([r["size_mb"] for r in finalists])
    time_n = _minmax([r["train_time_s"] for r in finalists])
    lat_n = _minmax([r["latency_ms"] for r in finalists])
    for r, s, t, l in zip(finalists, size_n, time_n, lat_n):
        r["cost"] = round(w["size"] * s + w["train_time"] * t + w["latency"] * l, 4)

    finalists.sort(key=lambda r: (r["cost"], r["val_rmse"]))
    champion = finalists[0]
    return {
        "champion": champion["model"],
        "fallback_used": fallback,
        "best_val_rmse_among_eligible": best_rmse,
        "rmse_tolerance_pct": sel["rmse_tolerance_pct"],
        "max_overfit_gap_r2": max_gap,
        "weights": w,
        "finalists": finalists,
        "rejected": rejected,
        "champion_metrics": champion,
    }
