"""Inference logging, statistical drift detection (KS + chi-square) and alert dispatch.

CLI
  python src/monitor_drift.py --generate-sample-data   # healthy traffic -> expect no drift
  python src/monitor_drift.py --simulate-drift         # shifted traffic  -> expect alert
  python src/monitor_drift.py                          # analyse real logs in data/monitoring/
"""
from __future__ import annotations

import argparse
import html
import json
import os
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.common import (CHAMPION_PATH, INFERENCE_LOG, MONITORING_DIR, PROCESSED_DIR, REPORTS_DIR,
                        feature_columns, inference_log_columns, load_params)


# --------------------------------------------------------------------------- logging
def append_inference_log(record: dict, params: dict | None = None, path=None) -> None:
    """Append ONE prediction using the canonical column order (called by app.py)."""
    params = params or load_params()
    path = path or INFERENCE_LOG
    cols = inference_log_columns(params)
    row = {c: record.get(c) for c in cols}
    row["timestamp"] = row["timestamp"] or datetime.now(timezone.utc).isoformat(timespec="seconds")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=cols).to_csv(path, mode="a", header=not path.exists(), index=False)


def load_inference_log(params: dict | None = None, path=None) -> pd.DataFrame:
    path = path or INFERENCE_LOG
    if not path.exists():
        return pd.DataFrame(columns=inference_log_columns(params or load_params()))
    return pd.read_csv(path)


# --------------------------------------------------------------------------- drift maths
def compute_drift(baseline: pd.DataFrame, current: pd.DataFrame, params: dict) -> dict:
    m = params["monitoring"]
    alpha, threshold = m["alpha"], m["drift_threshold"]
    num, cat = params["data"]["numeric_features"], params["data"]["categorical_features"]

    base = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_baseline": int(len(baseline)), "n_current": int(len(current)),
            "alpha": alpha, "threshold": threshold}
    if len(current) < m["min_rows"]:
        return {**base, "status": "insufficient_data", "dataset_drift": False, "drift_share": 0.0,
                "n_drifted": 0, "n_columns": len(num) + len(cat), "columns": [],
                "message": f"Need at least {m['min_rows']} production rows, have {len(current)}."}

    cols = []
    for c in num:
        b, cu = baseline[c].dropna(), current[c].dropna()
        stat, p = ks_2samp(b, cu)
        cols.append({"feature": c, "type": "numeric", "test": "KS", "statistic": float(stat),
                     "p_value": float(p), "drifted": bool(p < alpha),
                     "baseline_mean": float(b.mean()), "current_mean": float(cu.mean())})
    for c in cat:
        levels = sorted(set(baseline[c].dropna().unique()) | set(current[c].dropna().unique()))
        bc = baseline[c].value_counts().reindex(levels, fill_value=0).to_numpy()
        cc = current[c].value_counts().reindex(levels, fill_value=0).to_numpy()
        table = np.vstack([bc, cc])
        table = table[:, table.sum(axis=0) > 0]
        if table.shape[1] < 2:
            chi2, p = 0.0, 1.0
        else:
            chi2, p, _, _ = chi2_contingency(table)
        top_b = levels[int(np.argmax(bc))]
        top_c = levels[int(np.argmax(cc))]
        cols.append({"feature": c, "type": "categorical", "test": "Chi-square", "statistic": float(chi2),
                     "p_value": float(p), "drifted": bool(p < alpha),
                     "baseline_mean": f"mode={top_b}", "current_mean": f"mode={top_c}"})

    n_drift = sum(c["drifted"] for c in cols)
    share = n_drift / len(cols)
    return {**base, "status": "ok", "columns": cols, "n_columns": len(cols), "n_drifted": n_drift,
            "drift_share": round(share, 4), "dataset_drift": bool(share > threshold)}


# --------------------------------------------------------------------------- reports + alerts
def render_html(result: dict) -> str:
    rows = ""
    for c in result["columns"]:
        color = "#fde2e2" if c["drifted"] else "#e7f6ec"
        bm = c["baseline_mean"] if isinstance(c["baseline_mean"], str) else f"{c['baseline_mean']:.2f}"
        cm = c["current_mean"] if isinstance(c["current_mean"], str) else f"{c['current_mean']:.2f}"
        rows += (f"<tr style='background:{color}'><td>{html.escape(c['feature'])}</td><td>{c['type']}</td>"
                 f"<td>{c['test']}</td><td>{c['statistic']:.4f}</td><td>{c['p_value']:.4g}</td>"
                 f"<td>{html.escape(bm)}</td><td>{html.escape(cm)}</td>"
                 f"<td>{'DRIFT' if c['drifted'] else 'ok'}</td></tr>")
    verdict = "DRIFT DETECTED" if result["dataset_drift"] else "Distribution healthy"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Data Drift Report</title>
<style>body{{font-family:Arial,sans-serif;margin:2rem}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #ccc;padding:6px 10px;text-align:left}}th{{background:#f3f3f3}}</style></head><body>
<h1>Data Drift Report</h1>
<p><b>{verdict}</b> &mdash; {result['n_drifted']}/{result['n_columns']} columns drifted
({result['drift_share']:.0%}; alert threshold {result['threshold']:.0%}, alpha={result['alpha']})</p>
<p>Baseline rows: {result['n_baseline']} | Production rows: {result['n_current']} | Generated: {result['generated_at']}</p>
<table><tr><th>Feature</th><th>Type</th><th>Test</th><th>Statistic</th><th>p-value</th>
<th>Baseline</th><th>Current</th><th>Verdict</th></tr>{rows}</table></body></html>"""


def render_alert_md(result: dict) -> str:
    drifted = [c for c in result["columns"] if c["drifted"]]
    lines = [f"## Data drift alert", "",
             f"**{result['n_drifted']} of {result['n_columns']} columns drifted "
             f"({result['drift_share']:.0%})**, above the {result['threshold']:.0%} threshold.", "",
             f"- Production rows analysed: {result['n_current']}",
             f"- Baseline rows (training split): {result['n_baseline']}",
             f"- Significance level: {result['alpha']}", "",
             "| Feature | Test | Statistic | p-value | Baseline | Current |", "|---|---|---|---|---|---|"]
    for c in sorted(drifted, key=lambda c: c["p_value"]):
        bm = c["baseline_mean"] if isinstance(c["baseline_mean"], str) else f"{c['baseline_mean']:.2f}"
        cm = c["current_mean"] if isinstance(c["current_mean"], str) else f"{c['current_mean']:.2f}"
        lines.append(f"| {c['feature']} | {c['test']} | {c['statistic']:.4f} | {c['p_value']:.3g} | {bm} | {cm} |")
    lines += ["", "**Recommended action:** retrain on fresh data (`dvc repro`) and re-validate the quality gate."]
    return "\n".join(lines) + "\n"


def write_reports(result: dict) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / "drift_report.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(REPORTS_DIR / "drift_report.html", "w", encoding="utf-8") as f:
        f.write(render_html(result) if result["columns"] else "<p>" + result.get("message", "") + "</p>")
    alert = REPORTS_DIR / "drift_alert.md"
    if result["dataset_drift"]:
        alert.write_text(render_alert_md(result), encoding="utf-8")
    elif alert.exists():
        alert.unlink()                       # never leave a stale alert behind


def send_webhook(result: dict, url: str | None = None) -> bool:
    url = url or os.environ.get("ALERT_WEBHOOK_URL")
    if not url or not result["dataset_drift"]:
        return False
    text = (f":rotating_light: Data drift: {result['n_drifted']}/{result['n_columns']} columns drifted "
            f"({result['drift_share']:.0%}) - retraining triggered.")
    body = json.dumps({"text": text, "content": text}).encode()      # Slack uses "text", Discord "content"
    try:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=10)
        return True
    except Exception as exc:                                         # alerting must never crash the job
        print(f"[monitor] webhook failed: {exc}")
        return False


# --------------------------------------------------------------------------- sample traffic
def make_sample_traffic(baseline: pd.DataFrame, params: dict, n: int = 300, drift: bool = False,
                        seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    num, cat = params["data"]["numeric_features"], params["data"]["categorical_features"]
    df = baseline[feature_columns(params)].sample(n=n, replace=True, random_state=seed).reset_index(drop=True)
    for c in num:                                                       # small jitter, same distribution
        df[c] = df[c] + rng.normal(0, 0.02 * baseline[c].std(), n)
    if drift:                                                           # tired, overloaded, noisy workers
        shifts = {"sleep_hours": -1.8, "deep_sleep_pct": -5, "screen_time_min": 150, "workload_score": 2.0,
                  "noise_level_db": 14, "task_complexity_avg": 1.5, "hydration_l": -0.8, "break_frequency": -2}
        for c, s in shifts.items():
            if c in df:
                df[c] = df[c] + s
        df["work_environment"] = rng.choice(["Noisy", "Moderate Noise", "Quiet"], size=n, p=[0.7, 0.2, 0.1])
        df["mood"] = rng.choice(["Low", "Neutral", "Happy"], size=n, p=[0.6, 0.3, 0.1])
    for c in num:                                                       # keep values physically sane
        lo, hi = baseline[c].min(), baseline[c].max()
        pad = (hi - lo) * (0.5 if drift else 0.0)
        df[c] = df[c].clip(max(0, lo - pad) if lo >= 0 else lo - pad, hi + pad)
    for c in ["number_of_decisions_made", "context_switch_count", "notifications_received", "break_frequency"]:
        if c in df:
            df[c] = df[c].round().astype(int)
    df["predicted_score"] = np.nan
    if CHAMPION_PATH.exists():
        import joblib
        df["predicted_score"] = joblib.load(CHAMPION_PATH).predict(df[feature_columns(params)])
    ts = pd.date_range(end=pd.Timestamp.now(tz="UTC"), periods=n, freq="min")
    df.insert(0, "timestamp", ts.strftime("%Y-%m-%dT%H:%M:%S"))
    return df[inference_log_columns(params)]


def run_drift_check(params: dict | None = None, current: pd.DataFrame | None = None) -> dict:
    params = params or load_params()
    baseline = pd.read_csv(PROCESSED_DIR / "train.csv")
    current = load_inference_log(params) if current is None else current
    result = compute_drift(baseline, current, params)
    write_reports(result)
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generate-sample-data", action="store_true", help="write healthy sample traffic to the log")
    ap.add_argument("--simulate-drift", action="store_true", help="write shifted traffic to the log")
    ap.add_argument("--n-samples", type=int, default=None)
    args = ap.parse_args()

    params = load_params()
    n = args.n_samples or params["monitoring"]["sample_rows"]
    if args.generate_sample_data or args.simulate_drift:
        baseline = pd.read_csv(PROCESSED_DIR / "train.csv")
        sample = make_sample_traffic(baseline, params, n=n, drift=args.simulate_drift, seed=7)
        MONITORING_DIR.mkdir(parents=True, exist_ok=True)
        sample.to_csv(INFERENCE_LOG, index=False)                      # overwrite log with the simulated window
        print(f"[monitor] Wrote {len(sample)} {'DRIFTED' if args.simulate_drift else 'healthy'} rows -> {INFERENCE_LOG}")

    result = run_drift_check(params)
    print(f"[monitor] status={result['status']} drifted={result['n_drifted']}/{result['n_columns']} "
          f"share={result['drift_share']:.0%} dataset_drift={result['dataset_drift']}")
    if result["dataset_drift"]:
        send_webhook(result)

    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as f:
            f.write(f"drift_detected={'true' if result['dataset_drift'] else 'false'}\n")
            f.write(f"drift_share={result['drift_share']}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
