"""Inference logging, drift detection, alerts and champion-selection logic."""
import pandas as pd
import pytest

from src import monitor_drift as md
from src.common import PROCESSED_DIR, REPORTS_DIR, inference_log_columns, load_params
from src.selection import select_champion

P = load_params()


@pytest.fixture(scope="module")
def baseline():
    return pd.read_csv(PROCESSED_DIR / "train.csv")


def test_inference_log_uses_canonical_columns(tmp_path):
    log = tmp_path / "log.csv"
    md.append_inference_log({"sleep_hours": 7.0, "predicted_score": 20.0}, P, path=log)
    md.append_inference_log({"sleep_hours": 6.0, "predicted_score": 25.0}, P, path=log)
    df = pd.read_csv(log)
    assert list(df.columns) == inference_log_columns(P) and len(df) == 2


def test_no_drift_on_healthy_traffic(baseline):
    cur = md.make_sample_traffic(baseline, P, n=400, drift=False, seed=1)
    res = md.compute_drift(baseline, cur, P)
    assert res["status"] == "ok" and res["dataset_drift"] is False


def test_drift_detected_on_shifted_traffic(baseline):
    cur = md.make_sample_traffic(baseline, P, n=400, drift=True, seed=1)
    res = md.compute_drift(baseline, cur, P)
    assert res["dataset_drift"] is True and res["drift_share"] > P["monitoring"]["drift_threshold"]


def test_insufficient_data_gives_no_verdict(baseline):
    res = md.compute_drift(baseline, baseline.head(5), P)
    assert res["status"] == "insufficient_data" and res["dataset_drift"] is False


def test_alert_file_written_then_cleared(baseline):
    drifted = md.compute_drift(baseline, md.make_sample_traffic(baseline, P, 400, True, 2), P)
    md.write_reports(drifted)
    assert (REPORTS_DIR / "drift_alert.md").exists()
    healthy = md.compute_drift(baseline, md.make_sample_traffic(baseline, P, 400, False, 2), P)
    md.write_reports(healthy)
    assert not (REPORTS_DIR / "drift_alert.md").exists()


def test_webhook_skipped_without_url(baseline, monkeypatch):
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    res = md.compute_drift(baseline, md.make_sample_traffic(baseline, P, 400, True, 3), P)
    assert md.send_webhook(res) is False


def _r(name, rmse, gap, size=1.0, t=1.0, lat=1.0):
    return {"model": name, "val_rmse": rmse, "r2_gap": gap, "size_mb": size, "train_time_s": t, "latency_ms": lat}


def test_selection_rejects_overfit_models():
    out = select_champion([_r("A", 8.0, 0.30), _r("B", 9.0, 0.02)], P["selection"])
    assert out["champion"] == "B" and not out["fallback_used"]


def test_selection_prefers_cheaper_model_within_tolerance():
    out = select_champion([_r("Big", 8.00, 0.02, 50, 30, 20), _r("Small", 8.05, 0.02, 0.01, 0.1, 0.5)], P["selection"])
    assert out["champion"] == "Small"


def test_selection_flags_fallback_when_all_overfit():
    out = select_champion([_r("A", 8.0, 0.4), _r("B", 7.0, 0.3)], P["selection"])
    assert out["fallback_used"] and out["champion"] == "B"
