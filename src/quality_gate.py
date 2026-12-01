"""CI quality gate - exits 1 if the freshly trained champion is not good enough to ship."""
from __future__ import annotations

import json
import sys

from src.common import REPORTS_DIR, load_params


def main() -> int:
    qg = load_params()["quality_gate"]
    with open(REPORTS_DIR / "metrics.json", encoding="utf-8") as f:
        m = json.load(f)

    checks = [
        (f"test R2 {m['test_r2']:.3f} >= {qg['min_test_r2']}", m["test_r2"] >= qg["min_test_r2"]),
        (f"overfit gap {m['overfit_gap_r2']:.3f} < {qg['max_gap_r2']}", m["overfit_gap_r2"] < qg["max_gap_r2"]),
        ("no fallback selection used", not m["fallback_used"]),
    ]
    ok = True
    for label, passed in checks:
        print(("PASS  " if passed else "FAIL  ") + label)
        ok &= passed
    print(f"Champion: {m['champion']} | test RMSE={m['test_rmse']} MAE={m['test_mae']} R2={m['test_r2']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
