"""Generate a synthetic engineering test-log dataset with KNOWN injected faults.

Real production data rarely comes with ground truth, so faults are injected at known
rates and recorded in data/truth.csv. This lets us measure how well the quality checks
detect them. All findings from this dataset are validation results, not findings about
real-world data.

Outputs
- data/landing/test_log_YYYY-MM-DD.csv : one file per test day, as a test station would drop them
- data/maintenance_events.csv          : second source - calibration / firmware events per line
- data/truth.csv                       : which rows had which fault injected
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from dq import CHECKS


def generate(n: int = 20000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-10-01", periods=30)

    df = pd.DataFrame({
        "test_id": np.arange(1, n + 1),
        "test_date": rng.choice(days, n),
        "line": rng.choice(["L1", "L2", "L3"], n, p=[0.40, 0.35, 0.25]),
        "tester": rng.choice(["T1", "T2", "T3", "T4"], n),
        "part_type": rng.choice(["A", "B", "C"], n),
        "measured_value": rng.normal(3.3, 0.05, n).round(4),   # volts
        "unit": "V",
        "status": rng.choice(["PASS", "FAIL"], n, p=[0.93, 0.07]),
        "duration_s": rng.normal(12, 2, n).clip(1).round(2),
    })
    df = df.sort_values("test_date").reset_index(drop=True)
    truth = pd.DataFrame(0, index=df.index, columns=CHECKS)

    # 1. Missing values, concentrated on tester T3 (12% vs 1.5% elsewhere)
    p = np.where(df.tester == "T3", 0.12, 0.015)
    m = rng.random(n) < p
    df.loc[m, "measured_value"] = np.nan
    truth.loc[m, "missing"] = 1

    # 2. Scale (unit) error: line L2 from 20 Oct onward (after a firmware update),
    #    25% of rows reported x1000 (mV logged as V)
    m = (df.line == "L2") & (df.test_date >= "2026-10-20") & (rng.random(n) < 0.25) & df.measured_value.notna()
    df.loc[m, "measured_value"] *= 1000
    truth.loc[m, "scale_error"] = 1

    # 3. Random outliers (0.4%)
    m = (rng.random(n) < 0.004) & df.measured_value.notna() & (truth.scale_error == 0)
    df.loc[m, "measured_value"] = (3.3 + rng.choice([-1, 1], m.sum()) * rng.uniform(0.6, 1.5, m.sum())).round(4)
    truth.loc[m, "outlier"] = 1

    # 4. Invalid status labels (1%)
    m = rng.random(n) < 0.01
    df.loc[m, "status"] = rng.choice(["P", "Fail ", "pass", "N/A"], m.sum())
    truth.loc[m, "invalid_status"] = 1

    # 5. Duplicate rows (2%), appended as exact copies
    dup = df.sample(frac=0.02, random_state=1)
    dup_truth = truth.loc[dup.index].copy()   # a copy inherits any fault its original had
    dup_truth["duplicate"] = 1
    df = pd.concat([df, dup]).reset_index(drop=True)
    truth = pd.concat([truth, dup_truth]).reset_index(drop=True)

    # shuffle, then assign row_id (the order records arrived in)
    order = rng.permutation(len(df))
    df, truth = df.iloc[order].reset_index(drop=True), truth.iloc[order].reset_index(drop=True)
    df.insert(0, "row_id", np.arange(1, len(df) + 1))
    truth.insert(0, "row_id", df.row_id)
    # the redundant record of each injected pair is whichever copy appears second
    truth["duplicate"] = df.duplicated(subset=["test_id"], keep="first").astype(int)
    return df, truth


def maintenance_events() -> pd.DataFrame:
    """Second data source: maintenance log. The L2 firmware update is the planted root cause."""
    rows = [
        ("2026-10-03", "L1", "calibration", "Routine sensor calibration"),
        ("2026-10-06", "L2", "calibration", "Routine sensor calibration"),
        ("2026-10-08", "L3", "calibration", "Routine sensor calibration"),
        ("2026-10-13", "L2", "calibration", "Routine sensor calibration"),
        ("2026-10-15", "L1", "calibration", "Routine sensor calibration"),
        ("2026-10-17", "L3", "fixture_change", "Replaced worn test fixture"),
        ("2026-10-20", "L2", "firmware_update", "Test station firmware v2.3 deployed"),
        ("2026-10-24", "L1", "calibration", "Routine sensor calibration"),
        ("2026-10-27", "L2", "calibration", "Routine sensor calibration"),
    ]
    return pd.DataFrame(rows, columns=["event_date", "line", "event_type", "description"])


def write(data_dir: str | Path = "data", n: int = 20000, seed: int = 42) -> dict:
    data_dir = Path(data_dir)
    landing = data_dir / "landing"
    if landing.exists():
        shutil.rmtree(landing)
    landing.mkdir(parents=True)

    df, truth = generate(n, seed)
    df["test_date"] = pd.to_datetime(df.test_date).dt.strftime("%Y-%m-%d")
    for day, part in df.groupby("test_date"):
        part.sort_values("row_id").to_csv(landing / f"test_log_{day}.csv", index=False)
    truth.to_csv(data_dir / "truth.csv", index=False)
    maintenance_events().to_csv(data_dir / "maintenance_events.csv", index=False)
    return {"rows": len(df), "files": df.test_date.nunique(),
            "injected": {c: int(truth[c].sum()) for c in CHECKS}}
