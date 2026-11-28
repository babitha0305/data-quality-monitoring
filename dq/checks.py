"""Row-level data quality checks (accuracy against ground truth is measured in dq.evaluate)."""
from __future__ import annotations

import pandas as pd

from dq import CHECKS
from dq.config import get_logger, write_table


def run_checks(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Return a 0/1 flag per check for each row. `df` must be in arrival (row_id) order."""
    c = cfg["checks"]
    value = pd.to_numeric(df.measured_value, errors="coerce")
    f = pd.DataFrame(index=df.index)
    f["missing"] = value.isna()
    f["duplicate"] = df.duplicated(subset=["test_id"], keep="first")
    f["invalid_status"] = ~df.status.isin(c["valid_status"])
    f["scale_error"] = value > c["scale_error_threshold"]
    ok = value.where(~f.scale_error)
    med = ok.median()
    mad = (ok - med).abs().median() * 1.4826            # robust estimate of spread
    f["outlier"] = (((ok - med).abs() / mad) > c["outlier_robust_z"]) & ~f.scale_error if mad > 0 else False
    return f[CHECKS].astype(int)


def build_row_flags(con, raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    flags = run_checks(raw, cfg)
    out = pd.concat([raw[["row_id", "test_id", "test_date", "line", "tester", "part_type"]], flags], axis=1)
    out["any_fail"] = (flags.sum(axis=1) > 0).astype(int)
    write_table(con, "row_flags", out)
    get_logger().info("checks: %d rows | %d failing at least one check (%.1f%%)",
                      len(out), out.any_fail.sum(), 100 * out.any_fail.mean())
    return out
