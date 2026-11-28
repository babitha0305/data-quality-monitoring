"""Data contract (schema) validation for incoming files.

These are *structural* rules: if a file breaks them the feed itself is broken, so the
file is rejected (quarantined) instead of loaded. Row-level problems such as a missing
measurement or a bad status label are *data quality* issues, handled by dq.checks.
"""
from __future__ import annotations

import pandas as pd


def validate_frame(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Return a list of contract violations (empty list = file is OK)."""
    s = cfg["schema"]
    errors: list[str] = []

    if df.empty:
        return ["file has no rows"]
    missing_cols = [c for c in s["required_columns"] if c not in df.columns]
    if missing_cols:
        return [f"missing required columns: {missing_cols}"]

    if pd.to_datetime(df.test_date, format="%Y-%m-%d", errors="coerce").isna().any():
        errors.append("test_date contains values that are not valid dates")
    values = pd.to_numeric(df.measured_value, errors="coerce")
    if (values.isna() & df.measured_value.notna()).any():
        errors.append("measured_value contains non-numeric text")
    if df.row_id.duplicated().any():
        errors.append("row_id is not unique")

    for col, allowed in [("line", s["allowed_lines"]), ("tester", s["allowed_testers"]), ("unit", s["allowed_units"])]:
        unknown = sorted(set(df[col].dropna().astype(str)) - set(allowed))
        if unknown:
            errors.append(f"{col} has unknown values {unknown}")

    for col in s["required_columns"]:
        frac = df[col].isna().mean()
        if frac > s["max_null_fraction"]:
            errors.append(f"{col} is {frac:.0%} empty (limit {s['max_null_fraction']:.0%})")
    return errors
