"""Data contract and row-level data quality checks for CI run records."""
from __future__ import annotations

import pandas as pd

from dq.ci import CI_CHECKS, KNOWN_CONCLUSIONS
from dq.ci.fetch import COLUMNS, JOB_COLUMNS
from dq.config import get_logger, project_group, write_table

EXPLANATIONS = {
    "duplicate_in_fetch": "same run returned twice in one download (pages shift while new runs arrive)",
    "missing_conclusion": "run marked completed but has no pass/fail conclusion",
    "unknown_conclusion": "conclusion value not in GitHub's documented list",
    "stuck_run": "run still queued / in progress long after it was created",
    "invalid_duration": "duration <= 0 or above the limit: `updated_at` changes when a run is re-run or its "
                        "logs are deleted, so it is not a reliable end time",
}


def validate_ci(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Structural contract for a CI landing file (empty list = OK)."""
    if df.empty:
        return ["file has no rows"]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [f"missing required columns: {missing}"]
    errors = []
    if pd.to_numeric(df.run_id, errors="coerce").isna().any():
        errors.append("run_id contains non-numeric values")
    if pd.to_datetime(df.created_at, utc=True, errors="coerce").isna().any():
        errors.append("created_at contains values that are not timestamps")
    unknown = sorted(set(df.repo.dropna()) - set(cfg["ci"]["repos"]))
    if unknown:
        errors.append(f"repo not in config: {unknown}")
    if df.workflow.isna().mean() > 0.25:
        errors.append("more than 25% of runs have no workflow name")
    return errors


def validate_jobs(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Contract for a step-level (jobs) landing file."""
    if df.empty:
        return ["file has no rows"]
    missing = [c for c in JOB_COLUMNS if c not in df.columns]
    if missing:
        return [f"missing required columns: {missing}"]
    if pd.to_numeric(df.run_id, errors="coerce").isna().any():
        return ["run_id contains non-numeric values"]
    return []


def run_ci_checks(raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    c = cfg["ci"]["checks"]
    created = pd.to_datetime(raw.created_at, utc=True, errors="coerce")
    fetched = pd.to_datetime(raw.fetched_at, utc=True, errors="coerce")
    completed = raw.status.eq("completed")
    f = pd.DataFrame(index=raw.index)
    f["duplicate_in_fetch"] = raw.duplicated(subset=["source_file", "run_id"], keep="first")
    f["missing_conclusion"] = completed & raw.conclusion.isna()
    f["unknown_conclusion"] = raw.conclusion.notna() & ~raw.conclusion.isin(KNOWN_CONCLUSIONS)
    f["stuck_run"] = ~completed & ((fetched - created).dt.total_seconds() / 3600 > c["stuck_after_hours"])
    dur = pd.to_numeric(raw.duration_min, errors="coerce")
    f["invalid_duration"] = completed & (dur.isna() | (dur <= 0) | (dur > c["max_duration_min"]))
    return f[CI_CHECKS].astype(int)


def build_ci_flags(con, raw: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    flags = run_ci_checks(raw, cfg)
    out = pd.concat([raw, flags], axis=1)
    out["any_issue"] = (flags.sum(axis=1) > 0).astype(int)
    out["project_group"] = out.repo.map(lambda r: project_group(cfg, r))
    write_table(con, "ci_run_flags", out)

    summary = pd.DataFrame([dict(check=k, flagged=int(flags[k].sum()),
                                 flagged_pct=round(100 * flags[k].mean(), 2), meaning=EXPLANATIONS[k])
                            for k in CI_CHECKS])
    write_table(con, "ci_check_summary", summary)
    get_logger().info("ci checks: %d records | %d with a data quality issue (%.1f%%) | %s", len(out),
                      out.any_issue.sum(), 100 * out.any_issue.mean(),
                      ", ".join(f"{r.check}={r.flagged}" for r in summary.itertuples() if r.flagged))
    return out
