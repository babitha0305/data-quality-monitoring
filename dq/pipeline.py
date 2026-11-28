"""Pipeline orchestration.

Each step reads its inputs from and writes its outputs to the SQLite warehouse, so the
steps can run in one process (CLI / CI) or as separate Airflow tasks.
"""
from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from dq import alerts, analysis, checks, evaluate, ingest, insights, ml, report, spc
from dq.config import connect, get_logger, read_table

EXPORT_TABLES = [
    "daily_quality", "quality_results", "pareto", "root_cause_segments", "event_impact", "detection_validation",
    "spc_pchart", "sigma_level", "process_capability", "anomalies", "risk_scores", "risk_model_comparison",
    "model_evaluation", "spc_evaluation", "insights", "pipeline_runs",
]
COUNT_COLUMNS = {"tp", "fp", "fn", "tn", "injected", "detected", "false_positives", "missed", "n", "positives",
                 "days", "fault_days", "detection_delay_days"}


def _row_flags(con) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM row_flags ORDER BY row_id", con)


# ---- steps (also used as Airflow tasks) -------------------------------------------------
def step_ingest(cfg, full_refresh=False) -> dict:
    with connect(cfg) as con:
        return ingest.ingest(con, cfg, full_refresh)


def step_checks(cfg) -> dict:
    with connect(cfg) as con:
        flags = checks.build_row_flags(con, ingest.load_raw(con), cfg)
        return {"rows": len(flags), "failed_rows": int(flags.any_fail.sum())}


def step_analyse(cfg) -> dict:
    with connect(cfg) as con:
        analysis.run_sql(con, cfg)
        return spc.run_spc(con, ingest.load_raw(con), _row_flags(con), cfg)


def step_ml(cfg) -> dict:
    with connect(cfg) as con:
        return ml.run_ml(con, ingest.load_raw(con), _row_flags(con), read_table(con, "maintenance_events"), cfg)


def step_evaluate(cfg) -> dict:
    """Score every detection method against ground truth (skipped when no truth file exists)."""
    with connect(cfg) as con:
        table = evaluate.evaluate(con, _row_flags(con), cfg)
        return {"evaluated": table is not None}


def step_report(cfg, run_info: dict | None = None) -> dict:
    run_info = run_info or {}
    with connect(cfg) as con:
        insights.build_insights(con, cfg)
        alert = alerts.send(alerts.evaluate(con, cfg), cfg)
        path = report.write_report(con, cfg, alert, run_info)
        get_logger().info("report: %s", path)
        return alert


def export_csv(cfg) -> int:
    out = Path(cfg["paths"]["output_dir"])
    n = 0
    with connect(cfg) as con:
        existing = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for t in EXPORT_TABLES:
            if t in existing:
                df = read_table(con, t)
                # SQLite stores integer columns that contain blanks as REAL; restore the counts
                for col in COUNT_COLUMNS & set(df.select_dtypes("float").columns):
                    df[col] = df[col].round().astype("Int64")
                df.to_csv(out / f"{t}.csv", index=False)
                n += 1
    get_logger().info("export: %d CSV files for Power BI in %s", n, out)
    return n


def _record_run(cfg, info: dict) -> None:
    with connect(cfg) as con:
        pd.DataFrame([info]).to_sql("pipeline_runs", con, if_exists="append", index=False)


# ---- full run -----------------------------------------------------------------------------
def run(cfg, full_refresh: bool = False, skip_ml: bool = False) -> dict:
    log = get_logger(cfg)
    run_id = uuid.uuid4().hex[:8]
    started = time.perf_counter()
    info = {"run_id": run_id, "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": "running", "files_loaded": 0, "rows_total": 0, "latest_quality_score": None,
            "sigma_level": None, "alert_triggered": 0, "error": "", "duration_s": None}
    log.info("===== pipeline run %s started =====", run_id)
    steps = [("ingest", lambda: step_ingest(cfg, full_refresh)), ("checks", lambda: step_checks(cfg)),
             ("analyse", lambda: step_analyse(cfg))]
    if not skip_ml:
        steps.append(("ml", lambda: step_ml(cfg)))
    steps.append(("evaluate", lambda: step_evaluate(cfg)))
    try:
        for name, fn in steps:
            t0 = time.perf_counter()
            result = fn()
            log.info("step %-8s done in %.2fs", name, time.perf_counter() - t0)
            if name == "ingest":
                info["files_loaded"] = result["loaded"]
            elif name == "checks":
                info["rows_total"] = result["rows"]
            elif name == "analyse":
                info["sigma_level"] = result["sigma_level"]
        alert = step_report(cfg, info)
        info.update(status="success", latest_quality_score=alert["quality_score"],
                    alert_triggered=int(alert["triggered"]))
    except Exception as exc:
        info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        log.exception("pipeline run %s failed", run_id)
        raise
    finally:
        info["duration_s"] = round(time.perf_counter() - started, 2)
        _record_run(cfg, info)
        if info["status"] == "success":
            export_csv(cfg)
        log.info("===== pipeline run %s %s in %.1fs =====", run_id, info["status"], info["duration_s"])
    return info
