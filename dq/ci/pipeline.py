"""CI pipeline: fetch -> ingest -> checks -> SQL -> SPC + recovery -> ML -> insights, alerts, report.

Steps read from and write to output/ci/ci_quality.db, so they also run as separate
Airflow tasks (dags/ci_dag.py).
"""
from __future__ import annotations

import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from dq import alerts
from dq.analysis import SQL_DIR, run_sql
from dq.ci import analysis, checks, fetch, model, report
from dq.config import ci_view, connect, get_logger, has_table, read_table
from dq.ingest import ingest

CI_SQL_DIR = SQL_DIR / "ci"
EXPORT_TABLES = ["ci_runs", "weekly_quality", "workflow_pareto", "root_cause_lift", "flaky_workflows",
                 "recovery_incidents", "failure_causes", "failure_categories", "failing_steps", "ci_spc_pchart",
                 "ci_repo_summary", "ci_check_summary", "ci_model_comparison", "ci_risk_scores",
                 "insights", "pipeline_runs"]


def step_fetch(cfg) -> dict:
    return fetch.fetch_all(cfg["ci"])


def step_fetch_jobs(cfg) -> dict:
    return fetch.fetch_jobs(cfg["ci"])


def step_ingest(cfg, full_refresh=False) -> dict:
    v = ci_view(cfg)
    with connect(v) as con:
        stats = ingest(con, v, full_refresh, table="raw_ci_runs", validator=checks.validate_ci,
                       load_reference=False, hint="python -m dq ci-fetch")
        # step-level results are optional (they need many API calls); an empty table keeps the SQL working
        jobs_dir = Path(v["paths"]["jobs_dir"])
        if full_refresh:
            con.execute("DROP TABLE IF EXISTS raw_ci_jobs")
        if any(jobs_dir.glob("*.csv")):
            jv = {**v, "paths": {**v["paths"], "landing_dir": jobs_dir}}
            stats["jobs"] = ingest(con, jv, False, table="raw_ci_jobs", validator=checks.validate_jobs,
                                   load_reference=False)
        if not has_table(con, "raw_ci_jobs"):
            pd.DataFrame(columns=fetch.JOB_COLUMNS + ["source_file"]).to_sql("raw_ci_jobs", con, index=False)
        return stats


def step_checks(cfg) -> dict:
    v = ci_view(cfg)
    with connect(v) as con:
        raw = pd.read_sql_query("SELECT * FROM raw_ci_runs ORDER BY source_file, run_id", con)
        flags = checks.build_ci_flags(con, raw, v)
        return {"records": len(flags), "with_issue": int(flags.any_issue.sum())}


def step_analyse(cfg) -> dict:
    v = ci_view(cfg)
    with connect(v) as con:
        run_sql(con, v, CI_SQL_DIR, {"min_runs": v["ci"]["root_cause"]["min_runs"]})
        return analysis.run_ci_spc(con, v)


def step_ml(cfg) -> dict:
    v = ci_view(cfg)
    with connect(v) as con:
        m = model.train_ci_model(con, v)
        return {k: m[k] for k in ("selected_model", "f1", "roc_auc", "pr_auc", "lift_at_top_10pct")}


def step_report(cfg, run_info: dict | None = None) -> dict:
    v = ci_view(cfg)
    with connect(v) as con:
        report.build_ci_insights(con, v)
        alert = alerts.send(report.evaluate_ci_alert(con, v), v)
        path = report.write_ci_report(con, v, alert, run_info or {})
        get_logger().info("ci report: %s", path)
        return alert


def export_csv(cfg) -> int:
    v = ci_view(cfg)
    out = Path(v["paths"]["output_dir"])
    n = 0
    with connect(v) as con:
        existing = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for t in EXPORT_TABLES:
            if t in existing:
                read_table(con, t).to_csv(out / f"{t}.csv", index=False)
                n += 1
    get_logger().info("ci export: %d CSV files for Power BI in %s", n, out)
    return n


def run(cfg, full_refresh: bool = False, fetch_first: bool = False, skip_ml: bool = False) -> dict:
    v = ci_view(cfg)
    log = get_logger(v)
    run_id = uuid.uuid4().hex[:8]
    started = time.perf_counter()
    info = {"run_id": run_id, "started_at": datetime.now(UTC).isoformat(timespec="seconds"), "status": "running",
            "files_loaded": 0, "runs_total": 0, "latest_pass_rate": None, "alert_triggered": 0, "error": "",
            "duration_s": None}
    log.info("===== CI pipeline run %s started =====", run_id)
    steps = ([("fetch", lambda: step_fetch(cfg)), ("fetch_jobs", lambda: step_fetch_jobs(cfg))]
             if fetch_first else []) + [
        ("ingest", lambda: step_ingest(cfg, full_refresh)), ("checks", lambda: step_checks(cfg)),
        ("analyse", lambda: step_analyse(cfg))]
    if not skip_ml:
        steps.append(("ml", lambda: step_ml(cfg)))
    try:
        for name, fn in steps:
            t0 = time.perf_counter()
            result = fn()
            log.info("step %-8s done in %.2fs", name, time.perf_counter() - t0)
            if name == "ingest":
                info["files_loaded"] = result["loaded"]
            elif name == "checks":
                info["runs_total"] = result["records"]
        alert = step_report(cfg, info)
        info.update(status="success", latest_pass_rate=alert["quality_score"], alert_triggered=int(alert["triggered"]))
    except Exception as exc:
        info.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        log.exception("CI pipeline run %s failed", run_id)
        raise
    finally:
        info["duration_s"] = round(time.perf_counter() - started, 2)
        with connect(v) as con:
            pd.DataFrame([info]).to_sql("pipeline_runs", con, if_exists="append", index=False)
        if info["status"] == "success":
            export_csv(cfg)
        log.info("===== CI pipeline run %s %s in %.1fs =====", run_id, info["status"], info["duration_s"])
    return info
