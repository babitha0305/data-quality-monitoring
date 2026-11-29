"""Airflow DAG: daily quality monitoring of public CI runs from open-source GitHub projects.

fetch runs -> fetch failed steps -> ingest -> data quality checks -> SQL + SPC + recovery -> ML -> report -> export

Set a GITHUB_TOKEN environment variable for a higher API rate limit (optional).
"""
import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT = os.environ.get("DQ_PROJECT_DIR", "/opt/airflow/project")
sys.path.insert(0, PROJECT)


def _group_cfgs():
    """One config per project group (main project first), each with its own data and report."""
    from dq.config import ci_groups, ci_view, get_logger, group_view, load_config
    cfg = load_config(os.path.join(PROJECT, "config.yaml"))
    views = [group_view(cfg, g) for g in ci_groups(cfg)]
    get_logger(ci_view(views[0]))
    return views


def _step(name):
    def call(**context):
        from dq.ci import pipeline
        results = {}
        for gcfg in _group_cfgs():
            group = gcfg["ci"]["group"]
            if name == "report":
                results[group] = pipeline.step_report(gcfg, {"run_id": context["run_id"]})
            else:
                results[group] = getattr(pipeline, f"step_{name}" if name != "export" else "export_csv")(gcfg)
        return results
    return call


with DAG(
    dag_id="ci_quality_monitoring",
    description="Daily CI quality analytics on public open-source projects (real data)",
    start_date=datetime(2026, 11, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=10)},
    tags=["ci-quality", "spc", "real-data"],
) as dag:
    tasks = [PythonOperator(task_id=task_id, python_callable=_step(step)) for task_id, step in [
        ("fetch_github_runs", "fetch"), ("fetch_failed_steps", "fetch_jobs"), ("ingest", "ingest"),
        ("data_quality_checks", "checks"),
        ("sql_spc_recovery", "analyse"), ("ml_failure_risk", "ml"), ("insights_alerts_report", "report"),
        ("export_for_powerbi", "export")]]
    for upstream, downstream in zip(tasks, tasks[1:], strict=False):
        upstream >> downstream
