"""Airflow DAG: daily quality monitoring of CI runs from Arm's open-source GitHub repositories.

fetch (GitHub API) -> ingest -> data quality checks -> SQL + SPC + recovery time -> ML -> report + alerts -> export

Set a GITHUB_TOKEN environment variable for a higher API rate limit (optional).
"""
import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT = os.environ.get("DQ_PROJECT_DIR", "/opt/airflow/project")
sys.path.insert(0, PROJECT)


def _cfg():
    from dq.config import ci_view, get_logger, load_config
    cfg = load_config(os.path.join(PROJECT, "config.yaml"))
    get_logger(ci_view(cfg))
    return cfg


def _step(name):
    def call(**context):
        from dq.ci import pipeline
        cfg = _cfg()
        if name == "report":
            return pipeline.step_report(cfg, {"run_id": context["run_id"]})
        return getattr(pipeline, f"step_{name}" if name != "export" else "export_csv")(cfg)
    return call


with DAG(
    dag_id="arm_ci_quality_monitoring",
    description="Daily CI quality analytics on Arm open-source repositories (real data)",
    start_date=datetime(2026, 11, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=10)},
    tags=["ci-quality", "spc", "real-data"],
) as dag:
    tasks = [PythonOperator(task_id=task_id, python_callable=_step(step)) for task_id, step in [
        ("fetch_github_runs", "fetch"), ("ingest", "ingest"), ("data_quality_checks", "checks"),
        ("sql_spc_recovery", "analyse"), ("ml_failure_risk", "ml"), ("insights_alerts_report", "report"),
        ("export_for_powerbi", "export")]]
    for upstream, downstream in zip(tasks, tasks[1:], strict=False):
        upstream >> downstream
