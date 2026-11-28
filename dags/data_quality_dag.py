"""Airflow DAG: runs the data quality pipeline daily, one task per step.

ingest -> checks -> analyse (SQL + SPC) -> ml -> evaluate -> report (insights, alerts, HTML) -> export

Every step reads from and writes to the SQLite warehouse, so tasks can be retried on
their own. Start locally with:  docker compose -f docker-compose.airflow.yml up
"""
import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT = os.environ.get("DQ_PROJECT_DIR", "/opt/airflow/project")
sys.path.insert(0, PROJECT)


def _cfg():
    from dq.config import get_logger, load_config
    cfg = load_config(os.path.join(PROJECT, "config.yaml"))
    get_logger(cfg)
    return cfg


def _ingest(**_):
    from dq.pipeline import step_ingest
    return step_ingest(_cfg())


def _checks(**_):
    from dq.pipeline import step_checks
    return step_checks(_cfg())


def _analyse(**_):
    from dq.pipeline import step_analyse
    return step_analyse(_cfg())


def _ml(**_):
    from dq.pipeline import step_ml
    return step_ml(_cfg())


def _evaluate(**_):
    from dq.pipeline import step_evaluate
    return step_evaluate(_cfg())


def _report(**context):
    from dq.pipeline import step_report
    return step_report(_cfg(), {"run_id": context["run_id"]})


def _export(**_):
    from dq.pipeline import export_csv
    return export_csv(_cfg())


with DAG(
    dag_id="data_quality_monitoring",
    description="Daily data quality checks, SPC, root cause analysis and alerting",
    start_date=datetime(2026, 11, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
    tags=["data-quality", "spc"],
) as dag:
    tasks = [PythonOperator(task_id=name, python_callable=fn) for name, fn in [
        ("ingest", _ingest), ("quality_checks", _checks), ("sql_and_spc", _analyse),
        ("ml_anomaly_and_risk", _ml), ("evaluate_models", _evaluate), ("insights_alerts_report", _report),
        ("export_for_powerbi", _export)]]
    for upstream, downstream in zip(tasks, tasks[1:], strict=False):
        upstream >> downstream
