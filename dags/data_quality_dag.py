"""Airflow DAG: runs the data quality pipeline daily.

NOTE: written for Apache Airflow 2.x/3.x. Mount the project at /opt/airflow/project
(see README) and run with the official docker-compose setup.
"""
import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT = os.environ.get("DQ_PROJECT_DIR", "/opt/airflow/project")
sys.path.insert(0, PROJECT)
os.chdir(PROJECT)

import quality_pipeline as qp  # noqa: E402

default_args = {"retries": 2, "retry_delay": timedelta(minutes=5)}


def _load(**_):
    qp.load().to_pickle("output/_stage_df.pkl")


def _check(**_):
    import pandas as pd
    df = pd.read_pickle("output/_stage_df.pkl")
    qp.run_checks(df).to_pickle("output/_stage_flags.pkl")


def _save(**_):
    import pandas as pd
    df = pd.read_pickle("output/_stage_df.pkl")
    flags = pd.read_pickle("output/_stage_flags.pkl")
    _, daily, results, pareto, segments = qp.summarise(df, flags)
    qp.save(daily, results, pareto, segments, qp.validate(flags))
    qp.plot(daily, pareto)


with DAG(
    dag_id="data_quality_monitoring",
    start_date=datetime(2026, 11, 1),
    schedule="@daily",
    catchup=False,
    default_args=default_args,
    tags=["data-quality"],
) as dag:
    load = PythonOperator(task_id="load_data", python_callable=_load)
    check = PythonOperator(task_id="run_quality_checks", python_callable=_check)
    save = PythonOperator(task_id="save_results_and_report", python_callable=_save)
    load >> check >> save
