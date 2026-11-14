# Data Quality Monitoring and Root Cause Dashboard

A Python + SQL pipeline that checks an engineering test-log dataset for data quality problems, scores quality over time, ranks failures by cause (Pareto), and points to the segments (line, tester) responsible. Results are stored in SQLite and exported as CSVs for a Power BI dashboard. An Apache Airflow DAG runs the pipeline daily.

## Important: about the data
The dataset is **synthetic**. It simulates 20,400 engineering test records (30 days, 3 production lines, 4 testers) and faults were **injected at known rates**, with ground truth saved in `data/truth.csv`. This makes it possible to measure how well the checks detect each fault type. The findings below validate the pipeline; they are not findings about real-world data.

## Checks
| Check | Rule |
|---|---|
| missing | `measured_value` is null |
| duplicate | repeated `test_id` |
| invalid_status | status not in {PASS, FAIL} |
| scale_error | value > 100 (volts logged in mV) |
| outlier | robust z-score (median/MAD) > 8 |

## Results (on the synthetic dataset)
- 10.2% of rows (2,081 of 20,400) failed at least one check.
- Pareto: missing values 38.5%, scale errors 30.7%, duplicates 18.7% (top three causes = 87.9% of failures).
- Root cause: **all scale errors came from line L2 (from 20 Oct)**, and **missing values were concentrated on tester T3** (11.4% vs ~1.5% on other testers).
- Daily quality score fell from roughly 91-94% to roughly 83-86% after 20 Oct, matching the L2 scale fault.
- Detection against injected faults: all five fault types were detected with 100% recall and no false positives. These faults are deliberately simple, so treat this as a sanity check of the pipeline, not a claim about real-world accuracy.

## Run it
```bash
pip install -r requirements.txt
python generate_data.py        # creates data/test_log_raw.csv and data/truth.csv
python quality_pipeline.py     # writes output/*.csv, output/quality.db, output/quality_overview.png
```

## Power BI dashboard
The report file is in [`dashboard/`](dashboard/). Open `dashboard/data_quality_dashboard.pbix` in Power BI Desktop (if the data paths differ on your machine, use *Transform data → Data source settings* to point them at your `output/` folder).

![Dashboard preview](dashboard/dashboard_preview.png)

It is built from these CSVs in `output/` (or connect to `quality.db`):
- `daily_quality.csv`: quality score trend (line chart)
- `pareto.csv`: failures by cause (bar + cumulative line)
- `root_cause_segments.csv`: failure rate and lift by line and tester (matrix, highlight lift >= 2)
- `quality_results.csv`: day x check results (slicers)

## Airflow
`dags/data_quality_dag.py` defines a daily DAG: `load_data >> run_quality_checks >> save_results_and_report`, with 2 retries. To run it, use the official Airflow docker-compose setup and mount this folder at `/opt/airflow/project` (or set `DQ_PROJECT_DIR`).

## Files
`generate_data.py` · `quality_pipeline.py` · `dags/data_quality_dag.py` · `data/` · `output/`
