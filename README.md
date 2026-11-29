# Data Quality Monitoring & Root Cause Analysis

[![CI/CD](https://github.com/babitha0305/data-quality-monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/babitha0305/data-quality-monitoring/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![Tests](https://img.shields.io/badge/tests-60%20passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)

An automated pipeline that monitors the quality of engineering test data, detects when the process goes out of statistical control, traces the **root cause** to a production line, tester or maintenance event, and **alerts engineers** with a recommended action. It's then applied to **real CI data** in a [case study](#case-study-real-ci-data).

**[Live report](https://babitha0305.github.io/data-quality-monitoring/)**: rebuilt and published by GitHub Actions every day · **[Case-study report](https://babitha0305.github.io/data-quality-monitoring/case-study.html)**

![Power BI dashboard](dashboard/dashboard_preview.png)

## What it does

| Stage | What happens | Tools |
|---|---|---|
| **Ingest** | Loads daily test-log files incrementally (only new or changed files, tracked by SHA-256) and joins a second source, the maintenance log | Python, SQLite |
| **Validate** | A data contract checks every file (schema, types, allowed values, null limits). Broken files are quarantined, not loaded | Python |
| **Check** | 5 row-level quality rules: missing value, duplicate ID, invalid status, unit/scale error, robust z-score outlier | pandas, NumPy |
| **Analyse** | Daily quality score with 7-day rolling average, Pareto of causes, root-cause "lift" by line and tester, maintenance event impact | **SQL** (CTEs, window functions) |
| **SPC / Six Sigma** | p-charts with control limits from a baseline period, Western Electric rules, DPMO, sigma level, Cp/Cpk | Python, statistics |
| **ML** | IsolationForest anomaly detection; failure-risk model chosen from 3 candidates on a time-based split | scikit-learn |
| **Evaluate** | Scores every detection method against ground truth: precision, recall, F1, false alarm rate, ROC/PR AUC, lift, detection delay | scikit-learn |
| **Act** | Prioritised findings with recommended actions, automatic alerts (Teams/Slack webhook), HTML report, CSVs for Power BI | Python, Power BI |
| **Automate** | Airflow DAGs (one task per step, retries); GitHub Actions CI/CD runs lint, tests and the pipelines, then publishes the reports | Airflow, GitHub Actions, Docker |

```mermaid
flowchart LR
    A[Daily test-log files] --> I[Incremental ingest + data contract]
    M[Maintenance log] --> I
    I -->|rejected files| Q[(Quarantine log)]
    I --> W[(SQLite warehouse)]
    W --> C[Quality checks]
    C --> S[SQL analysis]
    S --> P[SPC + Six Sigma]
    S --> ML[ML anomaly + risk]
    P --> F[Insights + recommended actions]
    ML --> F
    F --> AL[Alerts: Teams / Slack]
    F --> R[HTML report on GitHub Pages]
    F --> BI[Power BI dashboard]
```

## Key results

> **The dataset is synthetic.** It simulates 20,400 engineering test records (30 days, 3 production lines, 4 testers), with faults **injected at known rates** and the ground truth saved in `data/truth.csv`. That makes it possible to measure exactly how well each method detects problems. The [case study](#case-study-real-ci-data) applies the same methods to real data.

- **10.2%** of records (2,081 of 20,400) failed at least one check. **3 of 5 causes made up 87.9% of failures** (missing values 38.5%, scale errors 30.7%, duplicates 18.7%).
- **Root cause found automatically:** scale errors on line **L2 rose from 0.0% to 24.4%** after the **firmware update on 20 Oct**, found by joining the quality results to the maintenance log.
- **Tester T3** has a missing-value rate of **11.4%**, 2.8× the overall rate.
- **SPC:** the process and L2 went **out of statistical control from 20 Oct**, caught **on the same day (0-day delay)**, with **no false alarms** on L1 and L3.
- **Six Sigma:** **20,951 DPMO = 3.53σ** overall; L2 3.33σ, T3 3.30σ. Process capability Cpk **1.00**, below the 1.33 target.

![p-chart](output/charts/p_chart.png)

## Model evaluation
Every detection method is scored against the injected ground truth (`output/model_evaluation.csv`):

| Component | Method | Precision | Recall | F1 | Other |
|---|---|---|---|---|---|
| Quality checks | 5 rules (micro average) | 1.00 | 1.00 | 1.00 | all 2,137 injected faults found |
| SPC p-chart | 3σ limits + 8-point run rule | 1.00 | 1.00 | 1.00 | detection delay **0 days**, false alarm rate 0 |
| Anomaly detection | IsolationForest, baseline robust z-scores | 0.82 | 0.82 | 0.82 | ROC AUC 0.985 |
| Risk model | naive baseline | 0.15 | 1.00 | 0.27 | lift@10% 1.00× |
| Risk model | logistic regression | 0.19 | 0.68 | 0.29 | lift@10% 1.95× |
| Risk model | **random forest (selected)** | 0.16 | 0.97 | 0.27 | **lift@10% 2.23×** |

- **What improved during evaluation:** anomaly detection first used raw failure rates and reached F1 **0.45**, because rare checks have noisy rates on small daily samples. Scoring each feature against the line's own first 14 days raised it to **0.82**, without using the ground truth to make the change.
- **How to read the risk model:** faults are injected at random within each segment, so no model can predict an individual record, and F1 stays near the baseline. Its value is ranking: the 10% highest-risk records contain 2.2× more failures than random.

### Recommended actions (generated by the pipeline)
1. Review or roll back the **L2 firmware v2.3** update, and add a range check at source that rejects values above 100 V.
2. Audit **tester T3**'s test setup and data entry; make the measurement field mandatory.
3. Enforce a unique `test_id` at the source system to stop duplicate uploads.
4. Reduce measurement variation to bring Cpk above 1.33.

## Case study: real CI data
To test the methods on **real, messy data**, I applied the same pipeline (ingestion, data contract, quality checks, SQL, SPC, root-cause lift, ML and alerts) to the **public GitHub Actions CI runs** of four open-source repositories: CMSIS-DSP, CMSIS-NN, CMSIS_6 and abi-aa. That's 2,022 runs from Jan to Nov 2026, fetched through the GitHub REST API. [Case-study report](https://babitha0305.github.io/data-quality-monitoring/case-study.html)

| | Finding |
|---|---|
| **Quality level** | 1,878 rated runs, **11.3% failed**: CMSIS-DSP 17.8%, CMSIS-NN 9.7%, CMSIS_6 8.1%, abi-aa 4.2% |
| **SPC** | Week of **17 Aug 2026**: **60 of 64 CMSIS-DSP runs failed (94%)** against a typical 6.6%, far above the 3σ limit |
| **Pattern** | A documentation deploy workflow failed in **72%** of its runs (31 of 43, binomial p = 2×10⁻²²). All of those runs were started manually, and they stop at the deploy step |
| **Recovery time (MTTR)** | After a failure on main, the next green run came after **21.6 h on average (median 1.8 h)** |
| **What broke** | Recent failures with step details stopped mostly in **test** steps (10 of 12) |
| **Data quality of the source** | **30% of run durations are invalid**: GitHub's `updated_at` changes whenever a run is touched later, so it isn't an end time. Step details are deleted after a retention period |
| **Prediction** | F1 **0.42** against 0.16 for a naive baseline. The 10% riskiest runs contain **3.5×** the average failure rate |

What the real data added:
- **Privacy:** usernames, names and emails are dropped at download.
- **Step-level data:** which job and step failed, classified as test, build, setup, lint, docs or deploy.
- **Recovery-time** metrics.
- **Worse/better direction** on control-chart signals, with a minimum sample size.
- A **significance test** on every pattern.

![Case study p-chart](output/ci/case-study/charts/ci_p_chart.png)

*Independent analysis of public data. Not affiliated with or endorsed by any of the projects analysed or their owners. Project names and trademarks belong to their respective owners.*

## Run it

```bash
python -m venv venv
venv\Scripts\activate              # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements-dev.txt

# main project
python -m dq generate              # synthetic test data with injected faults
python -m dq run --full-refresh    # whole pipeline -> output/report.html (about 10 s)
python -m dq run                   # incremental: only new or changed files are loaded

# case study (real CI data)
python -m dq ci-fetch              # download CI runs (GitHub API)
python -m dq ci-fetch-jobs         # which job/step failed, for failed runs
python -m dq ci-run                # -> output/ci/case-study/report.html

pytest --cov                       # 60 tests, no network needed
```

- **GitHub API limit:** 60 requests/hour without a token. Set `GITHUB_TOKEN` for 5,000 (GitHub Actions has one automatically). A snapshot is committed in `data/ci/`, so `ci-run` works offline.
- **Alerts:** set `DQ_WEBHOOK_URL` to a Teams or Slack incoming webhook.
- **Docker:** `docker build -t dq-pipeline .` then `docker run --rm dq-pipeline`
- **Airflow:** `docker compose -f docker-compose.airflow.yml up`, then open http://localhost:8080. The DAG `data_quality_monitoring` runs the main project and `ci_quality_monitoring` runs the case study, both daily with retries.
- Every threshold, and the list of projects for the case study, is in [`config.yaml`](config.yaml). Any public GitHub repository can be added.

## Power BI dashboard
Open [`dashboard/data_quality_dashboard.pbix`](dashboard/) in Power BI Desktop. If your folder differs, update *Transform data → Data source settings* to point at `output/`.

| File | Visual |
|---|---|
| `daily_quality.csv` | quality score trend with 7-day average |
| `pareto.csv` | failures by cause (bar + cumulative line) |
| `root_cause_segments.csv` | lift by line and tester (lift ≥ 2 highlighted) |
| `spc_pchart.csv` | control chart (p, UCL, LCL, centre) with a `scope` slicer |
| `sigma_level.csv`, `process_capability.csv` | sigma level, DPMO and Cpk cards |
| `event_impact.csv` | failure rate before and after each maintenance event |
| `insights.csv`, `model_evaluation.csv` | findings table, precision / recall / F1 per method |

The case study's CSVs are in `output/ci/case-study/`.

## Project structure
```
dq/                 main pipeline
  ingest.py         incremental loading + quarantine      validate.py   data contract
  checks.py         row-level quality rules                analysis.py   runs the SQL layer
  spc.py            p-charts, Western Electric, sigma, Cpk ml.py         anomaly detection + risk models
  evaluate.py       precision / recall / F1 / delay        insights.py   findings -> actions
  alerts.py         webhook alerts                         report.py     charts + HTML report
dq/ci/              case study: GitHub API client, CI checks, SPC, recovery time, model, report
sql/                01_daily_quality ... 05_event_impact   sql/ci/   01_ci_runs ... 09_failing_steps
tests/              60 tests: unit, SQL, mocked API, end-to-end
dags/               data_quality_dag.py, ci_quality_dag.py
config.yaml         every threshold in one place
```

## Limitations and next steps
- The main dataset is synthetic and its faults are simple, so detection is perfect by design. The case study shows how the methods behave on real data, where thresholds need tuning and fields need checking.
- The case-study snapshot is small (hundreds of runs per repository), so weeks with fewer than 10 runs aren't charted.
- Next: a FastAPI service that serves results and accepts new test data, dbt for the SQL layer, and cloud storage with Power BI Service refresh.
