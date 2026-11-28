# Engineering Quality Analytics: Arm CI Monitoring

[![CI/CD](https://github.com/babitha0305/data-quality-monitoring/actions/workflows/ci.yml/badge.svg)](https://github.com/babitha0305/data-quality-monitoring/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.13-blue)
![Tests](https://img.shields.io/badge/tests-48%20passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-97%25-brightgreen)

An automated quality analytics pipeline for **real engineering data**: CI test runs from **Arm's open-source repositories** (CMSIS-DSP, CMSIS-NN, CMSIS_6, abi-aa). It measures quality performance, detects when a project goes out of statistical control, traces failures to their **root cause**, measures **recovery time**, predicts **failure risk**, and **alerts** with a recommended action.

**[Live report](https://babitha0305.github.io/data-quality-monitoring/)**: GitHub Actions fetches fresh CI runs from Arm's repositories and republishes it every day.

## Project evolution
I built this in two stages, on purpose:

| Version | Data | Why |
|---|---|---|
| **v1: workflow first** | Synthetic test logs with **planted faults** and a ground-truth file | To build and *prove* the whole workflow (ingestion, checks, SQL, SPC, ML, alerts, CI/CD, Airflow) on data where every answer is known, so detection accuracy (precision, recall, F1) can be measured exactly |
| **v2: real data** | **2,022 real CI runs** from 4 Arm repositories (Jan–Nov 2026), via the GitHub API | To apply the proven methods to messy real engineering data, the kind a quality team at a processor IP company works with: verification and CI results |

The synthetic data is kept as **validation mode**, because it's the only place with ground truth. Details are in [CHANGELOG.md](CHANGELOG.md).

## Key findings (real data, snapshot of 28 Nov 2026)

| | Finding |
|---|---|
| **Quality level** | 1,878 rated runs, **11.3% failure rate** overall: CMSIS-DSP 17.8%, CMSIS-NN 9.7%, CMSIS_6 8.1%, abi-aa 4.2% |
| **Incident detected by SPC** | Week of **17 Aug 2026**: **60 of 64 CMSIS-DSP runs failed (94%)** against a normal 6.6%, far above the 3σ limit. Most failures were in *Neon tests* and *Python Wrapper Windows* |
| **Pareto** | **5 of 23 failing workflows cause 59% of all failures**, and 7 cause 75% |
| **Root cause** | CMSIS-NN *Deploy static content to GitHub Pages* fails **72%** of the time, **7.4×** its repository's rate (31 of 43 runs, binomial p = 2×10⁻²²). CMSIS-DSP *Python Wrapper Windows* fails 52%, 2.9× (p = 1×10⁻⁵) |
| **Recovery time (MTTR)** | When the default branch breaks, recovery takes **21.6 h on average (median 1.8 h)**. CMSIS-DSP averages 39 h and CMSIS_6 3 h. CMSIS-DSP *CPP Tests* has been failing on main since 28 Oct |
| **Re-runs** | 236 runs (13%) were re-run and 229 passed on retry. Most came from one week (35 re-runs in the week of 26 Oct), which points to a bulk re-run rather than flaky tests |
| **Data quality of the source** | **30% of run durations are invalid** (> 24 h or ≤ 0). GitHub's `updated_at` changes whenever a run is touched later, so it isn't an end time. Duration metrics need the timing API instead |
| **Prediction** | A random forest predicts failing runs with **F1 0.42** against 0.16 for a naive baseline (ROC AUC 0.70). The top 10% riskiest runs contain **3.5× the average failure rate**. Strongest predictors: *previous run failed* and *recent failure rate*, so failures cluster |

![Weekly CI failure rate p-chart](output/arm_ci/charts/ci_p_chart.png)

![Workflows causing the most failures](output/arm_ci/charts/ci_pareto.png)

## How it works

```mermaid
flowchart LR
    G[GitHub REST API<br>Arm repositories] -->|daily fetch, personal fields dropped| L[Landing files]
    L --> I[Incremental ingest + data contract]
    I -->|rejected files| Q[(Quarantine log)]
    I --> W[(SQLite warehouse)]
    W --> C[Data quality checks]
    C --> S[SQL analysis]
    S --> P[SPC + recovery time]
    S --> ML[Failure-risk model]
    P --> F[Findings + recommended actions]
    ML --> F
    F --> AL[Alerts: Teams / Slack]
    F --> R[HTML report on GitHub Pages]
    F --> BI[Power BI]
```

| Stage | Real data (Arm CI) | Tools |
|---|---|---|
| **Fetch** | GitHub REST API with pagination, rate-limit handling and partial-save. Usernames, names and emails are dropped, and branch names reduced to a type | Python |
| **Ingest** | Only new or changed files are loaded (SHA-256), and files that break the data contract are quarantined | Python, SQLite |
| **Check** | Duplicates within a download, missing or unknown conclusions, stuck runs, invalid durations | pandas |
| **Analyse** | Weekly failure rate (4-week rolling average, LAG), failure Pareto, root-cause lift, re-runs and flaky commits, recovery incidents | **SQL**: CTEs, window functions, correlated subqueries |
| **SPC** | Weekly p-charts per repository with baseline limits, Western Electric rules, worse/better direction, minimum sample size | Python, statistics |
| **Root cause** | Lift by workflow, trigger and branch type, each with a binomial significance test | SQL, SciPy |
| **ML** | Failure prediction from information known at run start, time-ordered split, 3 models compared, threshold chosen on a validation window | scikit-learn |
| **Act** | Prioritised findings with actions, webhook alerts, HTML report, CSVs for Power BI | Python, Power BI |
| **Automate** | Airflow DAGs; GitHub Actions runs lint, tests and both pipelines daily and publishes the reports | Airflow, GitHub Actions, Docker |

## Validation mode (synthetic data with ground truth)
Real data has no record of which data-quality problems really happened, so detection accuracy is measured on a synthetic dataset with **planted faults**: 20,400 test records, 3 production lines, 4 testers, and a firmware update that silently breaks one line. [Validation report](https://babitha0305.github.io/data-quality-monitoring/synthetic.html)

| Component | Method | Precision | Recall | F1 | Other |
|---|---|---|---|---|---|
| Quality checks | 5 rules (micro average) | 1.00 | 1.00 | 1.00 | all 2,137 planted faults found |
| SPC p-chart | 3σ limits + 8-point run rule | 1.00 | 1.00 | 1.00 | detection delay **0 days**, no false alarms |
| Anomaly detection | IsolationForest on baseline robust z-scores | 0.82 | 0.82 | 0.82 | ROC AUC 0.985 (was F1 0.45 before the fix) |
| Risk model | random forest vs naive baseline | 0.16 | 0.97 | 0.27 | lift@10% **2.23×** (baseline 1.00×) |

It also found the planted root cause by itself: scale errors on line L2 rose from 0% to 24.4% after the 20 Oct firmware update. It also covers Six Sigma metrics (20,951 DPMO = 3.53σ, Cpk 1.00) and the [Power BI dashboard](dashboard/).

![Power BI dashboard](dashboard/dashboard_preview.png)

## Run it

```bash
python -m venv venv
venv\Scripts\activate              # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements-dev.txt

# real data
python -m dq ci-fetch              # download CI runs from Arm's repositories (GitHub API)
python -m dq ci-run                # analyse them -> output/arm_ci/report.html

# validation mode
python -m dq generate              # synthetic data with planted faults
python -m dq run                   # -> output/report.html

pytest --cov                       # 48 tests, no network needed
```

- **GitHub API limit:** 60 requests/hour without a token, which is enough for one fetch. Set `GITHUB_TOKEN` for more. A snapshot is committed in `data/arm_ci/landing/`, so `ci-run` also works offline.
- **Alerts to Teams or Slack:** set `DQ_WEBHOOK_URL` to an incoming webhook (or add it as a repository secret).
- **Docker:** `docker build -t dq-pipeline .` then `docker run --rm dq-pipeline`
- **Airflow:** `docker compose -f docker-compose.airflow.yml up`, then open http://localhost:8080 (user `admin`; password: `docker compose -f docker-compose.airflow.yml exec airflow cat /opt/airflow/standalone_admin_password.txt`). There are two daily DAGs: `arm_ci_quality_monitoring` (fetch → ingest → checks → SQL/SPC/recovery → ML → report → export) and `data_quality_monitoring` (validation mode).
- All thresholds are in [`config.yaml`](config.yaml).

## Power BI
Real data: `output/arm_ci/`, with `weekly_quality.csv` (trend, slicer on `scope`), `ci_spc_pchart.csv` (control chart), `workflow_pareto.csv`, `root_cause_lift.csv`, `recovery_incidents.csv`, `ci_repo_summary.csv` (MTTR and failure-rate cards) and `insights.csv`.
Validation mode: [`dashboard/data_quality_dashboard.pbix`](dashboard/) reads `output/*.csv`.

## Project structure
```
dq/ci/              real-data pipeline (Arm CI)
  fetch.py          GitHub API client, pagination, rate limits, privacy
  checks.py         CI data contract + data quality checks
  analysis.py       weekly SPC, sigma level, MTTR            model.py   failure prediction
  report.py         findings, alerts, charts, HTML           pipeline.py orchestration
dq/                 shared + validation-mode pipeline (ingest, SPC, ML, evaluation, alerts, report)
sql/arm_ci/         01_ci_runs … 06_recovery_incidents
sql/                validation-mode SQL
tests/              48 tests: unit, SQL, mocked API, end-to-end (97% coverage)
dags/               arm_ci_dag.py, data_quality_dag.py
config.yaml         every threshold in one place
```

## Limitations and next steps
- **Run-level data only.** Job and step-level results (which test failed) need one API call per run, so they need a token. That's the next step, to separate test failures from infrastructure failures.
- The snapshot is small (hundreds of runs per repository), so weeks with fewer than 10 runs aren't charted and every root cause is tested for significance.
- GitHub returns only the latest attempt of a re-run, so "passed on retry" is a lower bound on instability.
- Next: a FastAPI service that serves results and accepts new test data, dbt for the SQL layer, and cloud storage with Power BI Service refresh.
