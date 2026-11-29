# Changelog

The project was built in stages: first the complete data quality workflow on synthetic data (where every fault is known, so the methods can be tested), then a case study applying the same methods to real CI data.

## [2.0.0] - 2026-11-29: case study on real data
The real-data work is presented as a **case study** alongside the main synthetic-data project, and the case-study pipeline was made reusable and more detailed.

### Changed
- **The main project is the synthetic data quality pipeline**, now the website's front page. The real CI analysis has its own report (`case-study.html`).
- **Project-neutral case-study pipeline.** Works for any public GitHub project listed in `config.yaml`, with each group of projects getting its own data, database and report. Names are neutral throughout: `dq ci-*` commands with `--group`, `data/ci/<group>`, `output/ci/<group>`, `sql/ci`, the `ci_quality_monitoring` DAG.
- Findings are worded as *patterns worth investigating*, not verdicts, and the report says the maintainers have context the analysis doesn't.
- Added a disclaimer to the case-study report: independent analysis of public data, not affiliated with or endorsed by the projects analysed or their owners.

### Added
- **Step-level data** (`python -m dq ci-fetch-jobs`): for each failed run, which job and step failed, classified as test, build, setup/infrastructure, lint/format, documentation or deploy/publish. Cached, so no run is downloaded twice, and it stops cleanly at the API rate limit.
- SQL: `07_failure_causes`, `08_failure_categories` (tests vs infrastructure), `09_failing_steps` (step Pareto, matrix jobs grouped).
- New findings: GitHub deletes step details after a retention period, so they have to be collected continuously. Several workflows failing together before any job starts points to a workflow-level cause, not failing tests.

## [1.5.0] - 2026-11-29: real-data case study (first version)
**First version of the case study**: the pipeline applied to public CI runs from four open-source repositories (CMSIS-DSP, CMSIS-NN, CMSIS_6, abi-aa).

### Why
Version 1 proved the workflow on simulated data with planted faults. Real engineering data is messier: it has problems nobody planted, gaps, and fields that don't mean what they appear to mean. CI and verification results are the core data of software and hardware quality engineering, so real CI runs were the natural next step.

### Added
- **Real data source:** GitHub Actions runs fetched through the GitHub REST API (`python -m dq ci-fetch`). The first snapshot holds 2,022 runs (Jan–Nov 2026), refreshed daily by GitHub Actions and Airflow.
- **Privacy by design:** usernames, names and emails are dropped at download, and branch names are reduced to a branch type.
- CI data contract and 5 data-quality checks (duplicates, missing or unknown conclusions, stuck runs, invalid durations).
- SQL layer for CI (`sql/ci/`): weekly failure rate with a rolling average, failure Pareto by workflow, root-cause lift by workflow, trigger and branch type, re-runs and flaky commits, and recovery incidents on the default branch (MTTR, a DORA metric).
- SPC on weekly failure rates with **worse/better direction** and a minimum sample size per week.
- Binomial significance test for every root-cause finding.
- Failure-prediction model using only information known when a run starts. `run_attempt` is deliberately excluded because it leaks the outcome.
- Airflow DAG `arm_ci_quality_monitoring`. The CI/CD workflow publishes the real-data report as the main page, with the synthetic report alongside.
- **Model evaluation** (also applied to validation mode): precision, recall, F1, accuracy, false-alarm rate, ROC/PR AUC, lift at top 10%, SPC detection delay, and a comparison with naive and logistic-regression baselines, with the decision threshold chosen on a validation window.

### Changed
- Synthetic data is now **validation mode** (`python -m dq generate` / `run`). It's kept because it's the only data with ground truth, so it's where detection accuracy can be measured.
- Anomaly detection scores each line against its own baseline (robust z-scores). F1 rose from 0.45 to 0.82.
- Root-cause findings need enough evidence: at least 200 records around a maintenance event, at least 15 runs per workflow, at least 3 incidents before reporting a recovery time, and workflows must still be active to count as "still broken".

### Learned from the real data
- 30% of run durations were invalid. GitHub's `updated_at` changes whenever a run is touched later, so it isn't an end time.
- Most "passed on retry" runs came from bulk re-runs in a single week, not from flaky tests, so the report calls them re-runs.
- Weeks with very few runs produced meaningless control-chart signals, which is why a minimum sample size per week was added.

## [1.0.0] - 2026-11-28: complete workflow on synthetic data
- Incremental ingestion with SHA-256 tracking, a data contract and quarantine.
- SQL analysis layer (CTEs, window functions), SPC p-charts with Western Electric rules, DPMO, sigma level and Cp/Cpk.
- IsolationForest anomaly detection and a random-forest risk model.
- Insights with recommended actions, Teams/Slack webhook alerts and an HTML report.
- pytest suite, GitHub Actions CI/CD with GitHub Pages, Airflow DAG with Docker setup, Dockerfile.

## [0.1.0] - 2026-11-14: first version
- Synthetic test-log generator, 5 quality checks, Pareto and root-cause analysis, Power BI dashboard.
