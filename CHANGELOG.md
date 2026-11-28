# Changelog

The project was built in stages: first the complete workflow on synthetic data (where every fault is known, so the methods can be tested), then the same methods on real engineering data.

## [2.0.0] - 2026-11-29: real data
**Switched the main dataset from synthetic to real CI data from Arm's open-source repositories.**

### Why
Version 1 proved the workflow on simulated data with planted faults. Real engineering data is messier: it has problems nobody planted, gaps, and fields that don't mean what they appear to mean. Quality engineering at a processor IP company is mostly about verification and CI results, so this version analyses real CI runs from four Arm projects.

### Added
- **Real data source:** GitHub Actions runs from `ARM-software/CMSIS-DSP`, `CMSIS-NN`, `CMSIS_6` and `abi-aa`, fetched through the GitHub REST API (`python -m dq ci-fetch`). The first snapshot holds 2,022 runs (Jan–Nov 2026). It's refreshed daily by GitHub Actions and Airflow.
- **Privacy by design:** usernames, names and emails are dropped at download, and branch names are reduced to a branch type.
- CI data contract and 5 data-quality checks (duplicates, missing or unknown conclusions, stuck runs, invalid durations).
- SQL layer for CI (`sql/arm_ci/`): weekly failure rate with a rolling average, failure Pareto by workflow, root-cause lift by workflow, trigger and branch type, re-runs and flaky commits, and recovery incidents on the default branch (MTTR, a DORA metric).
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
