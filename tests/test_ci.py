"""Tests for the real-data (public CI) pipeline. No network access: the GitHub API is mocked."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dq.analysis import run_sql
from dq.ci import fetch
from dq.ci.checks import run_ci_checks, validate_ci
from dq.ci.model import build_features
from dq.ci.pipeline import CI_SQL_DIR, run
from dq.config import ci_view, connect, read_table

REPOS = ["example-org/alpha", "example-org/beta"]


def api_run(i, **kw):
    """A run as the GitHub API returns it, including the personal fields we must drop."""
    run_ = {"id": i, "name": "Unit tests", "workflow_id": 7, "event": "push", "head_branch": "main",
            "head_sha": f"sha{i}", "run_number": i, "run_attempt": 1, "status": "completed", "conclusion": "success",
            "created_at": "2026-03-02T10:00:00Z", "run_started_at": "2026-03-02T10:00:05Z",
            "updated_at": "2026-03-02T10:04:05Z", "display_title": "Fix bug reported by Jane Doe",
            "actor": {"login": "janedoe"}, "triggering_actor": {"login": "janedoe"},
            "head_commit": {"author": {"name": "Jane Doe", "email": "jane@example.com"}}}
    run_.update(kw)
    return run_


def test_normalise_drops_personal_fields():
    df = fetch.normalise([api_run(1)], REPOS[0], "main", "2026-11-28T00:00:00+00:00")
    assert list(df.columns) == fetch.COLUMNS
    text = df.to_csv()
    assert "janedoe" not in text and "Jane" not in text and "@" not in text
    assert df.duration_min.iloc[0] == 4.0 and df.branch_type.iloc[0] == "default"


@pytest.mark.parametrize("branch,event,expected", [
    ("main", "push", "default"), ("feature-x", "pull_request", "pull_request"),
    ("dependabot/pip/lxml", "push", "dependabot"), ("release-1.2", "push", "release"),
    ("experiment", "push", "other"), (None, "push", "unknown")])
def test_branch_type(branch, event, expected):
    assert fetch.branch_type(branch, event, "main") == expected


def test_fetch_paginates_and_saves_partial_data_on_rate_limit(monkeypatch, cfg):
    calls = []

    def fake_get(url, token):
        calls.append(url)
        if url.endswith(("alpha", "beta")):
            return {"default_branch": "main"}
        if "beta" in url:
            raise fetch.RateLimited("rate limit")
        page = int(url.split("&page=")[1])
        return {"workflow_runs": [api_run(page * 1000 + k) for k in range(100 if page == 1 else 30)]}

    monkeypatch.setattr(fetch, "_get", fake_get)
    stats = fetch.fetch_all({**cfg["ci"], "repos": REPOS}, token="")
    assert stats["runs"] == 130 and stats["incomplete"] == ["example-org/beta"]
    assert len(list(Path(cfg["ci"]["paths"]["landing_dir"]).glob("*.csv"))) == 1


def _raw(rows):
    df = fetch.normalise(rows, REPOS[0], "main", "2026-11-28T00:00:00+00:00")
    df["source_file"] = "f.csv"
    return df


def test_ci_quality_checks(cfg):
    raw = _raw([api_run(1), api_run(1),                                   # duplicate in one download
                api_run(2, conclusion=None),                              # completed without a verdict
                api_run(3, conclusion="exploded"),                        # undocumented value
                api_run(4, status="queued", conclusion=None),             # stuck for months
                api_run(5, updated_at="2026-06-01T00:00:00Z")])           # "duration" of 3 months
    f = run_ci_checks(raw, cfg)
    assert f.duplicate_in_fetch.tolist() == [0, 1, 0, 0, 0, 0]
    assert f.missing_conclusion.tolist() == [0, 0, 1, 0, 0, 0]
    assert f.unknown_conclusion.tolist() == [0, 0, 0, 1, 0, 0]
    assert f.stuck_run.tolist() == [0, 0, 0, 0, 1, 0]
    assert f.invalid_duration.tolist() == [0, 0, 0, 0, 0, 1]


def test_contract_rejects_unknown_repo_and_missing_columns(cfg):
    cfg["ci"]["repos"] = REPOS
    raw = _raw([api_run(1)])
    assert validate_ci(raw, cfg) == []
    assert "repo not in config" in validate_ci(raw.assign(repo="someone/else"), cfg)[0]
    assert "missing required columns" in validate_ci(raw.drop(columns="conclusion"), cfg)[0]


def test_ci_sql_metrics(cfg):
    rows = [api_run(1, created_at="2026-03-02T10:00:00Z"),
            api_run(2, created_at="2026-03-02T12:00:00Z", conclusion="failure"),     # main breaks...
            api_run(3, created_at="2026-03-03T12:00:00Z", conclusion="failure"),
            api_run(4, created_at="2026-03-04T00:00:00Z"),                           # ...fixed 36 h later
            api_run(5, created_at="2026-03-04T06:00:00Z", run_attempt=2),            # passed on retry
            api_run(6, created_at="2026-03-04T07:00:00Z", conclusion="cancelled")]   # not rated
    raw = _raw(rows)
    flags = pd.concat([raw, run_ci_checks(raw, cfg)], axis=1).assign(project_group="test group")
    v = ci_view(cfg)
    with connect(v) as con:
        flags.to_sql("ci_run_flags", con, index=False)
        pd.DataFrame(columns=fetch.JOB_COLUMNS + ["source_file"]).to_sql("raw_ci_jobs", con, index=False)
        run_sql(con, v, CI_SQL_DIR, {"min_runs": 1})
        weekly = read_table(con, "weekly_quality").set_index("scope").loc["ALL"]
        assert (weekly.rated_runs, weekly.failures, weekly.failure_rate_pct) == (5, 2, 40.0)
        inc = read_table(con, "recovery_incidents").iloc[0]
        assert (inc.hours_to_recover, inc.failed_runs_in_incident, inc.still_broken) == (36.0, 2, 0)
        assert read_table(con, "flaky_workflows").passed_on_retry.iloc[0] == 1
        assert read_table(con, "workflow_pareto").cumulative_pct.iloc[-1] == 100.0


@pytest.mark.parametrize("job,step,steps,expected", [
    ("tests", "Run unit tests", 8, "test"), ("build", "Activate vcpkg", 8, "setup / infrastructure"),
    ("deploy", "Deploy to GitHub Pages", 7, "deploy / publish"), ("fmt", "Check clang-format", 5, "lint / format"),
    ("docs", "Build documentation", 6, "documentation"), ("ci", "cmake --build", 6, "build"),
    ("ci", None, 6, "job failed outside a step (timeout / runner)"), ("ci", None, 0, fetch.STEPS_REMOVED)])
def test_classify_failure(job, step, steps, expected):
    assert fetch.classify_failure(job, step, steps) == expected


def api_job(run_id, job_id, conclusion="failure", steps=None, **kw):
    job = {"id": job_id, "run_id": run_id, "name": "unit tests", "conclusion": conclusion,
           "labels": ["ubuntu-latest"], "runner_name": "GitHub Actions 42", "started_at": "2026-03-02T10:00:00Z",
           "completed_at": "2026-03-02T10:05:00Z",
           "steps": steps if steps is not None else [{"name": "Set up job", "conclusion": "success", "number": 1},
                                                     {"name": "Run unit tests", "conclusion": "failure", "number": 2}]}
    job.update(kw)
    return job


def test_normalise_jobs_finds_failing_step_and_drops_runner_names():
    df = fetch.normalise_jobs([api_job(1, 10)], "example-org/alpha", "2026-11-28T00:00:00+00:00")
    row = df.iloc[0]
    assert (row.failed_step, row.failed_step_number, row.failure_category) == ("Run unit tests", 2, "test")
    assert row.runner_os == "ubuntu" and "GitHub Actions 42" not in df.to_csv()


def test_fetch_jobs_uses_cache_and_marks_runs_without_jobs(monkeypatch, cfg):
    landing = Path(cfg["ci"]["paths"]["landing_dir"])
    landing.mkdir(parents=True)
    fetch.normalise([api_run(1, conclusion="failure"), api_run(2, conclusion="failure"), api_run(3)],
                    REPOS[0], "main", "2026-11-28T00:00:00+00:00").to_csv(landing / "runs.csv", index=False)
    calls = []

    def fake_get(url, token):
        calls.append(url)
        run_id = int(url.split("/runs/")[1].split("/")[0])
        return {"jobs": [api_job(run_id, 100 + run_id)] if run_id == 1 else []}

    monkeypatch.setattr(fetch, "_get", fake_get)
    first = fetch.fetch_jobs(cfg["ci"], token="")
    assert (first["failed_runs"], first["fetched"]) == (2, 2)          # only failed runs are requested
    assert fetch.fetch_jobs(cfg["ci"], token="")["fetched"] == 0      # cached: no new requests
    assert len(calls) == 2
    jobs = pd.concat(pd.read_csv(f) for f in Path(cfg["ci"]["paths"]["jobs_dir"]).glob("*.csv"))
    assert set(jobs.failure_category) == {"test", fetch.NO_JOBS}


def test_failure_causes_sql(cfg):
    raw = _raw([api_run(1, conclusion="failure"), api_run(2, conclusion="failure"), api_run(3, conclusion="failure")])
    flags = pd.concat([raw, run_ci_checks(raw, cfg)], axis=1).assign(project_group="test group")
    jobs = pd.concat([
        fetch.normalise_jobs([api_job(1, 11, conclusion="success"), api_job(1, 12)], REPOS[0], "t"),
        fetch.normalise_jobs([api_job(2, 21, steps=[])], REPOS[0], "t"),            # steps removed
    ]).assign(source_file="jobs.csv")
    v = ci_view(cfg)
    with connect(v) as con:
        flags.to_sql("ci_run_flags", con, index=False)
        jobs.to_sql("raw_ci_jobs", con, index=False)
        run_sql(con, v, CI_SQL_DIR, {"min_runs": 1})
        c = read_table(con, "failure_causes").set_index("run_id")
        assert c.loc[1, "failure_category"] == "test" and c.loc[1, "has_step_detail"] == 1
        assert c.loc[2, "failure_category"] == fetch.STEPS_REMOVED and c.loc[2, "has_step_detail"] == 0
        assert c.loc[3, "failure_category"] == "not fetched yet" and c.loc[3, "has_job_data"] == 0
        cat = read_table(con, "failure_categories").set_index(["scope", "failure_category"])
        assert cat.loc[("ALL", "test"), "share_pct"] == 100.0       # only runs with step details count


def test_each_group_gets_its_own_projects_and_folders():
    from dq.config import ci_groups, group_view, load_config
    cfg = load_config()
    groups = ci_groups(cfg)
    assert groups == ["case-study"]
    views = {g: group_view(cfg, g) for g in groups}
    all_repos = [r for v in views.values() for r in v["ci"]["repos"]]
    assert sorted(all_repos) == sorted(cfg["ci"]["repos"])  # every project in exactly one group
    dirs = {str(v["ci"]["paths"]["landing_dir"]) for v in views.values()}
    assert len(dirs) == len(groups) and not any("{group}" in d for d in dirs)
    with pytest.raises(ValueError):
        group_view(cfg, "no-such-group")


def test_model_features_use_only_the_past():
    runs = pd.DataFrame({"run_id": [1, 2, 3], "repo": "r", "workflow": "w", "event": "push", "branch_type": "default",
                         "created_at": ["2026-03-01T00:00:00Z", "2026-03-01T01:00:00Z", "2026-03-01T03:00:00Z"],
                         "failed": [1.0, 0.0, 1.0]})
    f = build_features(runs, top_workflows=5)
    assert f.has_history.tolist() == [0, 1, 1]
    assert f.prev_failed.tolist() == [0, 1, 0]                 # previous run's result, never the current one
    assert f.fail_rate_last_10.tolist() == [0, 1.0, 0.5]
    assert f.hours_since_prev.tolist()[1:] == [1.0, 2.0]


def make_landing(cfg, n=900, seed=0):
    """Realistic CI history: ~8% failures, one broken week, one unreliable workflow."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-05T00:00:00Z")
    rows = []
    for i in range(n):
        repo = REPOS[i % 2]
        wf = rng.choice(["Unit tests", "Build", "Docs", "Windows wrapper"], p=[0.4, 0.3, 0.2, 0.1])
        t = start + pd.Timedelta(hours=float(rng.uniform(0, 24 * 7 * 24)))
        week = (t - start).days // 7
        p_fail = 0.9 if (week == 18 and repo == REPOS[0]) else (0.45 if wf == "Windows wrapper" else 0.06)
        concl = "failure" if rng.random() < p_fail else ("cancelled" if rng.random() < 0.03 else "success")
        branch = "main" if rng.random() < 0.6 else "feature"
        rows.append(api_run(i + 1, name=wf, conclusion=concl, head_branch=branch,
                            event="push" if branch == "main" else "pull_request",
                            run_attempt=2 if rng.random() < 0.05 else 1,
                            created_at=t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            run_started_at=t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                            updated_at=(t + pd.Timedelta(minutes=float(rng.uniform(1, 20)))).strftime(
                                "%Y-%m-%dT%H:%M:%SZ")))
    landing = Path(cfg["ci"]["paths"]["landing_dir"])
    landing.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for repo in REPOS:
        part = [r for r in rows if REPOS[(r["id"] - 1) % 2] == repo]
        fetch.normalise(part, repo, "main", "2026-07-01T00:00:00+00:00").to_csv(
            landing / f"{repo.replace('/', '__')}__2026-07-01.csv", index=False)
    return df


def test_ci_pipeline_end_to_end(cfg):
    cfg["ci"]["repos"] = REPOS
    make_landing(cfg)
    info = run(cfg)
    out = Path(cfg["ci"]["paths"]["output_dir"])
    assert info["status"] == "success" and info["files_loaded"] == 2
    for name in ["ci_runs", "weekly_quality", "workflow_pareto", "root_cause_lift", "recovery_incidents",
                 "ci_spc_pchart", "ci_model_comparison", "insights"]:
        assert (out / f"{name}.csv").exists(), name

    insights = pd.read_csv(out / "insights.csv")
    # the planted broken week is found by SPC, and the unreliable workflow by root cause analysis
    assert insights.finding.str.contains("alpha: unusual week").any()
    assert insights.finding.str.contains("'Windows wrapper' failed in").any()
    assert len(pd.read_csv(out / "ci_model_comparison.csv")) == 3
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "Not affiliated with or endorsed by any of the projects" in page    # disclaimer is always shown
    assert json.loads((out / "alerts.json").read_text())["metric_label"] == "pass rate"
    assert run(cfg)["files_loaded"] == 0             # incremental
