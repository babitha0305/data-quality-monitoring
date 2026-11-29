"""Download CI (GitHub Actions) run history from public repositories via the GitHub REST API.

Each repository is saved as one landing file per fetch day:
    data/ci/landing/<owner>__<repo>__<YYYY-MM-DD>.csv

Privacy: the API returns usernames, display names and emails (actor, triggering_actor,
head_commit). None of them are kept; branch names are reduced to a branch *type*.

Rate limits: 60 requests/hour without a token. Set GITHUB_TOKEN (GitHub Actions provides
one automatically) for 1,000-5,000 requests/hour.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from dq.config import get_logger

API = "https://api.github.com"
COLUMNS = ["run_id", "repo", "workflow", "workflow_id", "event", "branch_type", "is_default_branch", "head_sha",
           "run_number", "run_attempt", "status", "conclusion", "created_at", "run_started_at", "updated_at",
           "duration_min", "fetched_at"]


class RateLimited(Exception):
    pass


def _get(url: str, token: str | None) -> dict:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "dq-quality-monitoring",
               "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429) and exc.headers.get("X-RateLimit-Remaining") == "0":
            raise RateLimited(f"GitHub API rate limit reached while fetching {url}") from exc
        raise


def branch_type(branch: str | None, event: str, default_branch: str) -> str:
    if not branch:
        return "unknown"
    if branch == default_branch:
        return "default"
    if event in ("pull_request", "pull_request_target"):
        return "pull_request"
    if branch.startswith("dependabot/"):
        return "dependabot"
    if branch.startswith(("release", "v")) and any(ch.isdigit() for ch in branch):
        return "release"
    return "other"


def normalise(runs: list[dict], repo: str, default_branch: str, fetched_at: str) -> pd.DataFrame:
    rows = []
    for r in runs:
        rows.append(dict(
            run_id=r["id"], repo=repo, workflow=r.get("name"), workflow_id=r.get("workflow_id"),
            event=r.get("event"), branch_type=branch_type(r.get("head_branch"), r.get("event", ""), default_branch),
            is_default_branch=int(r.get("head_branch") == default_branch), head_sha=r.get("head_sha"),
            run_number=r.get("run_number"), run_attempt=r.get("run_attempt"), status=r.get("status"),
            conclusion=r.get("conclusion"), created_at=r.get("created_at"),
            run_started_at=r.get("run_started_at"), updated_at=r.get("updated_at"), fetched_at=fetched_at))
    df = pd.DataFrame(rows, columns=[c for c in COLUMNS if c != "duration_min"])
    start = pd.to_datetime(df.run_started_at, utc=True, errors="coerce")
    end = pd.to_datetime(df.updated_at, utc=True, errors="coerce")
    df.insert(COLUMNS.index("duration_min"), "duration_min", ((end - start).dt.total_seconds() / 60).round(2))
    return df


def fetch_repo(repo: str, max_pages: int, token: str | None, since: str | None = None) -> tuple[pd.DataFrame, bool]:
    """Return (runs, complete). `complete` is False if the rate limit stopped the download early."""
    default_branch = _get(f"{API}/repos/{repo}", token).get("default_branch", "main")
    created = f"created=%3E%3D{since}&" if since else ""          # created>=since
    runs, complete = [], True
    for page in range(1, max_pages + 1):
        try:
            batch = _get(f"{API}/repos/{repo}/actions/runs?{created}per_page=100&page={page}",
                         token)["workflow_runs"]
        except RateLimited as exc:
            get_logger().warning("%s - saved %d runs so far for %s", exc, len(runs), repo)
            complete = False
            break
        runs += batch
        if len(batch) < 100:
            break
    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
    return normalise(runs, repo, default_branch, fetched_at), complete


# ---- step-level data: which job and step failed -------------------------------------------------
JOB_COLUMNS = ["run_id", "repo", "job_id", "job_name", "job_conclusion", "runner_os", "started_at", "completed_at",
               "steps_total", "failed_step", "failed_step_number", "failure_category", "fetched_at"]

STEPS_REMOVED = "step details removed (retention)"    # job listed, but GitHub has deleted its steps
NO_JOBS = "no jobs started"                           # run failed before any job ran (or was removed)

# checked in order against the failing step's name (then the job's name)
CATEGORY_RULES = [
    ("lint / format", ("clang-format", "format", "lint", "style", "pre-commit", "spell")),
    ("documentation", ("doc", "doxygen", "sphinx")),
    ("setup / infrastructure", ("set up", "setup", "checkout", "install", "cache", "download", "initialize",
                                "prepare", "login", "dependencies", "pip ", "apt", "toolchain", "environment",
                                "activate", "vcpkg", "conda", "docker")),
    ("deploy / publish", ("deploy", "publish", "pages", "release", "upload")),
    ("build", ("build", "compile", "cmake", "make", "pack")),
    ("test", ("test", "regression", "fvp", "validation", "verify", "check", "benchmark", "example")),
]


def classify_failure(job_name: str | None, failed_step: str | None, steps_total: int) -> str:
    if not steps_total:
        return STEPS_REMOVED
    if not failed_step:
        return "job failed outside a step (timeout / runner)"
    for text in (failed_step.lower(), (job_name or "").lower()):
        for category, words in CATEGORY_RULES:
            if any(w in text for w in words):
                return category
    return "other"


def normalise_jobs(jobs: list[dict], repo: str, fetched_at: str) -> pd.DataFrame:
    """One row per job. Runner names and URLs are dropped; only the OS label is kept."""
    rows = []
    for j in jobs:
        steps = j.get("steps") or []
        failed = next((s for s in steps if s.get("conclusion") in ("failure", "timed_out")), None)
        labels = [lbl.lower() for lbl in (j.get("labels") or [])]
        os_label = next((o for o in ("windows", "macos", "ubuntu", "linux") if any(o in lbl for lbl in labels)),
                        "self-hosted / other")
        rows.append(dict(run_id=j["run_id"], repo=repo, job_id=j["id"], job_name=j.get("name"),
                         job_conclusion=j.get("conclusion"), runner_os=os_label, started_at=j.get("started_at"),
                         completed_at=j.get("completed_at"), steps_total=len(steps),
                         failed_step=failed.get("name") if failed else None,
                         failed_step_number=failed.get("number") if failed else None,
                         failure_category=classify_failure(j.get("name"), failed.get("name") if failed else None,
                                                           len(steps)) if j.get("conclusion") != "success" else "",
                         fetched_at=fetched_at))
    return pd.DataFrame(rows, columns=JOB_COLUMNS)


def fetch_jobs(ci_cfg: dict, token: str | None = None, max_requests: int | None = None) -> dict:
    """Download job/step results for failed runs not fetched before (newest first, cached on disk)."""
    log = get_logger()
    token = token if token is not None else os.environ.get("GITHUB_TOKEN")
    if max_requests is None:
        max_requests = 5000 if token else 50     # stay inside the unauthenticated 60/hour limit
    landing, jobs_dir = Path(ci_cfg["paths"]["landing_dir"]), Path(ci_cfg["paths"]["jobs_dir"])
    jobs_dir.mkdir(parents=True, exist_ok=True)
    runs = pd.concat([pd.read_csv(f) for f in landing.glob("*.csv")], ignore_index=True) \
        if any(landing.glob("*.csv")) else pd.DataFrame(columns=COLUMNS)
    failed = (runs[runs.conclusion.isin(["failure", "timed_out", "startup_failure"])]
              .drop_duplicates("run_id").sort_values("created_at", ascending=False))
    done = set()
    for f in jobs_dir.glob("*.csv"):
        done |= set(pd.read_csv(f, usecols=["run_id"]).run_id)
    pending = failed[~failed.run_id.isin(done)]

    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
    frames, requests = [], 0
    for r in pending.itertuples():
        if requests >= max_requests:
            break
        try:
            data = _get(f"{API}/repos/{r.repo}/actions/runs/{r.run_id}/jobs?per_page=100", token)
        except RateLimited as exc:
            log.warning("%s - stopping; the rest will be fetched next time", exc)
            break
        requests += 1
        jobs = normalise_jobs(data.get("jobs", []), r.repo, fetched_at)
        if jobs.empty:   # keep a marker row so the run is not requested again
            jobs = pd.DataFrame([dict(run_id=r.run_id, repo=r.repo, steps_total=0, fetched_at=fetched_at,
                                      failure_category=NO_JOBS)], columns=JOB_COLUMNS)
        frames.append(jobs)
    if frames:
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H%M%S")
        pd.concat(frames, ignore_index=True).to_csv(jobs_dir / f"jobs__{stamp}.csv", index=False)
    left = len(pending) - len(frames)
    log.info("fetch jobs: %d failed runs | %d already cached | %d fetched now | %d still to fetch%s",
             len(failed), len(failed) - len(pending), len(frames), left,
             "" if token or not left else " (set GITHUB_TOKEN to fetch them all at once)")
    return {"failed_runs": len(failed), "fetched": len(frames), "remaining": left}


def fetch_all(ci_cfg: dict, token: str | None = None) -> dict:
    log = get_logger()
    token = token if token is not None else os.environ.get("GITHUB_TOKEN")
    landing = Path(ci_cfg["paths"]["landing_dir"])
    landing.mkdir(parents=True, exist_ok=True)
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    stats = {"repos": 0, "runs": 0, "incomplete": []}
    for repo in ci_cfg["repos"]:
        try:
            df, complete = fetch_repo(repo, ci_cfg["max_pages"], token, ci_cfg.get("since"))
        except RateLimited as exc:
            log.warning("%s - skipped %s", exc, repo)
            stats["incomplete"].append(repo)
            continue
        if not complete:
            stats["incomplete"].append(repo)
        if df.empty:
            log.warning("fetch: %s returned no runs", repo)
            continue
        path = landing / f"{repo.replace('/', '__')}__{day}.csv"
        df.to_csv(path, index=False)
        stats["repos"] += 1
        stats["runs"] += len(df)
        log.info("fetch: %-32s %5d runs -> %s", repo, len(df), path.name)
    log.info("fetch: %d repos, %d runs%s", stats["repos"], stats["runs"],
             f" (incomplete: {stats['incomplete']})" if stats["incomplete"] else "")
    return stats
