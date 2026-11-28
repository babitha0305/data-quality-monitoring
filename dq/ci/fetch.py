"""Download CI (GitHub Actions) run history from public repositories via the GitHub REST API.

Each repository is saved as one landing file per fetch day:
    data/arm_ci/landing/<owner>__<repo>__<YYYY-MM-DD>.csv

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


def fetch_repo(repo: str, max_pages: int, token: str | None) -> tuple[pd.DataFrame, bool]:
    """Return (runs, complete). `complete` is False if the rate limit stopped the download early."""
    default_branch = _get(f"{API}/repos/{repo}", token).get("default_branch", "main")
    runs, complete = [], True
    for page in range(1, max_pages + 1):
        try:
            batch = _get(f"{API}/repos/{repo}/actions/runs?per_page=100&page={page}", token)["workflow_runs"]
        except RateLimited as exc:
            get_logger().warning("%s - saved %d runs so far for %s", exc, len(runs), repo)
            complete = False
            break
        runs += batch
        if len(batch) < 100:
            break
    fetched_at = datetime.now(UTC).isoformat(timespec="seconds")
    return normalise(runs, repo, default_branch, fetched_at), complete


def fetch_all(ci_cfg: dict, token: str | None = None) -> dict:
    log = get_logger()
    token = token if token is not None else os.environ.get("GITHUB_TOKEN")
    landing = Path(ci_cfg["paths"]["landing_dir"])
    landing.mkdir(parents=True, exist_ok=True)
    day = datetime.now(UTC).strftime("%Y-%m-%d")
    stats = {"repos": 0, "runs": 0, "incomplete": []}
    for repo in ci_cfg["repos"]:
        try:
            df, complete = fetch_repo(repo, ci_cfg["max_pages"], token)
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
