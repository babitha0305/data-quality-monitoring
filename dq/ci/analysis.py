"""SPC and recovery metrics for CI runs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dq.config import get_logger, read_table, write_table
from dq.spc import p_chart, sigma_level


def run_ci_spc(con, cfg: dict) -> dict:
    """Weekly p-chart of the failure rate per repository and overall (limits from each scope's first weeks)."""
    s = cfg["arm_ci"]["spc"]
    weekly = read_table(con, "weekly_quality")
    # a week with only a handful of runs says nothing about the process, so it is not charted
    weekly = weekly[weekly.rated_runs >= s["min_runs_per_week"]]
    charts = []
    for scope, g in weekly.groupby("scope"):
        if len(g) <= s["baseline_weeks"]:
            continue
        daily = g.rename(columns={"week_start": "test_date", "rated_runs": "n", "failures": "defectives"})
        c = p_chart(daily[["test_date", "n", "defectives"]], s["baseline_weeks"], s["sigma_limits"],
                    s["run_rule_length"])
        c.insert(0, "scope", scope)
        charts.append(c)
    chart = pd.concat(charts, ignore_index=True).rename(columns={"test_date": "week_start", "n": "rated_runs",
                                                                 "defectives": "failures"})
    # direction matters: more failures = a problem to investigate, fewer = an improvement to learn from
    chart["direction"] = np.where(chart.out_of_control == 0, "",
                                  np.where(chart.p > chart.center, "worse", "better"))
    for col in ["p", "center", "ucl", "lcl"]:
        chart[f"{col}_pct"] = (100 * chart.pop(col)).round(3)
    write_table(con, "ci_spc_pchart", chart)

    # first-pass quality as a sigma level: defect = failed run, opportunity = rated run
    runs = read_table(con, "ci_runs")
    rated = runs[runs.failed.notna()]
    rows = []
    for scope, g in [("ALL", rated)] + list(rated.groupby("repo")):
        dpmo = 1e6 * g.failed.mean()
        rows.append(dict(scope=scope, rated_runs=len(g), failures=int(g.failed.sum()),
                         failure_rate_pct=round(100 * g.failed.mean(), 2), dpmo=round(dpmo, 0),
                         sigma_level=round(sigma_level(dpmo), 2)))
    sigma = pd.DataFrame(rows)

    inc = read_table(con, "recovery_incidents")
    fixed = inc[inc.still_broken == 0]
    mttr = fixed.groupby("repo").hours_to_recover.agg(incidents="count", mttr_hours="mean", median_hours="median")
    sigma = sigma.merge(mttr.round(1).reset_index().rename(columns={"repo": "scope"}), on="scope", how="left")
    open_inc = inc.groupby("repo").still_broken.sum().rename("open_incidents").reset_index()
    sigma = sigma.merge(open_inc.rename(columns={"repo": "scope"}), on="scope", how="left")
    overall = sigma.scope == "ALL"
    sigma.loc[overall, ["incidents", "mttr_hours", "median_hours", "open_incidents"]] = [
        len(fixed), round(fixed.hours_to_recover.mean(), 1), round(fixed.hours_to_recover.median(), 1),
        int(inc.still_broken.sum())]
    write_table(con, "ci_repo_summary", sigma)

    worse = chart[(chart.phase == "monitoring") & (chart.direction == "worse")]
    better = chart[(chart.phase == "monitoring") & (chart.direction == "better")]
    get_logger().info("ci spc: %d repo-weeks worse than control limits, %d better | overall failure rate %.1f%% "
                      "(%.2f sigma) | MTTR %.1f h over %d incidents", len(worse), len(better),
                      sigma.loc[overall, "failure_rate_pct"].iloc[0], sigma.loc[overall, "sigma_level"].iloc[0],
                      sigma.loc[overall, "mttr_hours"].iloc[0], len(fixed))
    return {"worse_weeks": int(len(worse)), "better_weeks": int(len(better))}
