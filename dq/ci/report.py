"""Findings, alerts, charts and the HTML report for the Arm CI pipeline."""
from __future__ import annotations

import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from dq.config import get_logger, read_table, write_table  # noqa: E402
from dq.report import BLUE, GREY, RED, _img, _save, _table, render_page  # noqa: E402

GREEN = "#16a34a"
SEVERITY_ORDER = {"high": 0, "medium": 1, "info": 2}


def short(repo: str) -> str:
    return repo.split("/")[-1]


# ---- findings ------------------------------------------------------------------------------
def build_ci_insights(con, cfg: dict) -> pd.DataFrame:
    c = cfg["arm_ci"]
    runs = read_table(con, "ci_runs")
    f: list[dict] = []

    def add(severity, category, finding, evidence, action):
        f.append(dict(severity=severity, category=category, finding=finding, evidence=evidence,
                      recommended_action=action))

    # 1. weeks where a repository's failure rate broke its control limits (worse direction only)
    spc = read_table(con, "ci_spc_pchart")
    for r in spc[(spc.phase == "monitoring") & (spc.direction == "worse")].itertuples():
        week = runs[(runs.week_start == r.week_start) & (runs.failed == 1)]
        if r.scope != "ALL":
            week = week[week.repo == r.scope]
        top = week.workflow.value_counts().head(2)
        name = "All repositories" if r.scope == "ALL" else short(r.scope)
        add("high", "process control",
            f"{name}: failure rate jumped to {r.p_pct:.0f}% in the week of {r.week_start} "
            f"({r.failures} of {r.rated_runs} runs) against a normal {r.center_pct:.1f}%.",
            f"above the 3-sigma limit of {r.ucl_pct:.1f}%; most failures in "
            + ", ".join(f"'{w}' ({n})" for w, n in top.items()),
            "Special cause: review what was merged or changed in the toolchain that week before touching the tests.")

    # 2. workflows failing far more often than the rest of their repository (with a significance test)
    lift = read_table(con, "root_cause_lift")
    wf = lift[(lift.dimension == "workflow") & (lift.lift_vs_repo >= c["root_cause"]["min_lift"])]
    for r in wf.itertuples():
        p = binomtest(int(r.failures), int(r.runs), r.repo_fail_rate_pct / 100, alternative="greater").pvalue
        if p >= 0.05:
            continue
        add("high" if r.lift_vs_repo >= 2.5 else "medium", "root cause: workflow",
            f"{short(r.repo)} '{r.segment}' fails {r.fail_rate_pct:.0f}% of the time, "
            f"{r.lift_vs_repo:.1f}x the repository's {r.repo_fail_rate_pct:.1f}%.",
            f"{r.failures} of {r.runs} runs; binomial test p = {p:.1g}",
            f"Fix or quarantine '{r.segment}': look at its most frequent failing step and whether it depends on "
            "external services, credentials or runners.")
    pr = lift[(lift.dimension == "branch_type") & (lift.segment == "pull_request")
              & (lift.lift_vs_repo >= c["root_cause"]["min_lift"])]
    for r in pr.itertuples():
        add("info", "root cause: branch",
            f"{short(r.repo)}: pull-request runs fail {r.fail_rate_pct:.0f}% vs {r.repo_fail_rate_pct:.0f}% overall.",
            f"{r.failures} of {r.runs} pull-request runs",
            "Expected and healthy if main stays green: CI is catching problems before they are merged.")

    # 3. recovery time when the default branch breaks (MTTR)
    summary = read_table(con, "ci_repo_summary")
    rc = c["recovery"]
    slow = summary[(summary.scope != "ALL") & (summary.mttr_hours > rc["slow_mttr_hours"])
                   & (summary.incidents >= rc["min_incidents"])]
    for r in slow.itertuples():
        add("high", "recovery time",
            f"{short(r.scope)}: when main breaks it takes {r.mttr_hours:.0f} h on average to recover "
            f"(median {r.median_hours:.0f} h).",
            f"{int(r.incidents)} recovered incidents on the default branch",
            "Agree a fix-or-revert rule (e.g. within 4 h) and notify the owner on the first failure on main.")
    # "still broken" only counts for a regular workflow that is still running; otherwise it was abandoned
    inc = read_table(con, "recovery_incidents")
    main_runs = runs[(runs.is_default_branch == 1) & runs.failed.notna()]
    stats = main_runs.groupby(["repo", "workflow"]).agg(n=("run_id", "count"), last=("created_at", "max"))
    active_since = (pd.to_datetime(runs.created_at.max()) - pd.Timedelta(days=rc["active_within_days"])).isoformat()
    abandoned = []
    for r in inc[inc.still_broken == 1].itertuples():
        s = stats.loc[(r.repo, r.workflow)]
        if s.n >= rc["min_runs_on_main"] and s["last"] >= active_since:
            add("high", "recovery time",
                f"{short(r.repo)} '{r.workflow}' has been failing on main since {r.broke_at[:10]}.",
                f"{r.failed_runs_in_incident} failed run(s) and no success since",
                "Assign an owner: a permanently red check trains people to ignore CI.")
        else:
            abandoned.append(f"{short(r.repo)} '{r.workflow[:40]}'")
    if abandoned:
        add("info", "recovery time",
            f"{len(abandoned)} workflow(s) last failed on main and then stopped running (never fixed).",
            "; ".join(abandoned), "Delete or archive workflows that are no longer used so CI status stays meaningful.")

    # 4. re-runs: hidden instability, or bulk re-runs
    rated = runs[runs.failed.notna()]
    reruns = rated[rated.run_attempt > 1]
    if len(reruns):
        peak = reruns.week_start.value_counts()
        add("medium", "re-runs",
            f"{len(reruns)} runs ({100 * len(reruns) / len(rated):.0f}%) were re-run; "
            f"{int((reruns.failed == 0).sum())} of them passed after the retry.",
            f"busiest week {peak.index[0]} with {peak.iloc[0]} re-runs (a bulk re-run rather than flaky tests)",
            "Track re-runs as a metric: a pass after a retry hides instability. "
            "Re-run only failed jobs, and record why.")

    # 5. data quality of the source itself
    checks = read_table(con, "ci_check_summary")
    for r in checks[checks.flagged > 0].itertuples():
        add("medium", "data quality",
            f"{r.flagged_pct:.0f}% of records fail the '{r.check}' check: {r.meaning}.",
            f"{r.flagged} records",
            "Do not report run durations from this field; use the run timing / jobs API for timing metrics.")
    not_rated = runs[runs.conclusion == "action_required"]
    if len(not_rated):
        add("info", "process",
            f"{len(not_rated)} runs stopped at 'action required': pull requests waiting for a maintainer "
            "to approve CI.",
            ", ".join(f"{short(k)} {v}" for k, v in not_rated.repo.value_counts().items()),
            "Review the approval backlog regularly so external contributions are not blocked.")

    # 6. Pareto and prediction
    par = read_table(con, "workflow_pareto")
    top = par[par.cumulative_pct.shift(fill_value=0) < 50]
    add("info", "prioritisation",
        f"{len(top)} of {len(par)} failing workflows cause {top.cumulative_pct.iloc[-1]:.0f}% of all failures.",
        "; ".join(f"{short(r.repo)} '{r.workflow}' {r.share_pct}%" for r in top.itertuples()),
        "Fixing these first removes half of all CI failures (80/20 rule).")
    metrics_path = Path(cfg["paths"]["output_dir"]) / "model_metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text())
        top_feats = list(m["feature_importance"])[:2]
        add("info", "machine learning",
            f"The failure-risk model's top 10% riskiest runs contain {m['lift_at_top_10pct']}x the average "
            f"failure rate (test F1 {m['f1']}).",
            f"strongest predictors: {', '.join(top_feats)}, so a failure is often followed by another",
            "Notify on the first failure: failures cluster, so the first one is the cheapest to fix.")

    out = pd.DataFrame(f)
    out.insert(0, "priority", out.severity.map(SEVERITY_ORDER))
    out = out.sort_values("priority", kind="stable").reset_index(drop=True)
    out["priority"] = range(1, len(out) + 1)
    write_table(con, "insights", out)
    get_logger().info("ci insights: %d findings (%d high)", len(out), (out.severity == "high").sum())
    return out


def evaluate_ci_alert(con, cfg: dict) -> dict:
    weekly = read_table(con, "weekly_quality")
    spc = read_table(con, "ci_spc_pchart")
    insights = read_table(con, "insights")
    latest = weekly.week_start.max()
    now = weekly[weekly.week_start == latest]
    overall = now[now.scope == "ALL"].iloc[0]
    reasons = []
    limit = cfg["arm_ci"]["alerts"]["max_weekly_failure_rate_pct"]
    for r in now[(now.failure_rate_pct > limit) & (now.rated_runs >= cfg["arm_ci"]["spc"]["min_runs_per_week"])]\
            .itertuples():
        reasons.append(f"{'overall' if r.scope == 'ALL' else short(r.scope)} failure rate "
                       f"{r.failure_rate_pct:.0f}% is above {limit}%")
    for r in spc[(spc.week_start == latest) & (spc.direction == "worse")].itertuples():
        reasons.append(f"{'overall' if r.scope == 'ALL' else short(r.scope)} above its control limit "
                       f"({r.p_pct:.0f}% vs UCL {r.ucl_pct:.0f}%)")
    # likely causes = what is actually failing this week, not historical findings
    runs = read_table(con, "ci_runs")
    failing = runs[(runs.week_start == latest) & (runs.failed == 1)].groupby(["repo", "workflow"]).size()
    causes = [f"{short(repo)} '{wf}' failed {n} time(s) this week"
              for (repo, wf), n in failing.sort_values(ascending=False).head(3).items()]
    return {"triggered": bool(reasons), "date": f"week of {latest}", "title": "CI quality alert",
            "metric_label": "pass rate",
            "quality_score": float(overall.pass_rate_pct) if pd.notna(overall.pass_rate_pct) else 100.0,
            "reasons": reasons,
            "top_findings": causes or insights[insights.severity == "high"].finding.head(3).tolist()}


# ---- charts and HTML -------------------------------------------------------------------------
def make_ci_charts(con, out_dir: Path) -> dict[str, str]:
    charts = {}
    spc = read_table(con, "ci_spc_pchart")
    scopes = ["ALL"] + sorted(s for s in spc.scope.unique() if s != "ALL")
    fig, axes = plt.subplots(len(scopes), 1, figsize=(10, 2.3 * len(scopes)), sharex=True)
    for ax, scope in zip(axes, scopes, strict=True):
        g = spc[spc.scope == scope]
        x = pd.to_datetime(g.week_start)
        ax.plot(x, g.p_pct, color=BLUE, marker="o", ms=3)
        ax.step(x, g.ucl_pct.clip(upper=100), where="mid", color=RED, lw=1, label="UCL / LCL")
        ax.step(x, g.lcl_pct, where="mid", color=RED, lw=1)
        ax.axhline(g.center_pct.iloc[0], color=GREY, lw=1, ls="--", label="centre (baseline)")
        for direction, colour in [("worse", RED), ("better", GREEN)]:
            pts = g[g.direction == direction]
            ax.scatter(pd.to_datetime(pts.week_start), pts.p_pct, color=colour, s=34, zorder=3,
                       label=f"signal: {direction}")
        ax.set_ylabel(f"{'All repos' if scope == 'ALL' else short(scope)}\n% failed")
        ax.set_ylim(0, min(100, max(g.p_pct.max(), g.ucl_pct.max()) * 1.1 + 1))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Weekly CI failure rate with 3-sigma control limits (weeks with < 10 runs not charted)")
    axes[0].legend(loc="upper left", frameon=False, ncol=4, fontsize=8)
    charts["pchart"] = _save(fig, out_dir / "charts" / "ci_p_chart.png")

    par = read_table(con, "workflow_pareto").head(12).iloc[::-1]
    labels = [f"{short(r.repo)}: {r.workflow[:38]}" for r in par.itertuples()]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.barh(labels, par.failures, color=BLUE)
    for y, r in enumerate(par.itertuples()):
        ax.text(r.failures + 0.3, y, f"{r.failure_rate_pct:.0f}% fail · cum {r.cumulative_pct:.0f}%",
                va="center", fontsize=8, color=GREY)
    ax.set(title="Workflows causing the most CI failures (Pareto)", xlabel="failed runs")
    ax.spines[["top", "right"]].set_visible(False)
    charts["pareto"] = _save(fig, out_dir / "charts" / "ci_pareto.png")
    return charts


def write_ci_report(con, cfg: dict, alert: dict, run_info: dict) -> Path:
    out_dir = Path(cfg["paths"]["output_dir"])
    charts = make_ci_charts(con, out_dir)
    runs = read_table(con, "ci_runs")
    summary = read_table(con, "ci_repo_summary")
    overall = summary[summary.scope == "ALL"].iloc[0]
    checks = read_table(con, "ci_check_summary")
    rated = runs[runs.failed.notna()]
    total = int(read_table(con, "raw_ci_runs").run_id.nunique())
    status = "<span class='bad'>ALERT</span>" if alert["triggered"] else "<span class='good'>OK</span>"
    tiles = [
        ("Real CI runs analysed", f"{total:,} · {runs.repo.nunique()} repos"),
        ("Failure rate", f"{overall.failure_rate_pct:.1f}%"),
        ("Recovery time on main", f"{overall.mttr_hours:.0f} h mean · {overall.median_hours:.1f} h median"),
        ("Re-run rate", f"{100 * (rated.run_attempt > 1).mean():.0f}%"),
        ("Records with a data issue", f"{100 * read_table(con, 'ci_run_flags').any_issue.mean():.0f}%"),
        (alert["date"].capitalize(), f"{alert['quality_score']:.0f}% passed {status}"),
    ]
    tiles_html = "".join(f"<div class='tile'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in tiles)
    alert_html = ("<div class='alert'><b>Alert:</b> " + html.escape("; ".join(alert["reasons"])) + "</div>"
                  if alert["triggered"] else "")

    lift = read_table(con, "root_cause_lift").head(10).assign(repo=lambda d: d.repo.map(short))
    incidents = read_table(con, "recovery_incidents").head(10).assign(repo=lambda d: d.repo.map(short))
    flaky = read_table(con, "flaky_workflows").head(10).assign(repo=lambda d: d.repo.map(short))
    models = read_table(con, "ci_model_comparison")
    m = json.loads((out_dir / "model_metrics.json").read_text()) if (out_dir / "model_metrics.json").exists() else {}
    model_html = ""
    if m:
        model_html = (f"<p>Predicts whether a run will fail using only what is known when it starts. "
                      f"{html.escape(m['split'])}. Selected: <b>{html.escape(m['selected_model'])}</b>. "
                      f"Top features: {html.escape(', '.join(list(m['feature_importance'])[:3]))}.</p>"
                      + _table(models[["model", "precision", "recall", "f1", "roc_auc", "pr_auc",
                                       "lift_at_top_10pct", "selected"]]))
    repos = ", ".join(f"<a href='https://github.com/{r}/actions'>{html.escape(short(r))}</a>"
                      for r in cfg["arm_ci"]["repos"])
    meta = (f"run {html.escape(run_info.get('run_id', '-'))} · <b>real data</b>: GitHub Actions runs from "
            f"Arm's open-source repositories ({repos}), {runs.created_at.min()[:10]} to {runs.created_at.max()[:10]}"
            " · personal fields removed at download · <a href='synthetic.html'>validation mode report</a>")
    ins = read_table(con, "insights")[["priority", "severity", "finding", "evidence", "recommended_action"]]
    body = f"""<h2>Findings and recommended actions</h2>{_table(ins)}
<h2>Statistical process control</h2>{_img(charts['pchart'], 'Weekly CI failure rate p-charts')}
<h2>Where failures come from</h2>{_img(charts['pareto'], 'Pareto of failing workflows')}
<h2>Root cause: segments failing more than their repository</h2>{_table(lift)}
<h2>Recovery incidents on the default branch (longest first)</h2>{_table(incidents.astype(object).fillna(''))}
<h2>Re-runs and flaky commits</h2>{_table(flaky)}
<h2>Repository summary</h2>{_table(summary.assign(scope=summary.scope.map(short)).astype(object).fillna(''))}
<h2>Failure-risk model</h2>{model_html}
<h2>Data quality of the source</h2>{_table(checks)}"""
    path = out_dir / "report.html"
    path.write_text(render_page("Arm CI Quality Report", "CI Quality Monitoring: Arm Open-Source Repositories",
                                meta, tiles_html, alert_html, body), encoding="utf-8")
    return path
