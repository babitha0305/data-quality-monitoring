"""Turns metrics into prioritised, actionable findings (root cause -> recommended action)."""
from __future__ import annotations

import pandas as pd

from dq.config import get_logger, has_table, read_table, write_table

ACTIONS = {
    "missing": "Audit the test setup and data-entry routine for {seg}; "
               "make measured_value mandatory at the test station.",
    "scale_error": "Check the unit configuration on {seg}; "
                   "add a range check at source that rejects values above 100 V.",
    "duplicate": "Make uploads idempotent by enforcing a unique test_id at the source system.",
    "invalid_status": "Replace the free-text status field with a PASS/FAIL drop-down at the test station.",
    "outlier": "Inspect sensor calibration and fixture contact for {seg}.",
}
SEVERITY_ORDER = {"high": 0, "medium": 1, "info": 2}


def build_insights(con, cfg: dict) -> pd.DataFrame:
    f: list[dict] = []

    def add(severity, category, finding, evidence, action):
        f.append(dict(severity=severity, category=category, finding=finding, evidence=evidence,
                      recommended_action=action))

    # 1. Maintenance events followed by a jump in a check's failure rate (second data source)
    ev = read_table(con, "event_impact")
    e = cfg["event_impact"]
    ev = ev[(ev.change_pp >= e["min_increase_pp"]) & (ev.rank_for_line_check == 1)
            & (ev.before_rows >= e["min_rows_per_window"]) & (ev.after_rows >= e["min_rows_per_window"])]
    for r in ev.itertuples():
        add("high", "root cause: maintenance event",
            f"{r.check} on {r.line} rose from {r.before_fail_pct:.1f}% to {r.after_fail_pct:.1f}% "
            f"after the {r.event_type.replace('_', ' ')} on {r.event_date} ({r.description}).",
            f"+{r.change_pp:.1f} percentage points, {r.before_rows} rows before vs {r.after_rows} after",
            f"Review or roll back the {r.event_type.replace('_', ' ')} on {r.line}. "
            + ACTIONS[r.check].format(seg=r.line))

    # 2. Segments failing far more often than average
    seg = read_table(con, "root_cause_segments")
    seg = seg[seg.lift_vs_overall >= cfg["root_cause"]["min_lift"]].sort_values("lift_vs_overall", ascending=False)
    for r in seg.itertuples():
        label = f"{r.dimension} {r.segment}"
        add("high" if r.lift_vs_overall >= 2.5 else "medium", "root cause: segment",
            f"{r.check} rate on {label} is {r.fail_rate_pct:.1f}%, {r.lift_vs_overall:.1f}x the overall rate.",
            f"{r.failures} failures; lift {r.lift_vs_overall:.2f}", ACTIONS[r.check].format(seg=label))

    # 3. Statistical process control signals (monitoring phase only)
    spc = read_table(con, "spc_pchart")
    mon = spc[spc.phase == "monitoring"]
    in_control = []
    for scope, g in mon.groupby("scope"):
        bad = g[g.out_of_control == 1]
        if bad.empty:
            in_control.append(scope)
            continue
        name = "Overall process" if scope == "ALL" else scope
        add("high", "process control",
            f"{name} is out of statistical control from {bad.test_date.min()}: "
            f"{len(bad)} of {len(g)} monitoring days signalled.",
            f"defect rate up to {bad.p_pct.max():.1f}% vs centre line {g.center_pct.iloc[0]:.1f}% "
            f"(UCL ~{g.ucl_pct.mean():.1f}%)",
            "Treat as a special cause: investigate what changed on that date before adjusting the process.")
    lines_ok = [s for s in in_control if s != "ALL"]
    if lines_ok:
        add("info", "process control", f"{', '.join(lines_ok)} stayed in statistical control.",
            "no Western Electric rule violations",
            "The problem is local; focus investigation on the lines that signalled.")

    # 4. Process capability of the measurement itself
    cap = read_table(con, "process_capability")
    overall = cap[cap.scope == "ALL"].iloc[0]
    if overall.cpk < cfg["capability"]["target_cpk"]:
        lines = cap[cap.scope != "ALL"]
        add("medium", "process capability",
            f"Measurement process is not capable: Cpk {overall.cpk:.2f} (target {cfg['capability']['target_cpk']}).",
            f"Cp {overall.cp:.2f}; Cpk by line {lines.cpk.min():.2f}-{lines.cpk.max():.2f}; "
            f"~{overall.ppm_out_of_spec:,.0f} PPM out of spec",
            "Reduce measurement variation (fixture, sensor resolution) or review the spec limits with design.")

    # 5. Pareto focus and ML anomaly summary
    par = read_table(con, "pareto")
    top = par[par.cumulative_pct.shift(fill_value=0) < 80]
    add("info", "prioritisation",
        f"{len(top)} of {len(par)} causes account for {top.cumulative_pct.iloc[-1]:.1f}% of failures "
        f"({', '.join(top.check)}).",
        "; ".join(f"{r.check} {r.share_pct}%" for r in top.itertuples()),
        "Prioritise fixes for these causes first (80/20 rule).")
    hits = read_table(con, "anomalies").query("is_anomaly == 1") if has_table(con, "anomalies") else []
    if len(hits):
        by_line = hits.line.value_counts()
        add("info", "machine learning",
            f"IsolationForest flagged {len(hits)} unusual line-days; {by_line.iloc[0]} of them on {by_line.index[0]}.",
            f"most common driver: {hits.main_driver.mode().iloc[0]}",
            "Use the anomaly list as a daily triage queue for engineers.")

    out = pd.DataFrame(f)
    out.insert(0, "priority", out.severity.map(SEVERITY_ORDER))
    out = out.sort_values("priority", kind="stable").reset_index(drop=True)
    out["priority"] = range(1, len(out) + 1)
    write_table(con, "insights", out)
    get_logger().info("insights: %d findings (%d high)", len(out), (out.severity == "high").sum())
    return out
