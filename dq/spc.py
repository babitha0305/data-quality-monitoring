"""Statistical process control (Six Sigma) metrics.

- p-chart of the daily defective rate, with control limits from a stable baseline period
  (Phase I) and monitoring afterwards (Phase II), stratified by production line.
- Western Electric rules: a point beyond the 3-sigma limits, or a run of N points on one
  side of the centre line (a sustained shift).
- DPMO and sigma level per line and tester.
- Process capability (Cp / Cpk) of the measurement itself, against spec limits.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from dq import CHECKS
from dq.config import get_logger, write_table


def p_chart(daily: pd.DataFrame, baseline_days: int, k: float = 3, run_length: int = 8) -> pd.DataFrame:
    """`daily` has columns test_date, n, defectives (one row per day, any order)."""
    d = daily.sort_values("test_date").reset_index(drop=True).copy()
    base = d.iloc[:baseline_days]
    p_bar = base.defectives.sum() / base.n.sum()
    d["phase"] = np.where(d.index < baseline_days, "baseline", "monitoring")
    d["p"] = d.defectives / d.n
    sigma = np.sqrt(p_bar * (1 - p_bar) / d.n)
    d["center"] = p_bar
    d["ucl"] = p_bar + k * sigma
    d["lcl"] = (p_bar - k * sigma).clip(lower=0)
    d["beyond_limits"] = ((d.p > d.ucl) | (d.p < d.lcl)).astype(int)

    # run rule: length of the current streak on the same side of the centre line
    side = np.sign(d.p - p_bar)
    streak, prev, runs = 0, 0, []
    for s in side:
        streak = streak + 1 if (s == prev and s != 0) else (1 if s != 0 else 0)
        prev = s
        runs.append(streak)
    d["run_rule"] = (np.array(runs) >= run_length).astype(int)
    d["out_of_control"] = ((d.beyond_limits == 1) | (d.run_rule == 1)).astype(int)
    d["signal"] = np.select(
        [d.beyond_limits.eq(1) & d.run_rule.eq(1), d.beyond_limits.eq(1), d.run_rule.eq(1)],
        ["beyond 3-sigma limit + sustained shift", "beyond 3-sigma limit", f"{run_length}+ points on one side"],
        default="")
    return d


def sigma_level(dpmo: float) -> float:
    """Short-term sigma level with the conventional 1.5-sigma shift."""
    dpmo = min(max(dpmo, 0.001), 999_999)
    return NormalDist().inv_cdf(1 - dpmo / 1e6) + 1.5


def capability(values: pd.Series, lsl: float, usl: float) -> dict:
    v = values.dropna()
    mu, sd = v.mean(), v.std(ddof=1)
    out_of_spec = ((v < lsl) | (v > usl)).mean()
    return dict(n=len(v), mean=round(mu, 4), std=round(sd, 4),
                cp=round((usl - lsl) / (6 * sd), 2), cpk=round(min(usl - mu, mu - lsl) / (3 * sd), 2),
                ppm_out_of_spec=round(1e6 * out_of_spec, 0))


def run_spc(con, raw: pd.DataFrame, row_flags: pd.DataFrame, cfg: dict) -> dict:
    s, cap = cfg["spc"], cfg["capability"]
    log = get_logger()

    # 1. p-charts: overall and per line
    charts = []
    scopes = [("ALL", row_flags)] + [(ln, g) for ln, g in row_flags.groupby("line")]
    for scope, g in scopes:
        daily = g.groupby("test_date").agg(n=("row_id", "count"), defectives=("any_fail", "sum")).reset_index()
        c = p_chart(daily, s["baseline_days"], s["sigma_limits"], s["run_rule_length"])
        c.insert(0, "scope", scope)
        charts.append(c)
    chart = pd.concat(charts, ignore_index=True)
    for col in ["p", "center", "ucl", "lcl"]:
        chart[f"{col}_pct"] = (100 * chart.pop(col)).round(3)
    write_table(con, "spc_pchart", chart)

    # 2. DPMO / sigma level per scope (opportunities = units x number of checks)
    rows = []
    for dim, values in [("overall", ["ALL"]), ("line", sorted(row_flags.line.unique())),
                        ("tester", sorted(row_flags.tester.unique()))]:
        for v in values:
            g = row_flags if dim == "overall" else row_flags[row_flags[dim] == v]
            defects = int(g[CHECKS].to_numpy().sum())
            opportunities = len(g) * len(CHECKS)
            dpmo = 1e6 * defects / opportunities
            rows.append(dict(dimension=dim, segment=v, units=len(g), defects=defects, opportunities=opportunities,
                             dpmo=round(dpmo, 0), yield_pct=round(100 * (1 - defects / opportunities), 3),
                             sigma_level=round(sigma_level(dpmo), 2)))
    sigma = pd.DataFrame(rows)
    write_table(con, "sigma_level", sigma)

    # 3. Process capability of clean measurements (rows that passed every check)
    clean = raw.loc[row_flags.any_fail.to_numpy() == 0, ["line", "measured_value"]].copy()
    clean["measured_value"] = pd.to_numeric(clean.measured_value, errors="coerce")
    cap_rows = [dict(scope="ALL", **capability(clean.measured_value, cap["lower_spec"], cap["upper_spec"]))]
    for ln, g in clean.groupby("line"):
        cap_rows.append(dict(scope=ln, **capability(g.measured_value, cap["lower_spec"], cap["upper_spec"])))
    capab = pd.DataFrame(cap_rows)
    capab["meets_target"] = (capab.cpk >= cap["target_cpk"]).astype(int)
    write_table(con, "process_capability", capab)

    overall = sigma.iloc[0]
    ooc = chart[(chart.scope == "ALL") & (chart.out_of_control == 1)]
    log.info("spc: DPMO %.0f | sigma level %.2f | %d out-of-control days (overall) | Cpk %.2f",
             overall.dpmo, overall.sigma_level, len(ooc), capab.cpk.iloc[0])
    return {"dpmo": float(overall.dpmo), "sigma_level": float(overall.sigma_level),
            "out_of_control_days": int(len(ooc)),
            "first_signal": ooc.test_date.min() if len(ooc) else None}
