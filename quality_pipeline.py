"""Data quality monitoring pipeline: load -> check -> save -> report.

Row-level checks flag each failure, results are aggregated per day and per segment,
written to SQLite (and CSVs for Power BI), and failures are ranked by cause (Pareto).
"""
import sqlite3
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = "data/test_log_raw.csv"
TRUTH = "data/truth.csv"
DB = "output/quality.db"
VALID_STATUS = {"PASS", "FAIL"}
CHECKS = ["missing", "duplicate", "invalid_status", "scale_error", "outlier"]


def load(path=RAW):
    return pd.read_csv(path, parse_dates=["test_date"])


def run_checks(df):
    """Return a row-level 0/1 flag per check."""
    f = pd.DataFrame(index=df.index)
    f["missing"] = df.measured_value.isna()
    f["duplicate"] = df.duplicated(subset=["test_id"], keep="first")
    f["invalid_status"] = ~df.status.isin(VALID_STATUS)
    f["scale_error"] = df.measured_value > 100          # volts logged in mV
    ok = df.measured_value.where(~f.scale_error)
    med = ok.median()
    mad = (ok - med).abs().median() * 1.4826            # robust spread
    f["outlier"] = ((ok - med).abs() / mad > 8) & ~f.scale_error
    return f.astype(int)


def summarise(df, flags):
    d = pd.concat([df[["row_id", "test_date", "line", "tester"]], flags], axis=1)
    d["any_fail"] = (flags.sum(axis=1) > 0).astype(int)

    # daily trend and quality score (% of rows passing every check)
    daily = d.groupby("test_date").agg(rows=("row_id", "count"), failed_rows=("any_fail", "sum"),
                                       **{c: (c, "sum") for c in CHECKS}).reset_index()
    daily["quality_score"] = (100 * (1 - daily.failed_rows / daily.rows)).round(2)

    # long results table: one row per day x check
    results = daily.melt(id_vars=["test_date", "rows"], value_vars=CHECKS, var_name="check", value_name="check_failures")
    results["fail_rate_pct"] = (100 * results.check_failures / results.rows).round(3)

    # Pareto of failures by cause
    pareto = d[CHECKS].sum().sort_values(ascending=False).rename("failures").reset_index().rename(columns={"index": "check"})
    pareto["share_pct"] = (100 * pareto.failures / pareto.failures.sum()).round(1)
    pareto["cumulative_pct"] = pareto.share_pct.cumsum().round(1)

    # root-cause segments: failure rate per check by line and tester, plus lift vs overall
    rows = []
    for c in CHECKS:
        overall = d[c].mean()
        for dim in ["line", "tester"]:
            g = d.groupby(dim)[c].agg(["sum", "mean"]).reset_index()
            for _, r in g.iterrows():
                rows.append(dict(check=c, dimension=dim, segment=r[dim], failures=int(r["sum"]),
                                 fail_rate_pct=round(100 * r["mean"], 2),
                                 lift_vs_overall=round(r["mean"] / overall, 2) if overall else np.nan))
    segments = pd.DataFrame(rows)
    return d, daily, results, pareto, segments


def validate(flags, truth_path=TRUTH):
    t = pd.read_csv(truth_path)
    out = []
    for c in CHECKS:
        tp = int(((flags[c] == 1) & (t[c] == 1)).sum()); fp = int(((flags[c] == 1) & (t[c] == 0)).sum())
        fn = int(((flags[c] == 0) & (t[c] == 1)).sum())
        out.append(dict(check=c, injected=int(t[c].sum()), detected=tp, false_positives=fp, missed=fn,
                        precision=round(tp / (tp + fp), 3) if tp + fp else np.nan,
                        recall=round(tp / (tp + fn), 3) if tp + fn else np.nan))
    return pd.DataFrame(out)


def save(daily, results, pareto, segments, validation):
    with sqlite3.connect(DB) as con:
        for name, t in [("daily_quality", daily), ("quality_results", results), ("pareto", pareto),
                        ("root_cause_segments", segments), ("detection_validation", validation)]:
            t.to_sql(name, con, if_exists="replace", index=False)
            t.to_csv(f"output/{name}.csv", index=False)


def plot(daily, pareto):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(daily.test_date, daily.quality_score, marker="o", ms=3)
    ax[0].set(title="Daily data quality score (%)", ylabel="% rows passing all checks"); ax[0].tick_params(axis="x", rotation=45)
    ax[1].bar(pareto.check, pareto.failures); ax[1].set(title="Failures by cause (Pareto)", ylabel="failed rows")
    a2 = ax[1].twinx(); a2.plot(pareto.check, pareto.cumulative_pct, color="C1", marker="o"); a2.set_ylim(0, 105); a2.set_ylabel("cumulative %")
    ax[1].tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig("output/quality_overview.png", dpi=130)


def main():
    df = load()
    flags = run_checks(df)
    d, daily, results, pareto, segments = summarise(df, flags)
    validation = validate(flags)
    save(daily, results, pareto, segments, validation)
    plot(daily, pareto)
    print(f"rows: {len(df)} | rows failing any check: {int(d.any_fail.sum())} ({100*d.any_fail.mean():.1f}%)")
    print("\nPareto:\n", pareto.to_string(index=False))
    print("\nDetection vs injected faults:\n", validation.to_string(index=False))
    print("\nTop root-cause segments (lift >= 2):\n", segments[(segments.lift_vs_overall >= 2)].sort_values("lift_vs_overall", ascending=False).to_string(index=False))
    print("\nQuality score first/last 5 days:", daily.quality_score.head(5).tolist(), daily.quality_score.tail(5).tolist())


if __name__ == "__main__":
    main()
