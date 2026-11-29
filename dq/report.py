"""Charts (PNG) and a self-contained HTML quality report generated on every run."""
from __future__ import annotations

import base64
import html
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from dq.config import has_table, read_table  # noqa: E402

BLUE, RED, GREY, ORANGE = "#2563eb", "#dc2626", "#6b7280", "#ea580c"


def _save(fig, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def make_charts(con, out_dir: Path) -> dict[str, str]:
    charts = {}
    daily = read_table(con, "daily_quality")
    events = read_table(con, "maintenance_events")
    d = pd.to_datetime(daily.test_date)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(d, daily.quality_score, color=BLUE, marker="o", ms=3, label="daily quality score")
    ax.plot(d, daily.quality_score_7d_avg, color=GREY, ls="--", label="7-day average")
    for e in events[events.event_type != "calibration"].itertuples():
        ax.axvline(pd.to_datetime(e.event_date), color=ORANGE, alpha=0.6)
        ax.text(pd.to_datetime(e.event_date), ax.get_ylim()[0], f"{e.line} {e.event_type.replace('_', ' ')} ",
                color=ORANGE, fontsize=8, rotation=90, va="bottom", ha="right")
    ax.set(title="Daily data quality score (% of rows passing every check)", ylabel="%")
    ax.legend(loc="lower left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    charts["trend"] = _save(fig, out_dir / "charts" / "quality_trend.png")

    spc = read_table(con, "spc_pchart")
    scopes = list(spc.scope.unique())
    fig, axes = plt.subplots(len(scopes), 1, figsize=(10, 2.3 * len(scopes)), sharex=True)
    for ax, scope in zip(axes, scopes, strict=False):
        g = spc[spc.scope == scope]
        x = pd.to_datetime(g.test_date)
        ax.plot(x, g.p_pct, color=BLUE, marker="o", ms=3)
        ax.step(x, g.ucl_pct, where="mid", color=RED, lw=1, label="UCL / LCL")
        ax.step(x, g.lcl_pct, where="mid", color=RED, lw=1)
        ax.axhline(g.center_pct.iloc[0], color=GREY, lw=1, ls="--", label="centre (baseline)")
        bad = g[g.out_of_control == 1]
        ax.scatter(pd.to_datetime(bad.test_date), bad.p_pct, color=RED, zorder=3, s=28, label="out of control")
        ax.set_ylabel(f"{scope}\n% defective")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("p-chart: daily defective rate with 3-sigma control limits (limits from first 14 days)")
    axes[0].legend(loc="upper left", frameon=False, ncol=3, fontsize=8)
    charts["pchart"] = _save(fig, out_dir / "charts" / "p_chart.png")

    par = read_table(con, "pareto")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(par.check, par.failures, color=BLUE)
    ax2 = ax.twinx()
    ax2.plot(par.check, par.cumulative_pct, color=ORANGE, marker="o")
    ax2.axhline(80, color=GREY, ls=":", lw=1)
    ax2.set_ylim(0, 105)
    ax.set(title="Failures by cause (Pareto)", ylabel="failed rows")
    ax2.set_ylabel("cumulative %")
    for a in (ax, ax2):
        a.spines[["top"]].set_visible(False)
    charts["pareto"] = _save(fig, out_dir / "charts" / "pareto.png")
    return charts


def _table(df: pd.DataFrame) -> str:
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def write_report(con, cfg: dict, alert: dict, run_info: dict) -> Path:
    out_dir = Path(cfg["paths"]["output_dir"])
    charts = make_charts(con, out_dir)
    daily = read_table(con, "daily_quality")
    sigma = read_table(con, "sigma_level")
    insights = read_table(con, "insights")
    cap = read_table(con, "process_capability")
    has_ml = has_table(con, "risk_scores")
    risk = read_table(con, "risk_scores").head(6) if has_ml else None
    metrics_path = out_dir / "model_metrics.json"
    metrics = json.loads(metrics_path.read_text()) if has_ml and metrics_path.exists() else {}
    detection = read_table(con, "detection_validation") if has_table(con, "detection_validation") else None
    evaluation = read_table(con, "model_evaluation") if has_table(con, "model_evaluation") else None

    overall = sigma[sigma.dimension == "overall"].iloc[0]
    total_rows, failed = int(daily["rows"].sum()), int(daily.failed_rows.sum())
    status = ("<span class='bad'>ALERT</span>" if alert["triggered"] else "<span class='good'>OK</span>")
    tiles = [
        ("Records checked", f"{total_rows:,}"),
        ("Rows failing a check", f"{100 * failed / total_rows:.1f}%"),
        ("Sigma level", f"{overall.sigma_level:.2f}σ"),
        ("DPMO", f"{overall.dpmo:,.0f}"),
        ("Latest day", f"{alert['date']}: {alert['quality_score']:.1f}% {status}"),
    ]
    tiles_html = "".join(f"<div class='tile'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in tiles)
    ins = insights[["priority", "severity", "finding", "recommended_action"]]
    alert_html = ("<div class='alert'><b>Alert:</b> " + html.escape("; ".join(alert["reasons"])) + "</div>"
                  if alert["triggered"] else "")
    model_html = "<p class='muted'>Machine learning step skipped.</p>"
    if metrics:
        model_html = (f"<p>Time-based split ({html.escape(metrics['split'])}). Selected model: "
                      f"<b>{html.escape(metrics['selected_model'])}</b>, test F1 <b>{metrics['f1']}</b>, "
                      f"ROC AUC <b>{metrics['roc_auc']}</b>, PR AUC <b>{metrics['pr_auc']}</b> "
                      f"vs base rate {metrics['test_failure_rate']}. "
                      f"Top features: {html.escape(', '.join(list(metrics['feature_importance'])[:3]))}.</p>"
                      + _table(risk))
    eval_html = ""
    if evaluation is not None:
        shown = evaluation.drop(columns=["n", "positives"]).astype(object).fillna("")
        eval_html = ("<h2>Model evaluation vs ground truth</h2><p class='muted'>Every detection method scored at "
                     "the level it works at. Detection delay = days from the fault starting to the first SPC "
                     "signal.</p>" + _table(shown))
    detection_html = ("<h2>Quality check accuracy per rule</h2>" + _table(detection.astype(object).fillna(""))
                      if detection is not None else "")
    meta = (f"run {html.escape(run_info.get('run_id', '-'))} · {run_info.get('files_loaded', 0)} new files "
            "ingested · synthetic engineering test data with injected faults and known ground truth · "
            "<a href='case-study.html'>case study on real CI data</a>")
    body = f"""<h2>Findings and recommended actions</h2>{_table(ins)}
<h2>Quality trend</h2>{_img(charts['trend'], 'Daily quality score trend')}
<h2>Statistical process control</h2>{_img(charts['pchart'], 'p-charts by line')}
<h2>Failures by cause</h2>{_img(charts['pareto'], 'Pareto chart')}
<h2>Sigma level and process capability</h2>{_table(sigma)}<br>{_table(cap)}
<h2>Failure risk model</h2>{model_html}
{eval_html}
{detection_html}"""
    path = out_dir / "report.html"
    path.write_text(render_page("Data Quality Report", "Data Quality Monitoring and Root Cause Analysis",
                                meta, tiles_html, alert_html, body), encoding="utf-8")
    return path


def _img(b64: str, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}">'


STYLE = """
:root { --bg:#f8fafc; --card:#fff; --text:#0f172a; --muted:#64748b; --line:#e2e8f0; --link:#2563eb; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0f172a; --card:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --line:#334155; --link:#93c5fd; }
}
body { margin:0; background:var(--bg); color:var(--text);
  font:15px/1.5 system-ui, -apple-system, Segoe UI, sans-serif; }
main { max-width:1100px; margin:0 auto; padding:24px 16px 48px; }
h1 { margin:0 0 4px; font-size:26px; } h2 { margin:32px 0 10px; font-size:19px; }
a { color:var(--link); }
.muted { color:var(--muted); }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-top:18px; }
.tile { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 14px; }
.k { color:var(--muted); font-size:13px; } .v { font-size:20px; font-weight:600; }
.good { color:#16a34a; } .bad { color:#dc2626; }
.alert { margin-top:16px; padding:12px 14px; border-radius:10px; background:#fee2e2; color:#7f1d1d; }
.disclaimer { margin:8px 0 0; padding:8px 12px; border-left:3px solid var(--line); font-size:13px; }
img { width:100%; background:#fff; border-radius:10px; border:1px solid var(--line); }
.scroll { overflow-x:auto; }
table { border-collapse:collapse; width:100%; background:var(--card); font-size:14px; }
th, td { text-align:left; padding:7px 10px; border-bottom:1px solid var(--line); vertical-align:top; }
th { color:var(--muted); font-weight:600; }
"""


def render_page(title: str, heading: str, meta_html: str, tiles_html: str, alert_html: str, body: str) -> str:
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{STYLE}</style></head><body><main>
<h1>{html.escape(heading)}</h1>
<div class="muted">Generated {generated} · {meta_html}</div>
<div class="tiles">{tiles_html}</div>{alert_html}
{body}
</main></body></html>"""
