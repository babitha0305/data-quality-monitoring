"""Automatic alerting on the latest day's results.

Always writes output/alerts.json and logs a warning. If the environment variable
DQ_WEBHOOK_URL is set (a Microsoft Teams or Slack incoming webhook), the alert is posted there.
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from dq.config import get_logger, read_table


def evaluate(con, cfg: dict) -> dict:
    daily = read_table(con, "daily_quality").sort_values("test_date")
    spc = read_table(con, "spc_pchart")
    insights = read_table(con, "insights")
    latest = daily.iloc[-1]
    day = latest.test_date
    reasons = []

    if latest.quality_score < cfg["alerts"]["min_quality_score"]:
        reasons.append(f"quality score {latest.quality_score:.1f}% is below the "
                       f"{cfg['alerts']['min_quality_score']:.0f}% threshold")
    today = spc[(spc.test_date == day) & (spc.out_of_control == 1)]
    for r in today.itertuples():
        reasons.append(f"{'overall' if r.scope == 'ALL' else r.scope} out of control ({r.signal})")

    return {
        "triggered": bool(reasons),
        "date": day,
        "quality_score": float(latest.quality_score),
        "reasons": reasons,
        "top_findings": insights[insights.severity == "high"].finding.head(3).tolist(),
    }


def _message(alert: dict) -> str:
    lines = [f"{alert.get('title', 'Data quality alert')} for {alert['date']} "
             f"({alert.get('metric_label', 'quality score')} {alert['quality_score']:.1f}%)"]
    lines += [f"- {r}" for r in alert["reasons"]]
    if alert["top_findings"]:
        lines.append("Likely causes:")
        lines += [f"- {f}" for f in alert["top_findings"]]
    return "\n".join(lines)


def send(alert: dict, cfg: dict) -> dict:
    log = get_logger()
    Path(cfg["paths"]["output_dir"]).mkdir(parents=True, exist_ok=True)
    (Path(cfg["paths"]["output_dir"]) / "alerts.json").write_text(json.dumps(alert, indent=2), encoding="utf-8")
    if not alert["triggered"]:
        log.info("alerts: no alert for %s", alert["date"])
        return alert
    log.warning("ALERT: %s", _message(alert).replace("\n", " | "))

    url = os.environ.get("DQ_WEBHOOK_URL")
    if url:
        body = json.dumps({"text": _message(alert)}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                log.info("alerts: webhook delivered (HTTP %s)", resp.status)
                alert["delivered"] = True
        except Exception as exc:   # alerting must never crash the pipeline
            log.error("alerts: webhook failed: %s", exc)
            alert["delivered"] = False
    return alert
