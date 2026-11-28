"""Evaluation of every detection method against the ground truth of injected faults.

Produces one comparable table (`model_evaluation`) with precision, recall, F1, accuracy,
false alarm rate, ROC/PR AUC and - for SPC - detection delay, at the level each method
works at:

    quality checks      record x check
    SPC p-chart         scope-day in the monitoring phase (overall + each line)
    anomaly detection   line-day
    risk model          record on unseen test days (from dq.ml's model comparison)

Ground truth for SPC and anomaly detection: a day "has a special cause" when the injected
systematic fault (the L2 scale error) is present on it. Only available for synthetic data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from dq import CHECKS
from dq.config import get_logger, has_table, read_table, write_table


def binary_metrics(tp: int, fp: int, fn: int, tn: int) -> dict:
    def ratio(a, b):
        return round(a / b, 3) if b else np.nan

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = (round(2 * precision * recall / (precision + recall), 3)
          if precision == precision and recall == recall and (precision + recall) else np.nan)
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1,
                accuracy=ratio(tp + tn, tp + fp + fn + tn), specificity=ratio(tn, tn + fp),
                false_alarm_rate=ratio(fp, fp + tn))


def _counts(truth, pred) -> tuple[int, int, int, int]:
    truth, pred = np.asarray(truth).astype(int), np.asarray(pred).astype(int)
    return (int(((pred == 1) & (truth == 1)).sum()), int(((pred == 1) & (truth == 0)).sum()),
            int(((pred == 0) & (truth == 1)).sum()), int(((pred == 0) & (truth == 0)).sum()))


def check_metrics(row_flags: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Per-check confusion matrix and metrics, plus micro and macro averages."""
    t = truth.set_index("row_id").reindex(row_flags.row_id).fillna(0)
    f = row_flags.set_index("row_id")
    rows = []
    for c in CHECKS:
        tp, fp, fn, tn = _counts(t[c], f[c])
        rows.append(dict(check=c, injected=tp + fn, detected=tp, false_positives=fp, missed=fn,
                         **binary_metrics(tp, fp, fn, tn)))
    out = pd.DataFrame(rows)
    micro = binary_metrics(*(int(out[k].sum()) for k in ["tp", "fp", "fn", "tn"]))
    macro = {k: round(out[k].mean(), 3) for k in ["precision", "recall", "f1", "accuracy", "specificity",
                                                  "false_alarm_rate"]}
    totals = dict(injected=int(out.injected.sum()), detected=int(out.detected.sum()),
                  false_positives=int(out.false_positives.sum()), missed=int(out.missed.sum()))
    extra = pd.DataFrame([dict(check="micro average", **totals, **micro),
                          dict(check="macro average", **totals, **macro)])
    out = pd.concat([out, extra], ignore_index=True)
    return out.astype({k: "Int64" for k in ["tp", "fp", "fn", "tn"]})


def special_cause_days(row_flags: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Ground truth per scope-day: 1 if the injected systematic (scale) fault is present."""
    d = row_flags[["row_id", "test_date", "line"]].merge(truth[["row_id", "scale_error"]], on="row_id")
    by_line = d.groupby(["test_date", "line"]).scale_error.max().reset_index().rename(columns={"line": "scope"})
    overall = d.groupby("test_date").scale_error.max().reset_index().assign(scope="ALL")
    return pd.concat([by_line, overall]).rename(columns={"scale_error": "special_cause"})


def spc_metrics(spc: pd.DataFrame, causes: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    s = spc[spc.phase == "monitoring"].merge(causes, on=["scope", "test_date"], how="left").fillna(
        {"special_cause": 0})
    per_scope = []
    for scope, g in s.groupby("scope"):
        m = binary_metrics(*_counts(g.special_cause, g.out_of_control))
        starts = g[g.special_cause == 1].test_date
        delay = np.nan
        if len(starts):
            hits = g[(g.out_of_control == 1) & (g.test_date >= starts.min())].test_date
            delay = (pd.Timestamp(hits.min()) - pd.Timestamp(starts.min())).days if len(hits) else np.nan
        per_scope.append(dict(scope=scope, days=len(g), fault_days=int(g.special_cause.sum()),
                              detection_delay_days=delay, **m))
    overall = binary_metrics(*_counts(s.special_cause, s.out_of_control))
    delays = [p["detection_delay_days"] for p in per_scope if p["detection_delay_days"] == p["detection_delay_days"]]
    overall["detection_delay_days"] = max(delays) if delays else np.nan
    return overall, pd.DataFrame(per_scope)


def anomaly_metrics(anomalies: pd.DataFrame, causes: pd.DataFrame) -> dict:
    a = anomalies.merge(causes.rename(columns={"scope": "line"}), on=["test_date", "line"], how="left").fillna(
        {"special_cause": 0})
    m = binary_metrics(*_counts(a.special_cause, a.is_anomaly))
    if a.special_cause.nunique() == 2:
        m["roc_auc"] = round(float(roc_auc_score(a.special_cause, a.anomaly_score)), 3)
        m["pr_auc"] = round(float(average_precision_score(a.special_cause, a.anomaly_score)), 3)
    return m


def evaluate(con, row_flags: pd.DataFrame, cfg: dict) -> pd.DataFrame | None:
    truth_path = Path(cfg["paths"]["truth"])
    if not truth_path.exists():
        get_logger().info("evaluate: no ground truth file - skipped")
        return None
    truth = pd.read_csv(truth_path)
    causes = special_cause_days(row_flags, truth)

    checks = check_metrics(row_flags, truth)
    write_table(con, "detection_validation", checks)
    spc_overall, spc_scope = spc_metrics(read_table(con, "spc_pchart"), causes)
    write_table(con, "spc_evaluation", spc_scope)
    has_ml = has_table(con, "anomalies") and has_table(con, "risk_model_comparison")

    micro = checks[checks.check == "micro average"].iloc[0].to_dict()
    rows = [
        dict(component="quality checks", method="5 rule-based checks (micro average)", unit="record x check",
             n=int(micro["tp"] + micro["fp"] + micro["fn"] + micro["tn"]), positives=int(micro["tp"] + micro["fn"]),
             **{k: micro[k] for k in ["precision", "recall", "f1", "accuracy", "false_alarm_rate"]}),
        dict(component="SPC p-chart", method="3-sigma limits + 8-point run rule", unit="scope-day (monitoring)",
             n=int(spc_scope.days.sum()), positives=int(spc_scope.fault_days.sum()),
             **{k: spc_overall[k] for k in ["precision", "recall", "f1", "accuracy", "false_alarm_rate",
                                            "detection_delay_days"]}),
    ]
    summary = (f"evaluate: checks F1 {micro['f1']:.3f} | SPC F1 {spc_overall['f1']:.3f} "
               f"(detection delay {spc_overall['detection_delay_days']} days)")
    if has_ml:
        anom = anomaly_metrics(read_table(con, "anomalies"), causes)
        rows.append(dict(component="anomaly detection", method="IsolationForest on baseline robust z-scores",
                         unit="line-day", n=anom["tp"] + anom["fp"] + anom["fn"] + anom["tn"],
                         positives=anom["tp"] + anom["fn"],
                         **{k: anom.get(k, np.nan) for k in ["precision", "recall", "f1", "accuracy",
                                                             "false_alarm_rate", "roc_auc", "pr_auc"]}))
        models = read_table(con, "risk_model_comparison")
        for r in models.itertuples():
            rows.append(dict(component="risk model", method=r.model + (" (selected)" if r.selected else ""),
                             unit="record (unseen test days)", n=r.tp + r.fp + r.fn + r.tn, positives=r.tp + r.fn,
                             precision=r.precision, recall=r.recall, f1=r.f1, accuracy=r.accuracy,
                             false_alarm_rate=round(r.fp / (r.fp + r.tn), 3) if r.fp + r.tn else np.nan,
                             roc_auc=r.roc_auc, pr_auc=r.pr_auc, lift_at_top_10pct=r.lift_at_top_10pct))
        summary += (f" | anomaly F1 {anom['f1']:.3f} | risk model F1 "
                    f"{float(models[models.selected == 1].f1.iloc[0]):.3f}")
    table = pd.DataFrame(rows)
    write_table(con, "model_evaluation", table)
    get_logger().info(summary)
    return table
