"""Predict whether a CI run will fail, using only what is known when the run starts.

Features: repository, workflow, trigger event, branch type, time of day / week, and the
workflow's recent history (did its previous run fail, failure rate of its last 10 runs,
hours since its previous run). `run_attempt` is deliberately NOT used: how many times a
run gets retried is only known afterwards, so using it would leak the answer.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from dq.config import get_logger, read_table, write_table
from dq.ml import best_f1_threshold, candidates, classification_metrics

CATEGORICAL = ["repo", "workflow_group", "event", "branch_type"]
NUMERIC = ["prev_failed", "has_history", "fail_rate_last_10", "hours_since_prev", "hour", "weekday"]


def build_features(runs: pd.DataFrame, top_workflows: int) -> pd.DataFrame:
    d = runs[runs.failed.notna()].copy()
    d["ts"] = pd.to_datetime(d.created_at, utc=True)
    d = d.sort_values(["ts", "run_id"]).reset_index(drop=True)
    common = d.groupby(["repo", "workflow"]).size().nlargest(top_workflows).index
    d["workflow_group"] = np.where(pd.MultiIndex.from_frame(d[["repo", "workflow"]]).isin(common),
                                   d.workflow, "other")
    g = d.groupby(["repo", "workflow"])
    prev = g.failed.shift(1)
    d["has_history"] = prev.notna().astype(int)
    d["prev_failed"] = prev.fillna(0)
    d["fail_rate_last_10"] = g.failed.transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean()).fillna(0)
    d["hours_since_prev"] = (d.ts - g.ts.shift(1)).dt.total_seconds().div(3600).fillna(24 * 30).clip(upper=24 * 30)
    d["hour"] = d.ts.dt.hour
    d["weekday"] = d.ts.dt.day_of_week
    d["failed"] = d.failed.astype(int)
    return d


def _matrix(d: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    X = pd.get_dummies(d[CATEGORICAL + NUMERIC], columns=CATEGORICAL, dtype=int)
    return X.reindex(columns=columns, fill_value=0) if columns is not None else X


def train_ci_model(con, cfg: dict) -> dict:
    m = cfg["arm_ci"]["ml"]
    d = build_features(read_table(con, "ci_runs"), m["top_workflows"])
    n = len(d)
    test_start = int(n * (1 - m["test_fraction"]))
    val_start = int(n * (1 - m["test_fraction"] - m["validation_fraction"]))
    fit, val, test = d.iloc[:val_start], d.iloc[val_start:test_start], d.iloc[test_start:]
    train = d.iloc[:test_start]
    cols = list(_matrix(train).columns)

    rows, models = [], {}
    for name, model in candidates(m["random_state"]).items():
        model.fit(_matrix(fit, cols), fit.failed)
        val_proba = model.predict_proba(_matrix(val, cols))[:, 1]
        threshold = best_f1_threshold(val.failed, val_proba)
        val_pr_auc = float(average_precision_score(val.failed, val_proba))
        model.fit(_matrix(train, cols), train.failed)
        proba = model.predict_proba(_matrix(test, cols))[:, 1]
        rows.append(dict(model=name, validation_pr_auc=round(val_pr_auc, 3),
                         **classification_metrics(test.failed.to_numpy(), proba, threshold)))
        models[name] = (model, proba)

    table = pd.DataFrame(rows)
    best = table[table.model != "naive baseline"].sort_values("validation_pr_auc", ascending=False).iloc[0]
    table["selected"] = (table.model == best.model).astype(int)
    write_table(con, "ci_model_comparison", table)

    model, proba = models[best.model]
    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=cols)
    else:
        imp = pd.Series(np.abs(model[-1].coef_[0]), index=cols)
        imp = imp / imp.sum()
    groups = imp.groupby(lambda c: next((g for g in CATEGORICAL if c.startswith(g + "_")), c)).sum()

    scored = test.assign(risk_score=(100 * proba).round(1))
    write_table(con, "ci_risk_scores", scored[["run_id", "repo", "workflow", "event", "branch_type", "created_at",
                                               "risk_score", "failed"]].sort_values("risk_score", ascending=False))
    metrics = dict(
        split=f"time-ordered: fit {len(fit)} runs -> validation {len(val)} -> test {len(test)} "
              f"(test from {test.created_at.iloc[0][:10]})",
        test_failure_rate=round(float(test.failed.mean()), 4), selected_model=best.model,
        **{k: (v.item() if hasattr(v, "item") else v) for k, v in best.items() if k not in ("model", "selected")},
        feature_importance={k: round(float(v), 3) for k, v in groups.sort_values(ascending=False).items()},
    )
    out = Path(cfg["paths"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    get_logger().info("ci model: %s selected | test F1 %.3f, ROC AUC %.3f, PR AUC %.3f, lift@10%% %.2f "
                      "(base rate %.3f)", best.model, best.f1, best.roc_auc, best.pr_auc, best.lift_at_top_10pct,
                      metrics["test_failure_rate"])
    return metrics
