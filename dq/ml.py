"""Machine learning: unsupervised anomaly detection and a supervised failure-risk model.

Anomaly detection
    IsolationForest over line-day profiles. Each feature is expressed as a robust z-score
    against that line's own baseline period (median / MAD of the first `baseline_days`),
    so rare checks whose rates are noisy on small daily counts do not dominate.

Risk model
    Three candidates (naive baseline, logistic regression, random forest) are compared on a
    time-based split: fit on early days, choose the model and its decision threshold on a
    validation window, then refit and report on later, unseen test days.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dq import CHECKS
from dq.config import get_logger, write_table

CATEGORICAL = ["line", "tester", "part_type", "last_event_type"]
FEATURES = [f"{c}_rate" for c in CHECKS] + ["duration_mean"]


# ---- anomaly detection ---------------------------------------------------------------------
def line_day_features(raw: pd.DataFrame, row_flags: pd.DataFrame) -> pd.DataFrame:
    d = row_flags.assign(duration_s=pd.to_numeric(raw.duration_s, errors="coerce").to_numpy())
    return d.groupby(["test_date", "line"]).agg(
        rows=("row_id", "count"), duration_mean=("duration_s", "mean"),
        **{f"{c}_rate": (c, "mean") for c in CHECKS}).reset_index()


def baseline_z(feats: pd.DataFrame, baseline_days: int) -> pd.DataFrame:
    """Robust z-score of every feature against each line's own baseline (median / MAD)."""
    base_dates = sorted(feats.test_date.unique())[:baseline_days]
    z = feats[FEATURES].astype(float).copy()
    for _, g in feats.groupby("line"):
        base = g[g.test_date.isin(base_dates)][FEATURES]
        med = base.median()
        spread = (base - med).abs().median() * 1.4826
        spread = spread.where(spread > 0, base.std(ddof=0)).replace(0, 1e-6)
        z.loc[g.index] = ((g[FEATURES] - med) / spread).clip(-20, 20)
    return z


def detect_anomalies(raw: pd.DataFrame, row_flags: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    feats = line_day_features(raw, row_flags)
    z = baseline_z(feats, cfg["spc"]["baseline_days"])
    model = IsolationForest(n_estimators=300, contamination=cfg["ml"]["anomaly_contamination"],
                            random_state=cfg["ml"]["random_state"]).fit(z)
    feats["anomaly_score"] = (-model.score_samples(z)).round(4)      # higher = more unusual
    feats["is_anomaly"] = (model.predict(z) == -1).astype(int)
    feats["main_driver"] = z.abs().idxmax(axis=1).str.replace("_rate", "")   # largest deviation
    feats["main_driver_z"] = z.abs().max(axis=1).round(1)
    for c in CHECKS:
        feats[f"{c}_rate"] = (100 * feats[f"{c}_rate"]).round(2)
    feats["duration_mean"] = feats.duration_mean.round(2)
    return feats.sort_values(["is_anomaly", "anomaly_score"], ascending=False)


# ---- risk model ----------------------------------------------------------------------------
def build_features(row_flags: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Per-record features known *before* the test result: where, who, what, and maintenance history."""
    d = row_flags[["row_id", "test_date", "line", "tester", "part_type", "any_fail"]].copy()
    d["date"] = pd.to_datetime(d.test_date)
    ev = events.assign(date=pd.to_datetime(events.event_date))[["line", "date", "event_type"]]
    d = pd.merge_asof(d.sort_values("date"), ev.sort_values("date").rename(columns={"date": "event_dt"}),
                      left_on="date", right_on="event_dt", by="line", direction="backward")
    d["days_since_event"] = (d.date - d.event_dt).dt.days.fillna(30)
    d["last_event_type"] = d.event_type.fillna("none")
    d["day_of_week"] = d.date.dt.day_of_week
    return d.sort_values("row_id").reset_index(drop=True)


def _matrix(d: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    X = pd.get_dummies(d[CATEGORICAL + ["days_since_event", "day_of_week"]], columns=CATEGORICAL, dtype=int)
    return X.reindex(columns=columns, fill_value=0) if columns is not None else X


def candidates(seed: int) -> dict:
    return {
        "naive baseline": DummyClassifier(strategy="prior"),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression(
            class_weight="balanced", max_iter=2000)),
        "random forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=25,
                                                class_weight="balanced", random_state=seed, n_jobs=-1),
    }


def best_f1_threshold(y, proba) -> float:
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.argmax(f1[:-1])]) if len(t) else 0.5


def classification_metrics(y, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    single_class = len(np.unique(proba)) == 1
    # ranking quality: failure rate among the 10% highest-risk records vs the overall rate
    y = np.asarray(y)
    top = np.argsort(-proba, kind="stable")[: max(1, len(y) // 10)]
    precision_top = float(y[top].mean()) if not single_class else float(y.mean())
    return dict(
        precision_at_top_10pct=round(precision_top, 3),
        lift_at_top_10pct=round(precision_top / y.mean(), 2) if y.mean() else np.nan,
        threshold=round(threshold, 3),
        precision=round(float(precision_score(y, pred, zero_division=0)), 3),
        recall=round(float(recall_score(y, pred, zero_division=0)), 3),
        f1=round(float(f1_score(y, pred, zero_division=0)), 3),
        accuracy=round(float(accuracy_score(y, pred)), 3),
        balanced_accuracy=round(float(balanced_accuracy_score(y, pred)), 3),
        roc_auc=0.5 if single_class else round(float(roc_auc_score(y, proba)), 3),
        pr_auc=round(float(average_precision_score(y, proba)), 3),
        tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
    )


def train_risk_model(row_flags: pd.DataFrame, events: pd.DataFrame, cfg: dict
                     ) -> tuple[dict, pd.DataFrame, object, pd.DataFrame]:
    m = cfg["ml"]
    d = build_features(row_flags, events)
    train, test = d[d.test_date < m["train_until"]], d[d.test_date >= m["train_until"]]
    val_start = sorted(train.test_date.unique())[-m["validation_days"]]
    fit, val = train[train.test_date < val_start], train[train.test_date >= val_start]
    cols = list(_matrix(train).columns)

    comparison = []
    for name, model in candidates(m["random_state"]).items():
        # 1. choose the decision threshold on the validation window (never on test data)
        model.fit(_matrix(fit, cols), fit.any_fail)
        val_proba = model.predict_proba(_matrix(val, cols))[:, 1]
        threshold = best_f1_threshold(val.any_fail, val_proba)
        val_pr_auc = float(average_precision_score(val.any_fail, val_proba))
        # 2. refit on all training days, evaluate once on the unseen test days
        model.fit(_matrix(train, cols), train.any_fail)
        proba = model.predict_proba(_matrix(test, cols))[:, 1]
        comparison.append(dict(model=name, validation_pr_auc=round(val_pr_auc, 3),
                               **classification_metrics(test.any_fail.to_numpy(), proba, threshold),
                               _model=model, _proba=proba))

    best = max((c for c in comparison if c["model"] != "naive baseline"), key=lambda c: c["validation_pr_auc"])
    model, proba = best["_model"], best["_proba"]
    table = pd.DataFrame([{k: v for k, v in c.items() if not k.startswith("_")} for c in comparison])
    table["selected"] = (table.model == best["model"]).astype(int)

    if hasattr(model, "feature_importances_"):
        imp = pd.Series(model.feature_importances_, index=cols)
    else:
        imp = pd.Series(np.abs(model[-1].coef_[0]), index=cols)
        imp = imp / imp.sum()
    groups = imp.groupby(lambda c: next((g for g in CATEGORICAL if c.startswith(g + "_")), c)).sum()

    metrics = dict(
        split=f"fit < {val_start} <= validation < {m['train_until']} <= test",
        fit_rows=len(fit), validation_rows=len(val), test_rows=len(test),
        test_failure_rate=round(float(test.any_fail.mean()), 4),
        selected_model=best["model"],
        **{k: v for k, v in best.items() if not k.startswith("_") and k != "model"},
        feature_importance={k: round(float(v), 3) for k, v in groups.sort_values(ascending=False).items()},
        comparison=table.drop(columns="selected").to_dict(orient="records"),
    )

    # risk ranking per line x tester on unseen days. class_weight="balanced" inflates the
    # scores, so they are a relative ranking (0-100), not calibrated probabilities.
    scored = test.assign(risk_score=proba)
    risk = scored.groupby(["line", "tester"]).agg(
        records=("row_id", "count"), risk_score=("risk_score", "mean"),
        actual_fail_rate=("any_fail", "mean")).reset_index()
    risk[["risk_score", "actual_fail_rate"]] = (100 * risk[["risk_score", "actual_fail_rate"]]).round(2)
    risk = risk.sort_values("risk_score", ascending=False)
    risk["risk_rank"] = np.arange(1, len(risk) + 1)
    return metrics, risk, model, table


def run_ml(con, raw: pd.DataFrame, row_flags: pd.DataFrame, events: pd.DataFrame, cfg: dict) -> dict:
    log = get_logger()
    anomalies = detect_anomalies(raw, row_flags, cfg)
    write_table(con, "anomalies", anomalies)

    metrics, risk, model, comparison = train_risk_model(row_flags, events, cfg)
    write_table(con, "risk_scores", risk)
    write_table(con, "risk_model_comparison", comparison)
    out = Path(cfg["paths"]["output_dir"])
    (out / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "models" / "risk_model.joblib")
    (out / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    n_anom = int(anomalies.is_anomaly.sum())
    log.info("ml: %d anomalous line-days | risk model: %s selected, test F1 %.3f, ROC AUC %.3f, PR AUC %.3f "
             "(base rate %.3f)", n_anom, metrics["selected_model"], metrics["f1"], metrics["roc_auc"],
             metrics["pr_auc"], metrics["test_failure_rate"])
    return {"anomalies": n_anom, "selected_model": metrics["selected_model"], "f1": metrics["f1"],
            "roc_auc": metrics["roc_auc"], "pr_auc": metrics["pr_auc"]}
