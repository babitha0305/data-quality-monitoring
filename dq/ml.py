"""Machine learning: unsupervised anomaly detection and a supervised failure-risk model."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from dq import CHECKS
from dq.config import get_logger, write_table

CATEGORICAL = ["line", "tester", "part_type", "last_event_type"]


def detect_anomalies(raw: pd.DataFrame, row_flags: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """IsolationForest over line-day profiles (failure rate per check + mean test duration)."""
    d = row_flags.assign(duration_s=pd.to_numeric(raw.duration_s, errors="coerce").to_numpy())
    feats = d.groupby(["test_date", "line"]).agg(
        rows=("row_id", "count"), duration_mean=("duration_s", "mean"),
        **{f"{c}_rate": (c, "mean") for c in CHECKS}).reset_index()
    X = feats[[f"{c}_rate" for c in CHECKS] + ["duration_mean"]]
    model = IsolationForest(n_estimators=300, contamination=cfg["ml"]["anomaly_contamination"],
                            random_state=cfg["ml"]["random_state"]).fit(X)
    feats["anomaly_score"] = (-model.score_samples(X)).round(4)      # higher = more unusual
    feats["is_anomaly"] = (model.predict(X) == -1).astype(int)
    # which feature deviates most from its median - a simple explanation for each anomaly
    z = (X - X.median()) / X.std(ddof=0).replace(0, np.nan)
    feats["main_driver"] = z.abs().idxmax(axis=1).str.replace("_rate", "")
    for c in CHECKS:
        feats[f"{c}_rate"] = (100 * feats[f"{c}_rate"]).round(2)
    return feats.sort_values(["is_anomaly", "anomaly_score"], ascending=False)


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


def train_risk_model(row_flags: pd.DataFrame, events: pd.DataFrame, cfg: dict) -> tuple[dict, pd.DataFrame, object]:
    m = cfg["ml"]
    d = build_features(row_flags, events)
    train, test = d[d.test_date < m["train_until"]], d[d.test_date >= m["train_until"]]
    X_train = _matrix(train)
    X_test = _matrix(test, list(X_train.columns))
    model = RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=25, class_weight="balanced",
                                   random_state=m["random_state"], n_jobs=-1).fit(X_train, train.any_fail)
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    metrics = dict(
        train_rows=len(train), test_rows=len(test), split=f"train < {m['train_until']} <= test",
        test_failure_rate=round(float(test.any_fail.mean()), 4),
        roc_auc=round(float(roc_auc_score(test.any_fail, proba)), 3),
        pr_auc=round(float(average_precision_score(test.any_fail, proba)), 3),
        precision_at_0_5=round(float(precision_score(test.any_fail, pred, zero_division=0)), 3),
        recall_at_0_5=round(float(recall_score(test.any_fail, pred, zero_division=0)), 3),
    )
    # feature importance, summed back to the original (pre one-hot) feature
    imp = pd.Series(model.feature_importances_, index=X_train.columns)
    groups = imp.groupby(lambda c: next((g for g in CATEGORICAL if c.startswith(g + "_")), c)).sum()
    metrics["feature_importance"] = {k: round(float(v), 3) for k, v in groups.sort_values(ascending=False).items()}

    # risk ranking per line x tester on unseen days. class_weight="balanced" inflates the
    # scores, so they are a relative ranking (0-100), not calibrated probabilities.
    scored = test.assign(risk_score=proba)
    risk = scored.groupby(["line", "tester"]).agg(
        records=("row_id", "count"), risk_score=("risk_score", "mean"),
        actual_fail_rate=("any_fail", "mean")).reset_index()
    risk[["risk_score", "actual_fail_rate"]] = (100 * risk[["risk_score", "actual_fail_rate"]]).round(2)
    risk = risk.sort_values("risk_score", ascending=False)
    risk["risk_rank"] = np.arange(1, len(risk) + 1)
    return metrics, risk, model


def run_ml(con, raw: pd.DataFrame, row_flags: pd.DataFrame, events: pd.DataFrame, cfg: dict) -> dict:
    log = get_logger()
    anomalies = detect_anomalies(raw, row_flags, cfg)
    write_table(con, "anomalies", anomalies)

    metrics, risk, model = train_risk_model(row_flags, events, cfg)
    write_table(con, "risk_scores", risk)
    out = Path(cfg["paths"]["output_dir"])
    (out / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "models" / "risk_model.joblib")
    (out / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    n_anom = int(anomalies.is_anomaly.sum())
    log.info("ml: %d anomalous line-days | risk model ROC AUC %.3f, PR AUC %.3f (test base rate %.3f)",
             n_anom, metrics["roc_auc"], metrics["pr_auc"], metrics["test_failure_rate"])
    return {"anomalies": n_anom, **{k: v for k, v in metrics.items() if k != "feature_importance"}}
