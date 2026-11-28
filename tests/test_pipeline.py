"""End-to-end: generate a small dataset, run the whole pipeline, check the outputs."""
import json
from pathlib import Path

import pandas as pd

from dq.generate import write
from dq.pipeline import run


def test_full_pipeline_end_to_end(cfg):
    write(Path(cfg["paths"]["landing_dir"]).parent, n=3000, seed=7)
    info = run(cfg)
    out = Path(cfg["paths"]["output_dir"])

    assert info["status"] == "success" and info["files_loaded"] == 30
    for name in ["daily_quality", "pareto", "root_cause_segments", "spc_pchart", "sigma_level",
                 "insights", "anomalies", "risk_scores", "pipeline_runs"]:
        assert (out / f"{name}.csv").exists(), name
    assert (out / "report.html").stat().st_size > 10_000

    # every injected fault is found, with no false alarms
    det = pd.read_csv(out / "detection_validation.csv")
    assert (det.recall == 1).all() and (det.precision == 1).all()

    # every detection method is scored against ground truth
    ev = pd.read_csv(out / "model_evaluation.csv").set_index("component")
    assert {"quality checks", "SPC p-chart", "anomaly detection", "risk model"} <= set(ev.index)
    # only ~30 records per line-day in this small dataset, so control limits are wide: SPC catches
    # most (not all) fault days here, versus 100% on the full 20,400-record dataset
    assert ev.loc["SPC p-chart", "recall"] > 0.5 and ev.loc["SPC p-chart", "false_alarm_rate"] < 0.1
    assert ev.loc["anomaly detection", "roc_auc"] > 0.8
    assert len(pd.read_csv(out / "risk_model_comparison.csv")) == 3

    # the planted root cause (L2 firmware update) is the top finding and triggers an alert
    top = pd.read_csv(out / "insights.csv").iloc[0]
    assert "scale_error on L2" in top.finding and "firmware" in top.finding
    assert json.loads((out / "alerts.json").read_text())["triggered"] is True

    # second run is incremental: nothing new to load
    assert run(cfg)["files_loaded"] == 0


def test_pipeline_runs_without_ml_or_ground_truth(cfg):
    data = Path(cfg["paths"]["landing_dir"]).parent
    write(data, n=2000, seed=3)
    (data / "truth.csv").unlink()              # like real data: no ground truth
    info = run(cfg, skip_ml=True)
    out = Path(cfg["paths"]["output_dir"])
    assert info["status"] == "success"
    assert not (out / "model_evaluation.csv").exists() and not (out / "anomalies.csv").exists()
    assert "Machine learning step skipped" in (out / "report.html").read_text(encoding="utf-8")
