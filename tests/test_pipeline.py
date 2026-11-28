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

    # the planted root cause (L2 firmware update) is the top finding and triggers an alert
    top = pd.read_csv(out / "insights.csv").iloc[0]
    assert "scale_error on L2" in top.finding and "firmware" in top.finding
    assert json.loads((out / "alerts.json").read_text())["triggered"] is True

    # second run is incremental: nothing new to load
    assert run(cfg)["files_loaded"] == 0
