from pathlib import Path

from dq.config import connect
from dq.generate import maintenance_events
from dq.ingest import ingest


def _land(cfg, clean_df):
    landing = Path(cfg["paths"]["landing_dir"])
    landing.mkdir(parents=True)
    maintenance_events().to_csv(cfg["paths"]["maintenance_log"], index=False)
    a, b = clean_df.iloc[:30].copy(), clean_df.iloc[30:].copy()
    b["test_date"] = "2026-10-02"
    a.to_csv(landing / "test_log_2026-10-01.csv", index=False)
    b.to_csv(landing / "test_log_2026-10-02.csv", index=False)
    return landing


def test_incremental_load_skips_already_loaded_files(cfg, clean_df):
    _land(cfg, clean_df)
    with connect(cfg) as con:
        first = ingest(con, cfg)
        second = ingest(con, cfg)
        assert (first["loaded"], first["rows_loaded"]) == (2, 60)
        assert (second["loaded"], second["skipped"]) == (0, 2)
        assert con.execute("SELECT COUNT(*) FROM raw_test_log").fetchone()[0] == 60


def test_changed_file_replaces_old_version(cfg, clean_df):
    landing = _land(cfg, clean_df)
    with connect(cfg) as con:
        ingest(con, cfg)
        clean_df.iloc[:10].to_csv(landing / "test_log_2026-10-01.csv", index=False)   # re-delivered, shorter
        assert ingest(con, cfg)["loaded"] == 1
        assert con.execute("SELECT COUNT(*) FROM raw_test_log").fetchone()[0] == 40


def test_file_breaking_contract_is_quarantined(cfg, clean_df):
    landing = _land(cfg, clean_df)
    clean_df.drop(columns=["status"]).to_csv(landing / "test_log_2026-10-03.csv", index=False)
    with connect(cfg) as con:
        stats = ingest(con, cfg)
        assert (stats["loaded"], stats["rejected"]) == (2, 1)
        status = con.execute("SELECT status FROM ingestion_log WHERE file_name LIKE '%10-03%'").fetchone()[0]
        assert status == "rejected"
