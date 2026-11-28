"""Incremental ingestion of daily landing files into the SQLite warehouse.

Each run loads only files that are new or whose content changed (tracked by a SHA-256
hash in the `ingestion_log` table), so re-running the pipeline is safe (idempotent).
Files that break the data contract are logged as `rejected` and not loaded.
"""
from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from dq.config import get_logger, write_table
from dq.validate import validate_frame

RAW_TABLE = "raw_test_log"


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _ensure_tables(con) -> None:
    con.execute("""CREATE TABLE IF NOT EXISTS ingestion_log (
        file_name TEXT PRIMARY KEY, file_hash TEXT, rows INTEGER,
        status TEXT, message TEXT, loaded_at TEXT)""")


def ingest(con, cfg: dict, full_refresh: bool = False, table: str = RAW_TABLE, validator=validate_frame,
           load_reference: bool = True, hint: str = "python -m dq generate") -> dict:
    """Load new or changed landing files into `table`, rejecting files that fail `validator`."""
    log = get_logger()
    if full_refresh:
        con.execute(f"DROP TABLE IF EXISTS {table}")
        con.execute("DROP TABLE IF EXISTS ingestion_log")
    _ensure_tables(con)

    seen = dict(con.execute("SELECT file_name, file_hash FROM ingestion_log").fetchall())
    files = sorted(Path(cfg["paths"]["landing_dir"]).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no landing files in {cfg['paths']['landing_dir']} - run `{hint}` first")

    stats = {"files_seen": len(files), "loaded": 0, "skipped": 0, "rejected": 0, "rows_loaded": 0}
    raw_exists = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None
    for f in files:
        digest = _hash(f)
        if seen.get(f.name) == digest:
            stats["skipped"] += 1
            continue
        df = pd.read_csv(f)
        errors = validator(df, cfg)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        if errors:
            log.error("REJECTED %s: %s", f.name, "; ".join(errors))
            con.execute("INSERT OR REPLACE INTO ingestion_log VALUES (?,?,?,?,?,?)",
                        (f.name, digest, len(df), "rejected", "; ".join(errors), now))
            stats["rejected"] += 1
            continue
        df["source_file"] = f.name
        if raw_exists:   # a changed file replaces its earlier version
            con.execute(f"DELETE FROM {table} WHERE source_file = ?", (f.name,))
        df.to_sql(table, con, if_exists="append", index=False)
        raw_exists = True
        con.execute("INSERT OR REPLACE INTO ingestion_log VALUES (?,?,?,?,?,?)",
                    (f.name, digest, len(df), "loaded", "", now))
        stats["loaded"] += 1
        stats["rows_loaded"] += len(df)
    con.commit()

    if load_reference:   # reference data: maintenance log is small, so it is fully reloaded each run
        write_table(con, "maintenance_events", pd.read_csv(cfg["paths"]["maintenance_log"]))

    log.info("ingest: %(files_seen)d files seen | %(loaded)d loaded | %(skipped)d unchanged | "
             "%(rejected)d rejected | %(rows_loaded)d new rows", stats)
    return stats


def load_raw(con) -> pd.DataFrame:
    """All ingested rows in arrival order (row_id), which the duplicate check relies on."""
    return pd.read_sql_query(f"SELECT * FROM {RAW_TABLE} ORDER BY row_id", con)
