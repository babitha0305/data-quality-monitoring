"""Configuration loading, logging and database helpers shared by every pipeline step."""
from __future__ import annotations

import copy
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Load config.yaml, resolve paths relative to the config file, and apply overrides.

    `overrides` is a nested dict (e.g. {"paths": {"database": "/tmp/x.db"}}); tests use it
    to point the pipeline at a temporary folder.
    """
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for section, values in (overrides or {}).items():
        cfg.setdefault(section, {}).update(copy.deepcopy(values))
    base = path.resolve().parent

    def resolve(paths: dict) -> dict:
        return {k: (Path(v) if Path(v).is_absolute() else base / v) for k, v in paths.items()}

    cfg["paths"] = resolve(cfg["paths"])
    if "arm_ci" in cfg:
        cfg["arm_ci"]["paths"] = resolve(cfg["arm_ci"]["paths"])
    return cfg


def ci_view(cfg: dict) -> dict:
    """Config view for the Arm CI pipeline: same shape as the main config, CI paths swapped in."""
    view = dict(cfg)
    view["paths"] = {**cfg["paths"], **cfg["arm_ci"]["paths"]}
    return view


def get_logger(cfg: dict | None = None) -> logging.Logger:
    """Logger that writes to the console and, when a config is given, to logs/pipeline.log."""
    log = logging.getLogger("dq")
    if not log.handlers:
        log.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        log.addHandler(console)
    if cfg is not None:
        log_file = Path(cfg["paths"]["log_dir"]) / "pipeline.log"
        if not any(getattr(h, "baseFilename", None) == str(log_file) for h in log.handlers):
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(log.handlers[0].formatter)
            log.addHandler(fh)
    return log


@contextmanager
def connect(cfg: dict) -> Iterator[sqlite3.Connection]:
    """Open the warehouse, commit on success, and always close (Windows locks open files)."""
    db = Path(cfg["paths"]["database"])
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def has_table(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def read_table(con: sqlite3.Connection, name: str) -> pd.DataFrame:
    return pd.read_sql_query(f"SELECT * FROM {name}", con)


def write_table(con: sqlite3.Connection, name: str, df: pd.DataFrame) -> None:
    df.to_sql(name, con, if_exists="replace", index=False)
