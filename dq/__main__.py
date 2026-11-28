"""Command-line interface.

    python -m dq generate              create the synthetic dataset in data/
    python -m dq run                   run the pipeline (incremental: only new files are loaded)
    python -m dq run --full-refresh    rebuild everything from scratch
"""
from __future__ import annotations

import argparse
import sys

from dq.config import get_logger, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dq", description="Data quality monitoring pipeline")
    parser.add_argument("--config", help="path to config.yaml (default: project config)")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="generate the synthetic dataset")
    g.add_argument("--rows", type=int, default=20000)
    g.add_argument("--seed", type=int, default=42)
    r = sub.add_parser("run", help="run the pipeline")
    r.add_argument("--full-refresh", action="store_true", help="drop ingested data and reload all files")
    r.add_argument("--skip-ml", action="store_true", help="skip the machine learning step")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    log = get_logger(cfg)
    if args.command == "generate":
        from dq.generate import write
        stats = write(cfg["paths"]["landing_dir"].parent, args.rows, args.seed)
        log.info("generated %(rows)d rows in %(files)d daily files | injected faults: %(injected)s", stats)
        return 0

    from dq.pipeline import run
    try:
        info = run(cfg, full_refresh=args.full_refresh, skip_ml=args.skip_ml)
    except Exception:
        return 1
    return 0 if info["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
