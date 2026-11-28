"""Command-line interface.

Real data (Arm open-source CI runs):
    python -m dq ci-fetch                 download CI runs from the GitHub API into data/arm_ci/landing
    python -m dq ci-run                   analyse them (incremental: only new downloads are loaded)
    python -m dq ci-run --fetch           download, then analyse

Validation mode (synthetic data with known ground truth):
    python -m dq generate                 create the synthetic dataset in data/
    python -m dq run [--full-refresh]     run the validation pipeline
"""
from __future__ import annotations

import argparse
import sys

from dq.config import ci_view, get_logger, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dq", description="Data quality monitoring pipeline")
    parser.add_argument("--config", help="path to config.yaml (default: project config)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ci-fetch", help="download CI runs from Arm's GitHub repositories")
    c = sub.add_parser("ci-run", help="run the pipeline on the real Arm CI data")
    c.add_argument("--fetch", action="store_true", help="download fresh CI runs first")
    c.add_argument("--full-refresh", action="store_true", help="drop ingested data and reload all files")
    c.add_argument("--skip-ml", action="store_true", help="skip the machine learning step")
    g = sub.add_parser("generate", help="generate the synthetic validation dataset")
    g.add_argument("--rows", type=int, default=20000)
    g.add_argument("--seed", type=int, default=42)
    r = sub.add_parser("run", help="run the validation pipeline on synthetic data")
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
    if args.command == "ci-fetch":
        from dq.ci.fetch import fetch_all
        get_logger(ci_view(cfg))
        return 0 if fetch_all(cfg["arm_ci"])["runs"] else 1

    try:
        if args.command == "ci-run":
            from dq.ci.pipeline import run as run_ci
            info = run_ci(cfg, full_refresh=args.full_refresh, fetch_first=args.fetch, skip_ml=args.skip_ml)
        else:
            from dq.pipeline import run
            info = run(cfg, full_refresh=args.full_refresh, skip_ml=args.skip_ml)
    except Exception:
        return 1
    return 0 if info["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
