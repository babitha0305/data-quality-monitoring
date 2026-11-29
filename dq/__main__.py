"""Command-line interface.

Real data (public CI runs from open-source projects, one analysis per group in config.yaml):
    python -m dq ci-fetch                 download CI runs from the GitHub API into data/ci/<group>/landing
    python -m dq ci-fetch-jobs            download which job/step failed, for failed runs (cached)
    python -m dq ci-run                   analyse every group (incremental: only new downloads are loaded)
    python -m dq ci-run --group embedded-oss   just one group

Validation mode (synthetic data with known ground truth):
    python -m dq generate                 create the synthetic dataset in data/
    python -m dq run [--full-refresh]     run the validation pipeline
"""
from __future__ import annotations

import argparse
import sys

from dq.config import ci_groups, ci_view, get_logger, group_view, load_config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m dq", description="Data quality monitoring pipeline")
    parser.add_argument("--config", help="path to config.yaml (default: project config)")
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("ci-fetch", help="download CI runs from the configured GitHub projects")
    j = sub.add_parser("ci-fetch-jobs", help="download step-level results of failed runs (cached)")
    j.add_argument("--max", type=int, help="maximum API requests per group (default: 50 without a token)")
    c = sub.add_parser("ci-run", help="run the pipeline on the real CI data")
    c.add_argument("--fetch", action="store_true", help="download fresh CI runs first")
    c.add_argument("--full-refresh", action="store_true", help="drop ingested data and reload all files")
    c.add_argument("--skip-ml", action="store_true", help="skip the machine learning step")
    for p in (f, j, c):
        p.add_argument("--group", help="one project group from config.yaml (default: every group, in order)")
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
    groups = [args.group] if getattr(args, "group", None) else ci_groups(cfg) if "ci" in cfg else []
    if args.command == "ci-fetch":
        from dq.ci.fetch import fetch_all
        runs = 0
        for g in groups:
            gv = group_view(cfg, g)
            get_logger(ci_view(gv)).info("----- group %s: %s -----", g, gv["ci"]["title"])
            runs += fetch_all(gv["ci"])["runs"]
        return 0 if runs else 1
    if args.command == "ci-fetch-jobs":
        from dq.ci.fetch import fetch_jobs
        for g in groups:
            gv = group_view(cfg, g)
            get_logger(ci_view(gv)).info("----- group %s: %s -----", g, gv["ci"]["title"])
            fetch_jobs(gv["ci"], max_requests=args.max)
        return 0

    try:
        if args.command == "ci-run":
            from dq.ci.pipeline import run as run_ci
            for g in groups:
                info = run_ci(group_view(cfg, g), full_refresh=args.full_refresh, fetch_first=args.fetch,
                              skip_ml=args.skip_ml)
                if info["status"] != "success":
                    return 1
        else:
            from dq.pipeline import run
            info = run(cfg, full_refresh=args.full_refresh, skip_ml=args.skip_ml)
    except Exception:
        return 1
    return 0 if info["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
