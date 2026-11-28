"""Runs the SQL analysis layer: every sql/NN_name.sql file becomes table `name`."""
from __future__ import annotations

from dq.config import PROJECT_ROOT, get_logger

SQL_DIR = PROJECT_ROOT / "sql"


def run_sql(con, cfg: dict, sql_dir=SQL_DIR, params: dict | None = None) -> list[str]:
    params = params if params is not None else {"window_days": cfg["event_impact"]["window_days"]}
    built = []
    for path in sorted(sql_dir.glob("*.sql")):
        table = path.stem.split("_", 1)[1]
        query = path.read_text(encoding="utf-8").strip().rstrip(";")
        con.execute(f"DROP TABLE IF EXISTS {table}")
        con.execute(f"CREATE TABLE {table} AS\n{query}", params)
        built.append(table)
    con.commit()
    get_logger().info("sql: built %d tables from %s (%s)", len(built), sql_dir.name, ", ".join(built))
    return built
