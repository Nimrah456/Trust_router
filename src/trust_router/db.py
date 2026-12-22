"""PostgreSQL connection and schema initialization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trust_router.config import AppConfig, resolve_path


def get_connection(cfg: AppConfig) -> Any:
    """Open a PostgreSQL connection using psycopg (v3) or psycopg2."""
    dsn = cfg.database.dsn()
    try:
        import psycopg

        return psycopg.connect(dsn)
    except ImportError:
        import psycopg2  # type: ignore

        return psycopg2.connect(dsn)


def init_schema(cfg: AppConfig, schema_path: str | Path = "sql/schema.sql") -> None:
    """Execute schema DDL against PostgreSQL."""
    sql_file = resolve_path(schema_path)
    ddl = sql_file.read_text(encoding="utf-8")
    with get_connection(cfg) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl)
        conn.commit()
    print(f"Initialized PostgreSQL schema from {sql_file}")
