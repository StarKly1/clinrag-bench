from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, LiteralString, cast

import psycopg
from psycopg import sql

DEFAULT_MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"


@dataclass(frozen=True, slots=True)
class QueryPlanSummary:
    """Structured summary extracted from PostgreSQL `EXPLAIN (ANALYZE, FORMAT JSON)`."""

    node_types: tuple[str, ...]
    index_names: tuple[str, ...]
    uses_hnsw: bool
    planning_ms: float
    execution_ms: float
    total_cost: float
    actual_rows: int
    raw_plan: dict[str, Any]


def format_vector(values: Sequence[float], *, expected_dim: int | None = None) -> str:
    """Format a finite float sequence into a pgvector literal string."""
    if not values:
        raise ValueError("Vector must not be empty")
    if expected_dim is not None and len(values) != expected_dim:
        raise ValueError(f"Expected vector of dim {expected_dim}, got {len(values)}")
    parts: list[str] = []
    for val in values:
        if not math.isfinite(val):
            raise ValueError(f"Vector contains non-finite value: {val!r}")
        parts.append(f"{val:.8g}")
    return "[" + ",".join(parts) + "]"


def discover_migrations(migrations_dir: Path = DEFAULT_MIGRATIONS_DIR) -> list[Path]:
    """Return sorted `.sql` migration files in `migrations_dir`."""
    if not migrations_dir.exists():
        raise FileNotFoundError(f"Migrations directory not found: {migrations_dir}")
    return sorted(migrations_dir.glob("*.sql"))


def connect(database_url: str) -> psycopg.Connection[Any]:
    """Open a synchronous `psycopg` connection."""
    return psycopg.connect(database_url)


def apply_migrations(
    conn: psycopg.Connection[Any],
    migrations_dir: Path = DEFAULT_MIGRATIONS_DIR,
) -> list[str]:
    """Apply unapplied SQL migrations idempotently and return newly applied filenames."""
    files = discover_migrations(migrations_dir)
    applied: list[str] = []
    with conn.transaction(), conn.cursor() as cur:
        cur.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version TEXT PRIMARY KEY, "
            "applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW())"
        )
        cur.execute("SELECT version FROM schema_migrations")
        seen = {str(row[0]) for row in cur.fetchall()}
        for sql_file in files:
            if sql_file.name in seen:
                continue
            cur.execute(sql_file.read_bytes())
            cur.execute("INSERT INTO schema_migrations (version) VALUES (%s)", (sql_file.name,))
            applied.append(sql_file.name)
    return applied


def set_hnsw_ef_search(conn: psycopg.Connection[Any], ef_search: int = 40) -> None:
    """Set transaction-local `hnsw.ef_search` within safe bounds [1, 1000]."""
    if not 1 <= ef_search <= 1000:
        raise ValueError(f"ef_search must be between 1 and 1000, got {ef_search}")
    conn.execute(sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(ef_search)))


def _walk_plan(node: Mapping[str, Any], nodes: list[str], indexes: list[str]) -> None:
    node_type = node.get("Node Type")
    if isinstance(node_type, str):
        nodes.append(node_type)
    index_name = node.get("Index Name")
    if isinstance(index_name, str):
        indexes.append(index_name)
    children = node.get("Plans")
    if isinstance(children, Sequence) and not isinstance(children, str | bytes):
        for child in cast(Sequence[object], children):
            if isinstance(child, Mapping):
                _walk_plan(cast(Mapping[str, Any], child), nodes, indexes)


def parse_explain_plan(payload: Sequence[Mapping[str, Any]]) -> QueryPlanSummary:
    """Parse the JSON array returned by `EXPLAIN (ANALYZE, FORMAT JSON)`."""
    if not payload:
        raise ValueError("EXPLAIN payload is empty")
    root = payload[0]
    plan_obj = root.get("Plan")
    if not isinstance(plan_obj, Mapping):
        raise ValueError("EXPLAIN payload missing 'Plan' object")
    plan = cast(Mapping[str, Any], plan_obj)
    nodes: list[str] = []
    indexes: list[str] = []
    _walk_plan(plan, nodes, indexes)
    return QueryPlanSummary(
        node_types=tuple(nodes),
        index_names=tuple(indexes),
        uses_hnsw=any("hnsw" in name.lower() for name in indexes),
        planning_ms=float(root.get("Planning Time", 0.0)),
        execution_ms=float(root.get("Execution Time", 0.0)),
        total_cost=float(plan.get("Total Cost", 0.0)),
        actual_rows=int(plan.get("Actual Rows", 0)),
        raw_plan=dict(root),
    )


def explain_analyze(
    conn: psycopg.Connection[Any],
    query: LiteralString | sql.Composable,
    params: Sequence[Any] | Mapping[str, Any] | None = None,
    *,
    ef_search: int | None = None,
) -> QueryPlanSummary:
    """Run `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` on a query and return a summary."""
    base = query if isinstance(query, sql.Composable) else sql.SQL(query)
    stmt = sql.SQL("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) ") + base
    with conn.transaction(), conn.cursor() as cur:
        if ef_search is not None:
            set_hnsw_ef_search(conn, ef_search)
        cur.execute(stmt, params)
        row = cur.fetchone()
    if row is None or not isinstance(row[0], Sequence) or isinstance(row[0], str | bytes):
        raise ValueError("Unexpected EXPLAIN result format")
    raw_items = cast(Sequence[object], row[0])
    if not all(isinstance(item, Mapping) for item in raw_items):
        raise ValueError("Unexpected EXPLAIN payload element type")
    return parse_explain_plan(cast(Sequence[Mapping[str, Any]], raw_items))
