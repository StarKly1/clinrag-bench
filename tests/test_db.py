from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast

import psycopg
import pytest

from clinrag_bench import Settings
from clinrag_bench.db import (
    DEFAULT_MIGRATIONS_DIR,
    apply_migrations,
    connect,
    discover_migrations,
    explain_analyze,
    format_vector,
    parse_explain_plan,
    set_hnsw_ef_search,
)


def test_format_vector_valid_and_errors() -> None:
    assert format_vector([0.5, -1.25, 0.0], expected_dim=3) == "[0.5,-1.25,0]"
    for bad, dim in (([], None), ([0.1, 0.2], 4), ([0.1, math.nan], None), ([math.inf], None)):
        with pytest.raises(ValueError):
            format_vector(bad, expected_dim=dim)


def test_discover_migrations_and_sql_invariants(tmp_path: Path) -> None:
    files = discover_migrations(DEFAULT_MIGRATIONS_DIR)
    assert [path.name for path in files] == ["001_init.sql"]
    ddl = files[0].read_text(encoding="utf-8")
    for token in (
        "CREATE EXTENSION IF NOT EXISTS vector",
        "CREATE TABLE IF NOT EXISTS documents",
        "CREATE TABLE IF NOT EXISTS chunks",
        "vector(768)",
        "USING hnsw (embedding vector_cosine_ops)",
        "USING gin (tsv)",
        "idx_chunks_nct_id",
        "idx_chunks_pmcid",
    ):
        assert token in ddl
    with pytest.raises(FileNotFoundError):
        discover_migrations(tmp_path / "missing")


def test_parse_explain_plan_hnsw_nested() -> None:
    inner = {
        "Node Type": "Index Scan",
        "Index Name": "idx_chunks_embedding_hnsw",
        "Total Cost": 12.0,
        "Actual Rows": 5,
    }
    payload: list[dict[str, Any]] = [
        {
            "Planning Time": 0.42,
            "Execution Time": 1.85,
            "Plan": {"Node Type": "Limit", "Total Cost": 12.5, "Actual Rows": 5, "Plans": [inner]},
        }
    ]
    summary = parse_explain_plan(payload)
    assert summary.uses_hnsw is True
    assert summary.node_types == ("Limit", "Index Scan")
    assert summary.index_names == ("idx_chunks_embedding_hnsw",)
    assert summary.planning_ms == pytest.approx(0.42)
    assert summary.execution_ms == pytest.approx(1.85)
    assert summary.total_cost == pytest.approx(12.5) and summary.actual_rows == 5


def test_parse_explain_plan_seq_scan_and_invalid() -> None:
    summary = parse_explain_plan(
        [{"Plan": {"Node Type": "Seq Scan", "Total Cost": 5.0, "Actual Rows": 1}}]
    )
    assert not summary.uses_hnsw and summary.index_names == ()
    for bad in ([], [{"Planning Time": 0.1}]):
        with pytest.raises(ValueError):
            parse_explain_plan(bad)


def test_set_hnsw_ef_search_rejects_out_of_bounds() -> None:
    dummy_conn = cast(psycopg.Connection[Any], None)
    for bad_ef in (0, 1001):
        with pytest.raises(ValueError, match="ef_search"):
            set_hnsw_ef_search(dummy_conn, bad_ef)


@pytest.mark.integration
def test_migrations_idempotent_and_explain_analyze() -> None:
    settings = Settings()
    vec = format_vector([0.01] * settings.embedding_dim, expected_dim=settings.embedding_dim)
    chunk_row = (
        "chunk-smoke-1",
        "doc-smoke-1",
        "naive_fixed",
        "eligibility",
        "Eligibility Criteria",
        0,
        "Adults aged 18+.",
        4,
        "NCT00000001",
        vec,
    )
    with connect(settings.database_url) as conn:
        apply_migrations(conn)
        assert apply_migrations(conn) == []
        with conn.transaction():
            conn.execute(
                "INSERT INTO documents (doc_id, source, title, nct_id) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (doc_id) DO NOTHING",
                ("doc-smoke-1", "clinicaltrials", "Smoke Study", "NCT00000001"),
            )
            conn.execute(
                "INSERT INTO chunks (chunk_id, doc_id, pipeline, section_type, section_path, "
                "chunk_index, content, token_count, nct_id, embedding) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector) "
                "ON CONFLICT (chunk_id) DO NOTHING",
                chunk_row,
            )
        summary = explain_analyze(
            conn,
            "SELECT chunk_id FROM chunks ORDER BY embedding <=> %s::vector LIMIT 5",
            (vec,),
            ef_search=40,
        )
        assert summary.execution_ms >= 0.0 and len(summary.node_types) >= 1
        with conn.transaction():
            conn.execute("DELETE FROM documents WHERE doc_id = %s", ("doc-smoke-1",))
