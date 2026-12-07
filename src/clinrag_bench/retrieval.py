from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import psycopg
from psycopg import sql

from clinrag_bench.db import format_vector, set_hnsw_ef_search

PipelineName = Literal["naive_fixed", "clinical_struct", "hybrid_verified"]
RetrievalSource = Literal["dense", "fts", "hybrid"]
_COLS = sql.SQL("chunk_id, COALESCE(nct_id, pmcid, doc_id), section_type, section_path, content")


@dataclass(frozen=True, slots=True)
class RetrievalFilter:
    nct_id: str | None = None
    pmcid: str | None = None
    section_type: str | None = None


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    section_type: str
    section_path: str
    content: str
    score: float
    source: RetrievalSource

    @property
    def citation_tag(self) -> str:
        path = self.section_path
        return f"[{path}]" if path.startswith(f"{self.doc_id}/") else f"[{self.doc_id}/{path}]"


def build_filter_clause(
    pipeline: PipelineName, filters: RetrievalFilter | None = None
) -> tuple[sql.Composed, list[Any]]:
    clauses: list[sql.Composable] = [sql.SQL("pipeline = %s")]
    params: list[Any] = [pipeline]
    for col in ("nct_id", "pmcid", "section_type"):
        val = getattr(filters, col, None)
        if val is not None:
            clauses.append(sql.SQL("{} = %s").format(sql.Identifier(col)))
            params.append(val)
    return sql.SQL(" AND ").join(clauses), params


def _query_chunks(
    conn: psycopg.Connection[Any],
    q: sql.Composed,
    params: list[Any],
    src: RetrievalSource,
    ef: int | None = None,
) -> list[RetrievedChunk]:
    with conn.transaction(), conn.cursor() as cur:
        if ef is not None:
            set_hnsw_ef_search(conn, ef)
        cur.execute(q, params)
        rows = cur.fetchall()
    return [
        RetrievedChunk(str(r[0]), str(r[1]), str(r[2]), str(r[3]), str(r[4]), float(r[5]), src)
        for r in rows
    ]


def retrieve_dense(
    conn: psycopg.Connection[Any],
    vec: Sequence[float],
    pipeline: PipelineName,
    top_k: int = 10,
    filters: RetrievalFilter | None = None,
    ef_search: int = 40,
) -> list[RetrievedChunk]:
    where, wp = build_filter_clause(pipeline, filters)
    lit = format_vector(vec)
    q = sql.SQL(
        "SELECT {c}, 1 - (embedding <=> %s::vector) AS s FROM chunks "
        "WHERE {w} ORDER BY embedding <=> %s::vector LIMIT %s"
    ).format(c=_COLS, w=where)
    return _query_chunks(conn, q, [lit, *wp, lit, top_k], "dense", ef_search)


def retrieve_fts(
    conn: psycopg.Connection[Any],
    query: str,
    pipeline: PipelineName,
    top_k: int = 10,
    filters: RetrievalFilter | None = None,
) -> list[RetrievedChunk]:
    where, wp = build_filter_clause(pipeline, filters)
    q = sql.SQL(
        "SELECT {c}, ts_rank_cd(tsv, websearch_to_tsquery('english', %s)) AS s FROM chunks "
        "WHERE {w} AND tsv @@ websearch_to_tsquery('english', %s) ORDER BY s DESC LIMIT %s"
    ).format(c=_COLS, w=where)
    return _query_chunks(conn, q, [query, *wp, query, top_k], "fts")


def rrf_fuse(
    dense: Sequence[RetrievedChunk], sparse: Sequence[RetrievedChunk], k: int = 60, top_k: int = 10
) -> list[RetrievedChunk]:
    if k <= 0:
        raise ValueError("RRF k must be positive")
    scores: dict[str, float] = {}
    by_id: dict[str, RetrievedChunk] = {}
    for ranked in (dense, sparse):
        for rank, c in enumerate(ranked, start=1):
            scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + 1.0 / (k + rank)
            by_id.setdefault(c.chunk_id, c)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [replace(by_id[cid], score=sc, source="hybrid") for cid, sc in ordered]


def retrieve_hybrid(
    conn: psycopg.Connection[Any],
    query: str,
    vec: Sequence[float],
    pipeline: PipelineName = "clinical_struct",
    top_k: int = 10,
    filters: RetrievalFilter | None = None,
) -> list[RetrievedChunk]:
    cand = max(top_k * 3, 30)
    dense = retrieve_dense(conn, vec, pipeline, cand, filters, ef_search=64)
    return rrf_fuse(dense, retrieve_fts(conn, query, pipeline, cand, filters), k=60, top_k=top_k)
