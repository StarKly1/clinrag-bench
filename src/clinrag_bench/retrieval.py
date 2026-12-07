from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import psycopg
from psycopg import sql

from clinrag_bench.db import format_vector, set_hnsw_ef_search

PipelineName = Literal["naive_fixed", "clinical_struct", "hybrid_verified"]
RetrievalSource = Literal["dense", "fts", "hybrid"]
_COLS = sql.SQL("chunk_id, COALESCE(nct_id, pmcid, doc_id), section_type, section_path, content")
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_NCT_RE = re.compile(r"\bNCT\d{8}\b", re.IGNORECASE)
_PMC_RE = re.compile(r"\bPMC\d+\b", re.IGNORECASE)
_FTS_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "who",
        "with",
    }
)


def build_fts_or_query(query: str) -> str:
    """Convert a natural-language clinical question into an OR-joined websearch tsquery string."""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in _FTS_TOKEN_RE.findall(query):
        low = tok.lower()
        if low in _FTS_STOPWORDS or (len(low) < 2 and not low.isdigit()) or low in seen:
            continue
        seen.add(low)
        terms.append(tok)
    return " OR ".join(terms)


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


def extract_query_filter(query: str) -> RetrievalFilter | None:
    """Extract an unambiguous clinical study identifier (NCT or PMC) as a metadata filter."""
    ncts = {m.upper() for m in _NCT_RE.findall(query)}
    pmcs = {m.upper() for m in _PMC_RE.findall(query)}
    if len(ncts) == 1 and not pmcs:
        return RetrievalFilter(nct_id=next(iter(ncts)))
    if len(pmcs) == 1 and not ncts:
        return RetrievalFilter(pmcid=next(iter(pmcs)))
    return None


def retrieve_fts(
    conn: psycopg.Connection[Any],
    query: str,
    pipeline: PipelineName,
    top_k: int = 10,
    filters: RetrievalFilter | None = None,
) -> list[RetrievedChunk]:
    fts_query = build_fts_or_query(query)
    if not fts_query:
        return []
    where, wp = build_filter_clause(pipeline, filters)
    q = sql.SQL(
        "SELECT {c}, ts_rank_cd(tsv, websearch_to_tsquery('english', %s), 33) AS s FROM chunks "
        "WHERE {w} AND tsv @@ websearch_to_tsquery('english', %s) ORDER BY s DESC LIMIT %s"
    ).format(c=_COLS, w=where)
    return _query_chunks(conn, q, [fts_query, *wp, fts_query, top_k], "fts")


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
    eff_filters = filters if filters is not None else extract_query_filter(query)
    cand = max(top_k * 3, 30)
    dense = retrieve_dense(conn, vec, pipeline, cand, eff_filters, ef_search=64)
    sparse = retrieve_fts(conn, query, pipeline, cand, eff_filters)
    return rrf_fuse(dense, sparse, k=60, top_k=top_k)
