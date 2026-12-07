from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psycopg
from google import genai

from clinrag_bench.chunking import chunk_clinical_struct, chunk_naive_fixed
from clinrag_bench.config import Settings
from clinrag_bench.db import apply_migrations, connect, format_vector
from clinrag_bench.embeddings import Embedder, GeminiEmbedder
from clinrag_bench.generation import ThresholdAbstentionGate, VerifiedGenerator
from clinrag_bench.golden import DEFAULT_GOLDEN_PATH, load_golden_qa
from clinrag_bench.ingest import (
    DEFAULT_NCT_IDS,
    DEFAULT_PMCIDS,
    ClinicalDocument,
    fetch_ctgov_study,
    fetch_pmc_xml,
    parse_ctgov_study,
    parse_pmc_xml,
)
from clinrag_bench.metrics import (
    PipelineSummary,
    RetrieveFn,
    evaluate_pipeline,
    render_markdown_table,
)
from clinrag_bench.retrieval import PipelineName, retrieve_dense, retrieve_hybrid

_RETRY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


class _RetryClient:
    def __init__(self, inner: Any) -> None:
        self._inner, self.models = inner, self

    def _call(self, fn: Any, **kwargs: Any) -> Any:
        for attempt in range(6):
            try:
                return fn(**kwargs)
            except Exception as exc:
                msg = str(exc)
                if (
                    not any(t in msg for t in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
                    or attempt == 5
                ):
                    raise
                m = _RETRY_RE.search(msg)
                time.sleep((float(m.group(1)) if m else (10.0 if "503" in msg else 25.0)) + 2.0)

    def embed_content(self, **kwargs: Any) -> Any:
        return self._call(self._inner.models.embed_content, **kwargs)

    def generate_content(self, **kwargs: Any) -> Any:
        return self._call(self._inner.models.generate_content, **kwargs)


def index_corpus(
    conn: psycopg.Connection[Any], docs: Sequence[ClinicalDocument], embedder: Embedder
) -> None:
    with conn.transaction(), conn.cursor() as cur:
        for d in docs:
            cur.execute(
                "INSERT INTO documents (doc_id, source, title, nct_id, pmcid, metadata) "
                "VALUES (%s, %s, %s, %s, %s, %s::jsonb) ON CONFLICT (doc_id) DO NOTHING",
                (d.doc_id, d.source, d.title, d.nct_id, d.pmcid, json.dumps(d.metadata)),
            )
        cur.execute("SELECT chunk_id FROM chunks")
        existing = {str(r[0]) for r in cur.fetchall()}
        for pipe, fn in (
            ("naive_fixed", chunk_naive_fixed),
            ("clinical_struct", chunk_clinical_struct),
        ):
            chunks = [c for d in docs for c in fn(d) if c.chunk_id not in existing]
            if not chunks:
                continue
            vecs = embedder.embed_texts([c.content for c in chunks], task_type="RETRIEVAL_DOCUMENT")
            for c, vec in zip(chunks, vecs, strict=True):
                cur.execute(
                    "INSERT INTO chunks (chunk_id, doc_id, pipeline, section_type, section_path, "
                    "chunk_index, content, token_count, nct_id, pmcid, metadata, embedding) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::vector) "
                    "ON CONFLICT (chunk_id) DO NOTHING",
                    (
                        c.chunk_id,
                        c.doc_id,
                        pipe,
                        c.section_type,
                        c.section_path,
                        c.chunk_index,
                        c.content,
                        c.token_count,
                        c.nct_id,
                        c.pmcid,
                        "{}",
                        format_vector(vec),
                    ),
                )


def run_live_benchmark(golden_path: Path, output_path: Path) -> list[PipelineSummary]:
    settings = Settings()
    examples = load_golden_qa(golden_path)
    docs = [parse_ctgov_study(fetch_ctgov_study(n)) for n in DEFAULT_NCT_IDS] + [
        parse_pmc_xml(fetch_pmc_xml(p), p) for p in DEFAULT_PMCIDS
    ]
    client = _RetryClient(genai.Client(api_key=settings.require_gemini_api_key()))
    embedder = GeminiEmbedder(settings, client=client, batch_size=12)
    with connect(settings.database_url) as conn:
        apply_migrations(conn)
        index_corpus(conn, docs, embedder)
        q_vecs = embedder.embed_texts([e.question for e in examples], task_type="RETRIEVAL_QUERY")
        vec_by_q = {e.question: v for e, v in zip(examples, q_vecs, strict=True)}
        embed_cost = embedder.tracker.estimated_usd / max(1, len(examples))
        specs: list[tuple[PipelineName, RetrieveFn, float]] = [
            ("naive_fixed", lambda q: retrieve_dense(conn, vec_by_q[q], "naive_fixed", 10), 0.0),
            (
                "clinical_struct",
                lambda q: retrieve_dense(conn, vec_by_q[q], "clinical_struct", 10),
                0.0,
            ),
            (
                "hybrid_verified",
                lambda q: retrieve_hybrid(conn, q, vec_by_q[q], "clinical_struct", 10),
                0.02,
            ),
        ]
        summaries = [
            evaluate_pipeline(
                p,
                examples,
                fn,
                VerifiedGenerator(settings, client=client, gate=ThresholdAbstentionGate(thr)),
                embed_cost,
            )
            for p, fn, thr in specs
        ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([asdict(s) for s in summaries], indent=2) + "\n", encoding="utf-8"
    )
    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run clinrag-bench head-to-head evaluation")
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    ap.add_argument("--output", type=Path, default=Path("evals/results.json"))
    args = ap.parse_args(argv)
    print(render_markdown_table(run_live_benchmark(args.golden, args.output)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
