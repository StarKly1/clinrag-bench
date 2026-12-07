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
from clinrag_bench.generation import (
    AbstentionGate,
    ClaimVerifier,
    ExactSpanVerifier,
    ThresholdAbstentionGate,
    VerifiedGenerator,
)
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
from clinrag_bench.verifiers import CompositeClaimVerifier, OpenAICompatibleJudge

_RETRY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


class _RetryClient:
    def __init__(self, inner: Any) -> None:
        self._inner, self.models, self.retries, self.retry_sleep_ms = inner, self, 0, 0.0

    def _call(self, fn: Any, **kwargs: Any) -> Any:
        for attempt in range(8):
            try:
                return fn(**kwargs)
            except Exception as exc:
                msg = str(exc)
                if (
                    not any(t in msg for t in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE"))
                    or attempt == 7
                ):
                    raise
                self.retries += 1
                m = _RETRY_RE.search(msg)
                delay = float(m.group(1)) if m else min(35.0, 6.0 * (attempt + 1))
                sleep_s = delay + 2.0
                self.retry_sleep_ms += sleep_s * 1000.0
                time.sleep(sleep_s)

    def embed_content(self, **kwargs: Any) -> Any:
        return self._call(self._inner.models.embed_content, **kwargs)

    def generate_content(self, **kwargs: Any) -> Any:
        return self._call(self._inner.models.generate_content, **kwargs)


def index_corpus(
    conn: psycopg.Connection[Any],
    docs: Sequence[ClinicalDocument],
    embedder: Embedder,
    *,
    reindex_pipelines: Sequence[PipelineName] = (),
) -> None:
    with conn.transaction(), conn.cursor() as cur:
        for pipe in reindex_pipelines:
            cur.execute("DELETE FROM chunks WHERE pipeline = %s", (pipe,))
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


def run_live_benchmark(
    golden_path: Path,
    output_path: Path,
    *,
    reindex: bool = False,
    judge: OpenAICompatibleJudge | None = None,
    pace_seconds: float = 1.5,
) -> list[PipelineSummary]:
    settings = Settings()
    examples = load_golden_qa(golden_path)
    docs = [parse_ctgov_study(fetch_ctgov_study(n)) for n in DEFAULT_NCT_IDS] + [
        parse_pmc_xml(fetch_pmc_xml(p), p) for p in DEFAULT_PMCIDS
    ]
    client = _RetryClient(genai.Client(api_key=settings.require_gemini_api_key()))
    embedder = GeminiEmbedder(settings, client=client, batch_size=12)
    reindex_pipes: tuple[PipelineName, ...] = ("clinical_struct",) if reindex else ()
    with connect(settings.database_url) as conn:
        apply_migrations(conn)
        index_corpus(conn, docs, embedder, reindex_pipelines=reindex_pipes)
        q_vecs = embedder.embed_texts([e.question for e in examples], task_type="RETRIEVAL_QUERY")
        vec_by_q = {e.question: v for e, v in zip(examples, q_vecs, strict=True)}
        embed_cost = embedder.tracker.estimated_usd / max(1, len(examples))
        hybrid_gate: AbstentionGate = (
            judge if judge is not None else ThresholdAbstentionGate(settings.abstention_threshold)
        )
        hybrid_verifier: ClaimVerifier = (
            CompositeClaimVerifier(ExactSpanVerifier(), judge)
            if judge is not None
            else ExactSpanVerifier()
        )
        specs: list[tuple[PipelineName, RetrieveFn, AbstentionGate, ClaimVerifier]] = [
            (
                "naive_fixed",
                lambda q: retrieve_dense(conn, vec_by_q[q], "naive_fixed", 10),
                ThresholdAbstentionGate(0.0),
                ExactSpanVerifier(),
            ),
            (
                "clinical_struct",
                lambda q: retrieve_dense(conn, vec_by_q[q], "clinical_struct", 10),
                ThresholdAbstentionGate(0.0),
                ExactSpanVerifier(),
            ),
            (
                "hybrid_verified",
                lambda q: retrieve_hybrid(conn, q, vec_by_q[q], "clinical_struct", 10),
                hybrid_gate,
                hybrid_verifier,
            ),
        ]
        summaries = [
            evaluate_pipeline(
                p,
                examples,
                fn,
                VerifiedGenerator(settings, client=client, gate=gate, verifier=verifier),
                embed_cost,
                pace_seconds=pace_seconds,
                retry_sleep_ms_fn=lambda: client.retry_sleep_ms,
            )
            for p, fn, gate, verifier in specs
        ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps([asdict(s) for s in summaries], indent=2) + "\n", encoding="utf-8"
    )
    print(f"# gemini_retries={client.retries}")
    return summaries


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run clinrag-bench head-to-head evaluation")
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN_PATH)
    ap.add_argument("--output", type=Path, default=Path("evals/results.json"))
    ap.add_argument("--reindex", action="store_true", help="Re-embed clinical_struct chunks")
    ap.add_argument("--pace-seconds", type=float, default=1.5, help="Delay between timed queries")
    ap.add_argument("--judge-base-url", type=str, default=None)
    ap.add_argument("--judge-model", type=str, default=None)
    ap.add_argument("--judge-api-key", type=str, default=None)
    args = ap.parse_args(argv)
    judge = (
        OpenAICompatibleJudge(args.judge_base_url, args.judge_model, args.judge_api_key)
        if args.judge_base_url and args.judge_model
        else None
    )
    print(
        render_markdown_table(
            run_live_benchmark(
                args.golden,
                args.output,
                reindex=args.reindex,
                judge=judge,
                pace_seconds=args.pace_seconds,
            )
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
