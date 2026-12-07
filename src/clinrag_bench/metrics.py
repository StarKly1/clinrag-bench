from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from clinrag_bench.generation import VerifiedGenerator
from clinrag_bench.golden import GoldenExample
from clinrag_bench.retrieval import PipelineName, RetrievedChunk

RetrieveFn = Callable[[str], list[RetrievedChunk]]


@dataclass(frozen=True, slots=True)
class EvalCaseResult:
    query_id: str
    unanswerable: bool
    expected_doc_id: str | None
    retrieved_doc_ids: tuple[str, ...]
    abstained: bool
    supported_claims: int
    total_claims: int
    latency_ms: float
    cost_usd: float


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    pipeline: PipelineName
    recall_at_5: float
    mrr_at_10: float
    citation_span_precision: float
    hallucination_rate: float
    abstention_accuracy: float
    p95_latency_ms: float
    usd_per_1k_queries: float
    n_queries: int


def recall_at_k(retrieved_doc_ids: Sequence[str], expected_doc_id: str | None, k: int = 5) -> float:
    if expected_doc_id is None:
        return 0.0
    return 1.0 if expected_doc_id in retrieved_doc_ids[:k] else 0.0


def mrr_at_k(retrieved_doc_ids: Sequence[str], expected_doc_id: str | None, k: int = 10) -> float:
    if expected_doc_id is None:
        return 0.0
    for rank, doc_id in enumerate(retrieved_doc_ids[:k], start=1):
        if doc_id == expected_doc_id:
            return 1.0 / rank
    return 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return float(ordered[idx])


def aggregate_results(pipeline: PipelineName, cases: Sequence[EvalCaseResult]) -> PipelineSummary:
    if not cases:
        raise ValueError("Cannot aggregate empty evaluation results")
    ans = [c for c in cases if not c.unanswerable]
    r5 = sum(recall_at_k(c.retrieved_doc_ids, c.expected_doc_id, 5) for c in ans) / max(1, len(ans))
    mrr = sum(mrr_at_k(c.retrieved_doc_ids, c.expected_doc_id, 10) for c in ans) / max(1, len(ans))
    tot_claims = sum(c.total_claims for c in cases)
    sup_claims = sum(c.supported_claims for c in cases)
    prec = (sup_claims / tot_claims) if tot_claims > 0 else 1.0
    hall = ((tot_claims - sup_claims) / tot_claims) if tot_claims > 0 else 0.0
    abst = sum(1 for c in cases if c.abstained == c.unanswerable) / len(cases)
    p95 = percentile([c.latency_ms for c in cases], 95.0)
    usd_1k = (sum(c.cost_usd for c in cases) / len(cases)) * 1000.0
    return PipelineSummary(pipeline, r5, mrr, prec, hall, abst, p95, usd_1k, len(cases))


def render_markdown_table(summaries: Sequence[PipelineSummary]) -> str:
    header = (
        "| Pipeline | Recall@5 | MRR@10 | Citation Span Prec. | Hallucination Rate "
        "| Abstention Acc. | p95 Latency | USD / 1k Q |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [
        f"| `{s.pipeline}` | {s.recall_at_5:.3f} | {s.mrr_at_10:.3f} "
        f"| {s.citation_span_precision:.1%} | {s.hallucination_rate:.1%} "
        f"| {s.abstention_accuracy:.1%} | {s.p95_latency_ms:.0f} ms | ${s.usd_per_1k_queries:.2f} |"
        for s in summaries
    ]
    return "\n".join([header, sep, *rows])


def evaluate_pipeline(
    pipeline: PipelineName,
    examples: Sequence[GoldenExample],
    retrieve_fn: RetrieveFn,
    generator: VerifiedGenerator,
    embed_cost_per_q: float = 0.0,
    pace_seconds: float = 0.0,
) -> PipelineSummary:
    cases: list[EvalCaseResult] = []
    for idx, ex in enumerate(examples):
        if pace_seconds > 0.0 and idx > 0:
            time.sleep(pace_seconds)
        t0 = time.perf_counter()
        chunks = retrieve_fn(ex.question)
        before_usd = generator.tracker.estimated_usd
        ans = generator.generate(ex.question, chunks)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        gen_usd = max(0.0, generator.tracker.estimated_usd - before_usd)
        sup = sum(1 for v in ans.verifications if v.supported)
        cases.append(
            EvalCaseResult(
                ex.query_id,
                ex.unanswerable,
                ex.expected_doc_id,
                tuple(c.doc_id for c in chunks),
                ans.abstained,
                sup,
                len(ans.verifications),
                elapsed_ms,
                embed_cost_per_q + gen_usd,
            )
        )
    return aggregate_results(pipeline, cases)
