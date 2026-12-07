from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from clinrag_bench.generation import VerifiedGenerator
from clinrag_bench.golden import GoldenExample
from clinrag_bench.retrieval import PipelineName, RetrievedChunk

RetrieveFn = Callable[[str], list[RetrievedChunk]]
_WS = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS.sub(" ", text.replace("\\", "")).strip().lower()


def chunk_matches_gold(chunk: RetrievedChunk, ex: GoldenExample) -> bool:
    """Return True if a retrieved chunk matches the expected study and gold span or section."""
    if ex.expected_doc_id is None or chunk.doc_id != ex.expected_doc_id:
        return False
    body = _norm(chunk.content)
    if ex.gold_span and _norm(ex.gold_span) in body:
        return True
    if ex.expected_section_path:
        sec = _norm(ex.expected_section_path)
        return _norm(chunk.section_path) == sec or sec in body
    return True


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
    retrieval_latency_ms: float = 0.0
    retrieved_hits: tuple[bool, ...] | None = None


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    pipeline: PipelineName
    recall_at_5: float
    mrr_at_10: float
    citation_span_precision: float
    hallucination_rate: float
    abstention_accuracy: float
    retrieval_p95_ms: float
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


def _case_recall_at_k(case: EvalCaseResult, k: int = 5) -> float:
    if case.retrieved_hits is not None:
        return 1.0 if any(case.retrieved_hits[:k]) else 0.0
    return recall_at_k(case.retrieved_doc_ids, case.expected_doc_id, k)


def _case_mrr_at_k(case: EvalCaseResult, k: int = 10) -> float:
    if case.retrieved_hits is not None:
        for rank, hit in enumerate(case.retrieved_hits[:k], start=1):
            if hit:
                return 1.0 / rank
        return 0.0
    return mrr_at_k(case.retrieved_doc_ids, case.expected_doc_id, k)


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
    r5 = sum(_case_recall_at_k(c, 5) for c in ans) / max(1, len(ans))
    mrr = sum(_case_mrr_at_k(c, 10) for c in ans) / max(1, len(ans))
    tot_claims = sum(c.total_claims for c in cases)
    sup_claims = sum(c.supported_claims for c in cases)
    prec = (sup_claims / tot_claims) if tot_claims > 0 else 1.0
    hall = ((tot_claims - sup_claims) / tot_claims) if tot_claims > 0 else 0.0
    abst = sum(1 for c in cases if c.abstained == c.unanswerable) / len(cases)
    ret_p95 = percentile([c.retrieval_latency_ms for c in cases], 95.0)
    p95 = percentile([c.latency_ms for c in cases], 95.0)
    usd_1k = (sum(c.cost_usd for c in cases) / len(cases)) * 1000.0
    return PipelineSummary(pipeline, r5, mrr, prec, hall, abst, ret_p95, p95, usd_1k, len(cases))


def render_markdown_table(summaries: Sequence[PipelineSummary]) -> str:
    header = (
        "| Pipeline | Recall@5 | MRR@10 | Citation Span Prec. | Hallucination Rate "
        "| Abstention Acc. | Retr. p95 | E2E p95 | USD / 1k Q |"
    )
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    rows = [
        f"| `{s.pipeline}` | {s.recall_at_5:.3f} | {s.mrr_at_10:.3f} "
        f"| {s.citation_span_precision:.1%} | {s.hallucination_rate:.1%} "
        f"| {s.abstention_accuracy:.1%} | {s.retrieval_p95_ms:.0f} ms "
        f"| {s.p95_latency_ms:.0f} ms | ${s.usd_per_1k_queries:.2f} |"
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
    retry_sleep_ms_fn: Callable[[], float] | None = None,
) -> PipelineSummary:
    cases: list[EvalCaseResult] = []
    for idx, ex in enumerate(examples):
        if pace_seconds > 0.0 and idx > 0:
            time.sleep(pace_seconds)
        sleep_before = retry_sleep_ms_fn() if retry_sleep_ms_fn is not None else 0.0
        t0 = time.perf_counter()
        chunks = retrieve_fn(ex.question)
        ret_ms = (time.perf_counter() - t0) * 1000.0
        before_usd = generator.tracker.estimated_usd
        ans = generator.generate(ex.question, chunks)
        raw_ms = (time.perf_counter() - t0) * 1000.0
        sleep_after = retry_sleep_ms_fn() if retry_sleep_ms_fn is not None else 0.0
        elapsed_ms = max(ret_ms, raw_ms - max(0.0, sleep_after - sleep_before))
        gen_usd = max(0.0, generator.tracker.estimated_usd - before_usd)
        sup = sum(1 for v in ans.verifications if v.supported)
        hits = tuple(chunk_matches_gold(c, ex) for c in chunks)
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
                retrieval_latency_ms=ret_ms,
                retrieved_hits=hits,
            )
        )
    return aggregate_results(pipeline, cases)
