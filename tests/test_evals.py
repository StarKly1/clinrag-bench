from __future__ import annotations

from typing import Any

import pytest

from clinrag_bench.config import Settings
from clinrag_bench.generation import (
    ClaimCitation,
    StructuredAnswer,
    ThresholdAbstentionGate,
    VerifiedGenerator,
)
from clinrag_bench.golden import GoldenExample
from clinrag_bench.metrics import (
    EvalCaseResult,
    aggregate_results,
    evaluate_pipeline,
    mrr_at_k,
    percentile,
    recall_at_k,
    render_markdown_table,
)
from clinrag_bench.retrieval import RetrievedChunk


class _FakeClient:
    def __init__(self, parsed: StructuredAnswer) -> None:
        self._parsed, self.models = parsed, self

    def generate_content(self, **kwargs: Any) -> Any:
        _ = kwargs
        u = type("U", (), {"prompt_token_count": 1000, "candidates_token_count": 200})()
        return type("R", (), {"parsed": self._parsed, "usage_metadata": u})()


def test_metrics_aggregation_and_markdown_table() -> None:
    assert recall_at_k(["D1", "D2"], "D2", k=5) == 1.0
    assert recall_at_k(["D1", "D2"], "D3", k=5) == 0.0
    assert mrr_at_k(["D1", "D2", "D3"], "D3", k=10) == pytest.approx(1 / 3)
    assert percentile([10.0, 20.0, 30.0, 40.0, 100.0], 95.0) == 100.0

    cases = [
        EvalCaseResult("q1", False, "D1", ("D1", "D2"), False, 2, 2, 100.0, 0.002, 10.0),
        EvalCaseResult("q2", False, "D2", ("D1", "D2"), False, 1, 2, 200.0, 0.002, 20.0),
        EvalCaseResult("q3", True, None, ("D1",), True, 0, 0, 50.0, 0.000, 5.0),
        EvalCaseResult("q4", True, None, ("D1",), False, 0, 1, 150.0, 0.002, 15.0),
    ]
    s = aggregate_results("hybrid_verified", cases)
    assert s.recall_at_5 == 1.0
    assert s.mrr_at_10 == pytest.approx(0.75)
    assert s.citation_span_precision == pytest.approx(3 / 5)
    assert s.hallucination_rate == pytest.approx(2 / 5)
    assert s.abstention_accuracy == pytest.approx(0.75)
    assert s.retrieval_p95_ms == 20.0
    assert s.p95_latency_ms == 200.0
    assert s.usd_per_1k_queries == pytest.approx(1.5)
    md = render_markdown_table([s])
    expected_row = (
        "| `hybrid_verified` | 1.000 | 0.750 | 60.0% | 40.0% | 75.0% | 20 ms | 200 ms | $1.50 |"
    )
    assert expected_row in md

    false_abst = aggregate_results(
        "hybrid_verified",
        [
            EvalCaseResult("q1", False, "D1", ("D1",), True, 0, 0, 10.0, 0.0),
            EvalCaseResult("q2", True, None, ("D1",), True, 0, 0, 10.0, 0.0),
        ],
    )
    assert false_abst.abstention_accuracy == pytest.approx(0.5)


def test_evaluate_pipeline_with_stubbed_retriever_and_generator() -> None:
    examples = [
        GoldenExample(
            "q1", "Eligibility?", "NCT1", "NCT1/Elig", "age >= 18", "18+", False, "eligibility"
        ),
        GoldenExample("q2", "Infant dose?", None, None, None, None, True, "adversarial_trap"),
    ]
    hit = RetrievedChunk(
        "c1", "NCT1", "eligibility", "Elig", "Adults age >= 18 years.", 0.9, "dense"
    )
    low = RetrievedChunk(
        "c2", "NCT1", "eligibility", "Elig", "Adults age >= 18 years.", 0.1, "dense"
    )
    ans = StructuredAnswer(
        abstained=False,
        answer="18+",
        claims=[ClaimCitation(claim="18+", citation="[NCT1/Elig]", quote="age >= 18 years")],
    )
    gen = VerifiedGenerator(Settings(), _FakeClient(ans), gate=ThresholdAbstentionGate(0.55))
    summary = evaluate_pipeline(
        "hybrid_verified",
        examples,
        lambda q: [hit] if "Eligibility" in q else [low],
        gen,
        embed_cost_per_q=0.0001,
    )
    assert summary.recall_at_5 == 1.0
    assert summary.citation_span_precision == 1.0
    assert summary.abstention_accuracy == 1.0
    assert summary.usd_per_1k_queries > 0
