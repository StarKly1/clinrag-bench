from __future__ import annotations

from typing import Any

import pytest

from clinrag_bench import generation as g
from clinrag_bench.config import Settings
from clinrag_bench.retrieval import (
    RetrievalFilter,
    RetrievedChunk,
    build_filter_clause,
    build_fts_or_query,
    extract_query_filter,
    rrf_fuse,
)

_TAG = "[NCT03000001/Eligibility Criteria]"
_TXT = "Adults aged 18 to 75 years with HbA1c >= 7.0%."


def _c(cid: str, score: float = 0.8) -> RetrievedChunk:
    return RetrievedChunk(
        cid, "NCT03000001", "eligibility", "Eligibility Criteria", _TXT, score, "dense"
    )


class _FakeClient:
    def __init__(self, parsed: g.StructuredAnswer) -> None:
        self.calls, self._parsed, self.models = 0, parsed, self

    def generate_content(self, **kwargs: Any) -> Any:
        _ = kwargs
        self.calls += 1
        u = type("U", (), {"prompt_token_count": 200, "candidates_token_count": 50})()
        return type("R", (), {"parsed": self._parsed, "usage_metadata": u})()


def test_rrf_fuse_and_filter_clause() -> None:
    fused = rrf_fuse([_c("c2"), _c("c1")], [_c("c1"), _c("c3")], k=60, top_k=3)
    assert [c.chunk_id for c in fused] == ["c1", "c2", "c3"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert all(c.source == "hybrid" for c in fused)
    where, params = build_filter_clause(
        "clinical_struct", RetrievalFilter(nct_id="NCT03000001", section_type="eligibility")
    )
    assert where.as_string(None) == 'pipeline = %s AND "nct_id" = %s AND "section_type" = %s'
    assert params == ["clinical_struct", "NCT03000001", "eligibility"]
    fts_q = build_fts_or_query("In NCT04280705, what eGFR threshold excludes patients?")
    assert fts_q == "NCT04280705 OR eGFR OR threshold OR excludes OR patients"
    assert build_fts_or_query("   ?!  ") == ""
    assert extract_query_filter("In NCT04280705, what dose?") == RetrievalFilter(
        nct_id="NCT04280705"
    )
    assert extract_query_filter("In PMC7262788 Table 1, events?") == RetrievalFilter(
        pmcid="PMC7262788"
    )
    assert extract_query_filter("Compare NCT04280705 and PMC7262788") is None
    assert extract_query_filter("What is remdesivir dosing?") is None


def test_exact_span_verifier_and_verified_generator() -> None:
    c_ok = g.ClaimCitation(claim="Age", citation=_TAG, quote="aged 18 to 75 years")
    c_badq = g.ClaimCitation(claim="BadQ", citation=_TAG, quote="500 mg daily orally")
    c_badt = g.ClaimCitation(
        claim="BadT", citation="[NCT99999999/Arms]", quote="aged 18 to 75 years"
    )
    res = g.ExactSpanVerifier().verify([c_ok, c_badq, c_badt], [_c("c1")])
    assert [(r.supported, r.reason) for r in res] == [
        (True, "verified"),
        (False, "quote_not_found"),
        (False, "unknown_citation"),
    ]
    cli = _FakeClient(g.StructuredAnswer(abstained=False, answer="nope", claims=[]))
    trap = g.VerifiedGenerator(Settings(abstention_threshold=0.55), cli).generate(
        "Q?", [_c("c1", 0.2)]
    )
    assert trap.abstained and trap.answer == g.ABSTENTION_MESSAGE and cli.calls == 0

    gen = g.VerifiedGenerator(
        Settings(), _FakeClient(g.StructuredAnswer(abstained=False, answer="18-75.", claims=[c_ok]))
    )
    ok = gen.generate("Eligible?", [_c("c1", 0.88)])
    assert not ok.abstained and ok.citations == (_TAG,) and ok.unsupported_claims == 0
    assert gen.tracker.estimated_usd > 0

    rej_cli = _FakeClient(g.StructuredAnswer(abstained=False, answer="500 mg.", claims=[c_badq]))
    rej = g.VerifiedGenerator(Settings(), rej_cli).generate("Dose?", [_c("c1", 0.88)])
    assert rej.abstained and rej.reason == "no_verified_claims" and rej.unsupported_claims == 1

    # Default ThresholdAbstentionGate auto-switches to rrf_threshold (0.015) for hybrid chunks
    hyb_ok = RetrievedChunk(
        "c1", "NCT03000001", "eligibility", "Eligibility Criteria", _TXT, 0.025, "hybrid"
    )
    hyb_low = RetrievedChunk(
        "c2", "NCT03000001", "eligibility", "Eligibility Criteria", _TXT, 0.010, "hybrid"
    )
    hyb_gen = g.VerifiedGenerator(
        Settings(), _FakeClient(g.StructuredAnswer(abstained=False, answer="18-75.", claims=[c_ok]))
    )
    assert not hyb_gen.generate("Eligible?", [hyb_ok]).abstained
    assert hyb_gen.generate("Eligible?", [hyb_low]).abstained
