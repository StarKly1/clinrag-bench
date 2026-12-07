from __future__ import annotations

import json
from typing import Any

import pytest

from clinrag_bench.generation import ClaimCitation, ExactSpanVerifier
from clinrag_bench.retrieval import RetrievedChunk
from clinrag_bench.verifiers import CompositeClaimVerifier, OpenAICompatibleJudge


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        "c1",
        "NCT04280705",
        "eligibility",
        "NCT04280705/Eligibility",
        "NCT04280705/Eligibility\nExclusion: eGFR < 30 mL/min.",
        0.9,
        "hybrid",
    )


def _make_transport(content: dict[str, Any], calls: list[dict[str, Any]]) -> Any:
    def _post(
        url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        calls.append({"url": url, "headers": headers, "payload": payload, "timeout_s": timeout_s})
        return {"choices": [{"message": {"content": json.dumps(content)}}]}

    return _post


def test_openai_compatible_judge_gate_and_verify() -> None:
    calls: list[dict[str, Any]] = []
    gate = OpenAICompatibleJudge(
        base_url="https://api.example.invalid/v1/",
        model="jev-1",
        api_key="test-key",
        transport=_make_transport(
            {"should_abstain": True, "confidence": 0.92, "reason": "unsupported_population"},
            calls,
        ),
    )
    dec = gate.decide("Infant dose < 12 kg?", [_chunk()])
    assert dec.should_abstain and dec.confidence == pytest.approx(0.92)
    assert dec.reason == "unsupported_population"
    assert calls[0]["url"] == "https://api.example.invalid/v1/chat/completions"
    assert calls[0]["headers"]["Authorization"] == "Bearer test-key"

    assert gate.decide("Empty?", []).should_abstain

    v_calls: list[dict[str, Any]] = []
    verifier = OpenAICompatibleJudge(
        base_url="https://api.example.invalid/v1",
        model="jev-1",
        transport=_make_transport(
            {"verdicts": [{"index": 0, "supported": True, "reason": "entailed"}]},
            v_calls,
        ),
    )
    claim = ClaimCitation(
        claim="Patients with eGFR under 30 are excluded.",
        citation="[NCT04280705/Eligibility]",
        quote="eGFR under 30",
    )
    res = verifier.verify([claim], [_chunk()])
    assert len(res) == 1 and res[0].supported and res[0].reason == "entailed"


def test_composite_claim_verifier_short_circuits_and_falls_back() -> None:
    calls: list[dict[str, Any]] = []
    fallback = OpenAICompatibleJudge(
        base_url="https://api.example.invalid/v1",
        model="jev-1",
        transport=_make_transport(
            {"verdicts": [{"index": 0, "supported": True, "reason": "semantic_entailed"}]},
            calls,
        ),
    )
    comp = CompositeClaimVerifier(ExactSpanVerifier(), fallback)
    exact = ClaimCitation(
        claim="Renal exclusion",
        citation="[NCT04280705/Eligibility]",
        quote="eGFR < 30 mL/min",
    )
    paraphrase = ClaimCitation(
        claim="Renal exclusion paraphrased",
        citation="[NCT04280705/Eligibility]",
        quote="eGFR below 30 mL/min",
    )
    # Exact match short-circuits without calling fallback
    res_exact = comp.verify([exact], [_chunk()])
    assert len(res_exact) == 1 and res_exact[0].supported and len(calls) == 0

    # Mixed list delegates only the rejected claim to fallback
    res_mixed = comp.verify([exact, paraphrase], [_chunk()])
    assert [r.supported for r in res_mixed] == [True, True]
    assert [r.reason for r in res_mixed] == ["verified", "semantic_entailed"]
    assert len(calls) == 1
