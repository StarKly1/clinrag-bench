from __future__ import annotations

import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from clinrag_bench.config import Settings
from clinrag_bench.retrieval import RetrievedChunk

ABSTENTION_MESSAGE = "Insufficient verified clinical evidence in the retrieved sources."
_WS = re.compile(r"\s+")
_IN_USD_PER_M, _OUT_USD_PER_M = 0.30, 2.50


class ClaimCitation(BaseModel):
    claim: str
    citation: str
    quote: str


class StructuredAnswer(BaseModel):
    abstained: bool
    answer: str
    claims: list[ClaimCitation] = Field(default_factory=list[ClaimCitation])


@dataclass(frozen=True, slots=True)
class AbstentionDecision:
    should_abstain: bool
    confidence: float
    reason: str


@dataclass(frozen=True, slots=True)
class ClaimVerification:
    claim: ClaimCitation
    supported: bool
    reason: str


class AbstentionGate(Protocol):
    def decide(self, query: str, chunks: Sequence[RetrievedChunk]) -> AbstentionDecision: ...


class ClaimVerifier(Protocol):
    def verify(
        self, claims: Sequence[ClaimCitation], chunks: Sequence[RetrievedChunk]
    ) -> list[ClaimVerification]: ...


@dataclass(frozen=True, slots=True)
class ThresholdAbstentionGate:
    threshold: float = 0.55
    rrf_threshold: float = 0.015

    def decide(self, query: str, chunks: Sequence[RetrievedChunk]) -> AbstentionDecision:
        _ = query
        top = max((c.score for c in chunks), default=-1.0)
        eff = self.rrf_threshold if chunks and chunks[0].source == "hybrid" else self.threshold
        ok = bool(chunks) and top >= eff
        return AbstentionDecision(not ok, max(top, 0.0), "ok" if ok else "below_threshold")


class ExactSpanVerifier:
    def verify(
        self, claims: Sequence[ClaimCitation], chunks: Sequence[RetrievedChunk]
    ) -> list[ClaimVerification]:
        by_tag: dict[str, list[str]] = {}
        for c in chunks:
            k = c.citation_tag.strip("[]").lower()
            by_tag.setdefault(k, []).append(
                _WS.sub(" ", c.content.replace("\\", "")).strip().lower()
            )
        out: list[ClaimVerification] = []
        for it in claims:
            bodies = by_tag.get(it.citation.strip().strip("[]").lower())
            q = _WS.sub(" ", it.quote.replace("\\", "")).strip().lower()
            ok = bodies is not None and len(q) >= 6 and any(q in b for b in bodies)
            r = "unknown_citation" if bodies is None else ("verified" if ok else "quote_not_found")
            out.append(ClaimVerification(it, ok, r))
        return out


@dataclass(slots=True)
class GenerationCostTracker:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def estimated_usd(self) -> float:
        return (self.input_tokens * _IN_USD_PER_M + self.output_tokens * _OUT_USD_PER_M) / 1e6


@dataclass(frozen=True, slots=True)
class VerifiedAnswer:
    answer: str
    abstained: bool
    reason: str | None
    verifications: tuple[ClaimVerification, ...]
    citations: tuple[str, ...]
    unsupported_claims: int
    latency_ms: float
    tokens: tuple[int, int]


class VerifiedGenerator:
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        gate: AbstentionGate | None = None,
        verifier: ClaimVerifier | None = None,
    ) -> None:
        self._model = settings.gemini_gen_model
        self._client: Any = client or genai.Client(api_key=settings.require_gemini_api_key())
        self._gate: AbstentionGate = gate or ThresholdAbstentionGate(settings.abstention_threshold)
        self._verifier: ClaimVerifier = verifier or ExactSpanVerifier()
        self.tracker = GenerationCostTracker()

    def generate(self, query: str, chunks: Sequence[RetrievedChunk]) -> VerifiedAnswer:
        t0 = time.perf_counter()
        dec = self._gate.decide(query, chunks)
        if dec.should_abstain:
            ms = (time.perf_counter() - t0) * 1000.0
            return VerifiedAnswer(ABSTENTION_MESSAGE, True, dec.reason, (), (), 0, ms, (0, 0))
        ev = "\n\n---\n\n".join(f"{c.citation_tag}\n{c.content}" for c in chunks)
        prompt = f"Use ONLY evidence; cite [ID/Section]+quote or abstain.\nQ: {query}\n{ev}"
        cfg = types.GenerateContentConfig(
            temperature=0.0, response_mime_type="application/json", response_schema=StructuredAnswer
        )
        resp = self._client.models.generate_content(model=self._model, contents=prompt, config=cfg)
        u = getattr(resp, "usage_metadata", None)
        in_t = int(getattr(u, "prompt_token_count", 0) or 0)
        out_t = int(getattr(u, "candidates_token_count", 0) or 0)
        self.tracker.input_tokens += max(0, in_t)
        self.tracker.output_tokens += max(0, out_t)
        p = getattr(resp, "parsed", None)
        raw = str(getattr(resp, "text", "{}"))
        ans = p if isinstance(p, StructuredAnswer) else StructuredAnswer.model_validate_json(raw)
        ver = tuple(self._verifier.verify(ans.claims, chunks))
        sup = [v for v in ver if v.supported]
        abstained = ans.abstained or (bool(ver) and not sup)
        r = "model_abstained" if ans.abstained else ("no_verified_claims" if abstained else None)
        cites = tuple(dict.fromkeys(v.claim.citation for v in sup))
        ms = (time.perf_counter() - t0) * 1000.0
        txt = ABSTENTION_MESSAGE if abstained else ans.answer
        return VerifiedAnswer(txt, abstained, r, ver, cites, len(ver) - len(sup), ms, (in_t, out_t))
