from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field

from clinrag_bench.generation import (
    AbstentionDecision,
    ClaimCitation,
    ClaimVerification,
    ClaimVerifier,
    ExactSpanVerifier,
)
from clinrag_bench.retrieval import RetrievedChunk

HttpPostFn = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


class _GatePayload(BaseModel):
    should_abstain: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = "judge_decision"


class _ClaimVerdict(BaseModel):
    index: int = Field(ge=0)
    supported: bool
    reason: str = "semantic_judge"


class _VerifyPayload(BaseModel):
    verdicts: list[_ClaimVerdict] = Field(default_factory=list[_ClaimVerdict])


class _ChatMessage(BaseModel):
    content: str = ""


class _ChatChoice(BaseModel):
    message: _ChatMessage


class _ChatResponse(BaseModel):
    choices: list[_ChatChoice] = Field(default_factory=list[_ChatChoice])


def _default_post(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float
) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return dict(json.loads(resp.read().decode("utf-8")))


@dataclass(frozen=True, slots=True)
class OpenAICompatibleJudge:
    """Pluggable AbstentionGate + ClaimVerifier for any OpenAI-compatible endpoint.

    Works with hosted or local OpenAI-compatible models (e.g. TypeSafe Jev / System One,
    OpenRouter, vLLM, Ollama) without adding runtime HTTP dependencies.
    """

    base_url: str
    model: str
    api_key: str | None = None
    timeout_s: float = 30.0
    max_evidence_chars: int = 6000
    transport: HttpPostFn = field(default=_default_post, repr=False)

    def _chat_json(self, system: str, user: str) -> str:
        url = f"{self.base_url.rstrip('/')}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        data = self.transport(url, headers, body, self.timeout_s)
        parsed = _ChatResponse.model_validate(data)
        if not parsed.choices or not parsed.choices[0].message.content.strip():
            raise ValueError("OpenAI-compatible judge returned empty message content")
        return parsed.choices[0].message.content

    def _format_evidence(self, chunks: Sequence[RetrievedChunk]) -> str:
        ev = "\n\n---\n\n".join(f"{c.citation_tag}\n{c.content}" for c in chunks)
        return ev[: self.max_evidence_chars]

    def decide(self, query: str, chunks: Sequence[RetrievedChunk]) -> AbstentionDecision:
        if not chunks:
            return AbstentionDecision(True, 0.0, "no_chunks")
        sys_p = (
            "You are a strict clinical abstention judge. Return JSON only: "
            '{"should_abstain": bool, "confidence": float 0..1, "reason": str}. '
            "Abstain if the retrieved clinical evidence cannot directly answer the question."
        )
        usr_p = f"Question: {query}\n\nEvidence:\n{self._format_evidence(chunks)}"
        parsed = _GatePayload.model_validate_json(self._chat_json(sys_p, usr_p))
        return AbstentionDecision(parsed.should_abstain, parsed.confidence, parsed.reason)

    def verify(
        self, claims: Sequence[ClaimCitation], chunks: Sequence[RetrievedChunk]
    ) -> list[ClaimVerification]:
        if not claims:
            return []
        if not chunks:
            return [ClaimVerification(c, False, "no_chunks") for c in claims]
        sys_p = (
            "You are a strict clinical citation verifier. Return JSON only: "
            '{"verdicts": [{"index": int, "supported": bool, "reason": str}]}. '
            "Mark supported=true ONLY if the claim and quote are directly entailed by the evidence."
        )
        numbered = "\n".join(
            f"[{i}] claim={c.claim!r} citation={c.citation!r} quote={c.quote!r}"
            for i, c in enumerate(claims)
        )
        usr_p = f"Claims:\n{numbered}\n\nEvidence:\n{self._format_evidence(chunks)}"
        parsed = _VerifyPayload.model_validate_json(self._chat_json(sys_p, usr_p))
        by_idx = {v.index: v for v in parsed.verdicts}
        return [
            ClaimVerification(
                c,
                by_idx[i].supported if i in by_idx else False,
                by_idx[i].reason if i in by_idx else "missing_verdict",
            )
            for i, c in enumerate(claims)
        ]


@dataclass(frozen=True, slots=True)
class CompositeClaimVerifier:
    """Runs fast deterministic ExactSpanVerifier first, delegating rejects to a semantic judge."""

    primary: ClaimVerifier = field(default_factory=ExactSpanVerifier)
    fallback: ClaimVerifier | None = None

    def verify(
        self, claims: Sequence[ClaimCitation], chunks: Sequence[RetrievedChunk]
    ) -> list[ClaimVerification]:
        first = self.primary.verify(claims, chunks)
        if self.fallback is None:
            return first
        reject_indices = [i for i, v in enumerate(first) if not v.supported]
        if not reject_indices:
            return first
        second = self.fallback.verify([claims[i] for i in reject_indices], chunks)
        merged = list(first)
        for idx, verdict in zip(reject_indices, second, strict=True):
            merged[idx] = verdict
        return merged
