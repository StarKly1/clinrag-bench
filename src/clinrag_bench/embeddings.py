from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

from google import genai
from google.genai import types

from clinrag_bench.chunking import count_tokens
from clinrag_bench.config import Settings

EmbedTaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class Embedder(Protocol):
    """Protocol for pluggable embedding backends."""

    def embed_texts(
        self, texts: Sequence[str], *, task_type: EmbedTaskType = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]: ...


@dataclass(slots=True)
class EmbeddingCostTracker:
    """Tracks estimated embedding tokens and USD cost across batches."""

    usd_per_million_tokens: float = 0.15
    total_tokens: int = 0
    requests: int = 0

    def record(self, texts: Sequence[str]) -> None:
        self.total_tokens += sum(max(1, count_tokens(t)) for t in texts)
        self.requests += 1

    @property
    def estimated_usd(self) -> float:
        return (self.total_tokens / 1_000_000.0) * self.usd_per_million_tokens


class GeminiEmbedder:
    """Thin `google-genai` embedding client with batching and cost tracking."""

    def __init__(
        self,
        settings: Settings,
        *,
        client: Any | None = None,
        batch_size: int = 64,
        usd_per_million_tokens: float = 0.15,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self._model = settings.gemini_embed_model
        self._dim = settings.embedding_dim
        self._batch_size = batch_size
        self._client: Any = client or genai.Client(api_key=settings.require_gemini_api_key())
        self.tracker = EmbeddingCostTracker(usd_per_million_tokens=usd_per_million_tokens)

    def embed_texts(
        self, texts: Sequence[str], *, task_type: EmbedTaskType = "RETRIEVAL_DOCUMENT"
    ) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self._dim)
        for i in range(0, len(texts), self._batch_size):
            batch = list(texts[i : i + self._batch_size])
            resp = self._client.models.embed_content(model=self._model, contents=batch, config=cfg)
            self.tracker.record(batch)
            embeddings = cast(Sequence[Any] | None, getattr(resp, "embeddings", None))
            if embeddings is None or len(embeddings) != len(batch):
                raise ValueError("Embedding response count mismatch")
            for emb in embeddings:
                vec = [float(x) for x in cast(Sequence[float], getattr(emb, "values", ()))]
                if len(vec) != self._dim:
                    raise ValueError(f"Expected embedding dim {self._dim}, got {len(vec)}")
                out.append(vec)
        return out
