from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from clinrag_bench.chunking import chunk_clinical_struct, chunk_naive_fixed
from clinrag_bench.config import Settings
from clinrag_bench.embeddings import EmbeddingCostTracker, GeminiEmbedder
from clinrag_bench.ingest import ClinicalDocument, Section


def _sample_doc() -> ClinicalDocument:
    table = "\n".join(
        [
            "Adverse Events Table",
            "| Event | Remdesivir | Placebo |",
            "| --- | --- | --- |",
            "| Grade 3 or 4 adverse events | 273 (51.3%) | 295 (57.2%) |",
            "| Serious adverse events | 131 (24.6%) | 163 (31.6%) |",
            "| Acute kidney injury | 21 (3.9%) | 28 (5.4%) |",
        ]
    )
    elig = "\n".join(
        [
            "Inclusion Criteria:",
            "- Hospitalized adults aged 18 years or older with confirmed SARS-CoV-2.",
            "Exclusion Criteria:",
            "- ALT or AST > 5 times the upper limit of normal at screening.",
            "- Estimated glomerular filtration rate eGFR < 30 mL/min or hemodialysis.",
        ]
    )
    return ClinicalDocument(
        doc_id="NCT04280705",
        source="clinicaltrials",
        title="ACTT-1",
        nct_id="NCT04280705",
        pmcid=None,
        sections=(
            Section("eligibility", "NCT04280705/Eligibility", elig),
            Section("table", "NCT04280705/Table 1", table),
        ),
    )


def test_naive_fixed_sliding_window_and_validation() -> None:
    doc = _sample_doc()
    chunks = chunk_naive_fixed(doc, window_tokens=20, overlap_tokens=5)
    assert len(chunks) >= 3 and all(c.pipeline == "naive_fixed" for c in chunks)
    assert chunks[0].content.split()[-5:] == chunks[1].content.split()[:5]
    with pytest.raises(ValueError):
        chunk_naive_fixed(doc, window_tokens=10, overlap_tokens=10)


def test_clinical_struct_preserves_markdown_table_headers() -> None:
    doc = _sample_doc()
    naive = chunk_naive_fixed(doc, window_tokens=30, overlap_tokens=4)
    struct = chunk_clinical_struct(doc, max_tokens=28)
    tbl_chunks = [c for c in struct if c.section_type == "table"]
    assert len(tbl_chunks) >= 2
    assert all("| Event | Remdesivir | Placebo |" in c.content for c in tbl_chunks)
    assert all("| --- | --- | --- |" in c.content for c in tbl_chunks)
    assert any("Acute kidney injury" in c.content and "| Event |" not in c.content for c in naive)


def test_clinical_struct_preserves_exclusion_heading_and_metadata() -> None:
    doc = _sample_doc()
    elig_chunks = [
        c for c in chunk_clinical_struct(doc, max_tokens=22) if c.section_type == "eligibility"
    ]
    egfr_chunk = next(c for c in elig_chunks if "eGFR < 30" in c.content)
    assert "Exclusion Criteria:" in egfr_chunk.content
    assert egfr_chunk.content.startswith("NCT04280705/Eligibility\n")
    assert (
        egfr_chunk.nct_id == "NCT04280705" and egfr_chunk.section_path == "NCT04280705/Eligibility"
    )


@dataclass
class _FakeEmb:
    values: list[float]


class _FakeModels:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.calls: int = 0

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        self.calls += 1
        assert model and config.output_dimensionality == self.dim
        return type("Resp", (), {"embeddings": [_FakeEmb([0.1] * self.dim) for _ in contents]})()


def test_gemini_embedder_batching_and_cost_tracker() -> None:
    fake_models = _FakeModels(dim=4)
    fake_client = type("Client", (), {"models": fake_models})()
    settings = Settings(embedding_dim=4)
    embedder = GeminiEmbedder(
        settings, client=fake_client, batch_size=2, usd_per_million_tokens=1.0
    )
    vecs = embedder.embed_texts(["one two", "three", "four five six"], task_type="RETRIEVAL_QUERY")
    assert len(vecs) == 3 and all(len(v) == 4 for v in vecs)
    assert fake_models.calls == 2 and embedder.tracker.requests == 2
    assert embedder.tracker.total_tokens == 6
    assert embedder.tracker.estimated_usd == pytest.approx(6 / 1_000_000.0)
    assert EmbeddingCostTracker().estimated_usd == 0.0
