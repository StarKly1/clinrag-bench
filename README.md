# clinrag-bench

Citation-verified `pgvector` RAG & hallucination benchmark over public `ClinicalTrials.gov` v2 studies and Open-Access PubMed Central articles.

```mermaid
flowchart LR
    C["ClinicalTrials.gov v2 + OA PMC"] --> A["A: naive_fixed (512-tok)"]
    C --> B["B: clinical_struct (sections + tables)"]
    C --> H["C: hybrid_verified (HNSW + FTS RRF + span gate)"]
    A --> DB[("pgvector HNSW")]
    B --> DB
    H --> DB
    DB --> E["Eval Harness: Grounding & Abstention"]
```

| Pipeline | Recall@5 | MRR@10 | Citation Span Prec. | Hallucination Rate | Abstention Acc. | p95 Latency | USD / 1k Q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_fixed` | pending run | pending run | pending run | pending run | pending run | pending run | pending run |
| `clinical_struct` | pending run | pending run | pending run | pending run | pending run | pending run | pending run |
| `hybrid_verified` | pending run | pending run | pending run | pending run | pending run | pending run | pending run |

## Quickstart

```bash
uv sync --dev
cp .env.example .env
docker compose up -d
uv run pytest
```

See [docs/ROADMAP.md](docs/ROADMAP.md) for the 6-slice delivery plan and metric definitions.
