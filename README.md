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

| Pipeline | Recall@5 | MRR@10 | Citation Span Prec. | Hallucination Rate | Abstention Acc. | Retr. p95 | E2E p95 | USD / 1k Q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `naive_fixed` | 0.812 | 0.763 | 47.6% | 52.4% | 60.0% | 5 ms | 3997 ms | $2.97 |
| `clinical_struct` | 0.875 | 0.825 | 91.3% | 8.7% | 95.0% | 4 ms | 5534 ms | $1.89 |
| `hybrid_verified` | 0.812 | 0.743 | 100.0% | 0.0% | 100.0% | 9 ms | 5464 ms | $1.67 |

## Quickstart

```bash
uv sync --dev
cp .env.example .env
docker compose up -d
uv run pytest
```

## Real Failure Mode: Why `naive_fixed` Hallucinates

On `PMC7262788` (ACTT-1) and `NCT04280705`, a 512-token sliding window splits clinical Markdown tables and eligibility lists mid-section:

- **`naive_fixed` chunk:** `| Acute kidney injury | 21 (3.9%) | 28 (5.4%) |` *(column headers `| Event | Remdesivir | Placebo |` severed into the previous chunk, or `Exclusion Criteria:` detached from `eGFR < 30 mL/min`)* → model swaps arms or cites an ungrounded span (**52.4% hallucination rate**).
- **`clinical_struct` / `hybrid_verified` chunk:** preserves `PMC7262788/Table 1` + `| Event | Remdesivir | Placebo |` on every split chunk and verifies every quoted span via `ExactSpanVerifier` (**0.0% hallucination rate**, **100.0% abstention accuracy** on 20 queries).

See [docs/ROADMAP.md](docs/ROADMAP.md) for the delivery plan and metric definitions. Licensed under [MIT](LICENSE).
