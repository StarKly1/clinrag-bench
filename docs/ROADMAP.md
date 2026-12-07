# Delivery Roadmap

Each slice is scoped to `<350` hand-authored LOC, a single concern, and an independent CI/test gate.

| Slice | Branch | Concern | Verification Gate |
| :--- | :--- | :--- | :--- |
| 1 | `main` | Bootstrap (`uv`, `ruff`, strict `pyright`, `pytest`, `pgvector:pg17` compose, CI, `README.md` skeleton) | `ruff`, `pyright`, `pytest`, local Git identity lock |
| 2 | `feat/db-schema-pgvector` | SQL migrations (`vector`, HNSW cosine + GIN FTS indexes), `psycopg` runner, `EXPLAIN ANALYZE` plan helper | SQL/plan unit tests + `pgvector:pg17` integration |
| 3 | `feat/dataset-ingestion` | `ClinicalTrials.gov` v2 + OA PMC XML fetcher, offline fixtures, golden QA & adversarial traps | Offline fixture & span-validity tests |
| 4 | `feat/chunking-pipelines` | `naive_fixed` vs `clinical_struct` (table/criteria-preserving) chunkers, `google-genai` embedder protocol | Table header & criteria preservation tests |
| 5 | `feat/hybrid-verified-rag` | Dense HNSW, Postgres FTS+RRF (`k=60`) hybrid retriever, `[NCT.../Section]` span citations & abstention gate | RRF ranking, citation verification, abstention tests |
| 6 | `feat/eval-harness` | Reproducible eval CLI (`Recall@5`, `MRR@10`, Citation Span Prec., Hallucination Rate, Abstention Acc., p95, USD/1k) | Deterministic metric tests + full benchmark run |
| 7 | `feat/slice-7-retrieval-and-verifiers` | Section-path chunk context, OR-based length-normalized FTS + study-ID metadata filter, honest full-query abstention accuracy, pluggable `OpenAICompatibleJudge` / `CompositeClaimVerifier`, `gemini-3.5-flash-lite` default | `ruff`, strict `pyright`, 23 unit tests + live `pgvector:pg17` integration & benchmark re-run |
| 8 | `feat/slice-8-interview-grade-polish` | Separate `Retr. p95` vs retry-adjusted `E2E p95`, span/section-level Recall@5 & MRR@10, 8 unfiltered cross-trial queries (20 total), RRF-aware `ThresholdAbstentionGate`, MIT `LICENSE`, failure-mode walkthrough | `ruff`, strict `pyright`, 23 unit tests + live `pgvector:pg17` 20-query benchmark |
