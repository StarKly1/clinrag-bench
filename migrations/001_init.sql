CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source TEXT NOT NULL CHECK (source IN ('clinicaltrials', 'pmc')),
    title TEXT NOT NULL,
    nct_id TEXT,
    pmcid TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    pipeline TEXT NOT NULL CHECK (
        pipeline IN ('naive_fixed', 'clinical_struct', 'hybrid_verified')
    ),
    section_type TEXT NOT NULL,
    section_path TEXT NOT NULL,
    chunk_index INTEGER NOT NULL CHECK (chunk_index >= 0),
    content TEXT NOT NULL,
    token_count INTEGER NOT NULL CHECK (token_count > 0),
    nct_id TEXT,
    pmcid TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(768) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('english', coalesce(section_path, '') || ' ' || content)
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_pipeline_section ON chunks (pipeline, section_type);
CREATE INDEX IF NOT EXISTS idx_chunks_nct_id ON chunks (nct_id) WHERE nct_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_chunks_pmcid ON chunks (pmcid) WHERE pmcid IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);
