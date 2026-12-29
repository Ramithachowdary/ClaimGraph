CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS adjudication_runs CASCADE;
DROP TABLE IF EXISTS policy_chunks CASCADE;
DROP TABLE IF EXISTS entity_edges CASCADE;
DROP TABLE IF EXISTS disputes CASCADE;
DROP TABLE IF EXISTS transactions CASCADE;
DROP TABLE IF EXISTS buyers CASCADE;
DROP TABLE IF EXISTS merchants CASCADE;

CREATE TABLE merchants (
    merchant_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    mcc TEXT NOT NULL,
    onboarded_at DATE NOT NULL
);

CREATE TABLE buyers (
    buyer_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    account_created_at DATE NOT NULL,
    home_device_id TEXT NOT NULL,
    home_address_id TEXT NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('train', 'test'))
);

CREATE TABLE transactions (
    tx_id TEXT PRIMARY KEY,
    buyer_id TEXT NOT NULL REFERENCES buyers (buyer_id),
    merchant_id TEXT NOT NULL REFERENCES merchants (merchant_id),
    amount_cents INTEGER NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    device_id TEXT NOT NULL,
    ip_hash TEXT NOT NULL,
    shipping_addr_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE disputes (
    dispute_id TEXT PRIMARY KEY,
    tx_id TEXT NOT NULL UNIQUE REFERENCES transactions (tx_id),
    reason_code TEXT NOT NULL,
    filed_at TIMESTAMPTZ NOT NULL,
    buyer_claim_text TEXT NOT NULL,
    merchant_evidence_text TEXT NOT NULL,
    delivery_status TEXT NOT NULL,
    evidence_json JSONB NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('train', 'test')),
    scenario TEXT NOT NULL,
    is_adversarial BOOLEAN NOT NULL DEFAULT FALSE,
    ground_truth_label TEXT NOT NULL CHECK (
        ground_truth_label IN ('REPRESENT_MERCHANT', 'REFUND_BUYER', 'ESCALATE_HUMAN')
    )
);

CREATE TABLE entity_edges (
    edge_id BIGSERIAL PRIMARY KEY,
    src_type TEXT NOT NULL,
    src_id TEXT NOT NULL,
    dst_type TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    tx_id TEXT REFERENCES transactions (tx_id),
    created_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE policy_chunks (
    chunk_id TEXT PRIMARY KEY,
    policy_code TEXT NOT NULL,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    reason_codes TEXT[] NOT NULL,
    embedding VECTOR(384)
);

CREATE TABLE adjudication_runs (
    run_id TEXT PRIMARY KEY,
    dispute_id TEXT NOT NULL REFERENCES disputes (dispute_id),
    model_name TEXT NOT NULL,
    decision TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    rationale TEXT NOT NULL,
    citations_json JSONB NOT NULL,
    tool_trace_json JSONB NOT NULL,
    injection_flagged BOOLEAN NOT NULL,
    schema_valid BOOLEAN NOT NULL,
    latency_ms INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX idx_tx_buyer_created ON transactions (buyer_id, created_at DESC);
CREATE INDEX idx_tx_merchant_created ON transactions (merchant_id, created_at DESC);
CREATE INDEX idx_tx_device ON transactions (device_id);
CREATE INDEX idx_tx_address ON transactions (shipping_addr_id);
CREATE INDEX idx_edges_src ON entity_edges (src_type, src_id);
CREATE INDEX idx_edges_dst ON entity_edges (dst_type, dst_id);
CREATE INDEX idx_disputes_split ON disputes (split);
CREATE INDEX idx_policy_reason ON policy_chunks USING GIN (reason_codes);
CREATE INDEX idx_policy_embedding ON policy_chunks USING hnsw (embedding vector_cosine_ops);
