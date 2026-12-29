from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from claimgraph.agents.orchestrator import adjudicate_case
from claimgraph.config import settings
from claimgraph.db import fetch_all, fetch_one
from claimgraph.ml.llm import load_llm
from claimgraph.tools.graph_tool import query_entity_graph
from claimgraph.tools.sql_tool import SqlToolError, load_case

app = FastAPI(title="ClaimGraph", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    db_ok = fetch_one("SELECT 1 AS ok") is not None
    _, _, model_name = load_llm()
    adapter_loaded = model_name.endswith("+lora")
    return {
        "status": "ok" if db_ok else "degraded",
        "database": db_ok,
        "model": model_name,
        "adapter_loaded": adapter_loaded,
    }


@app.get("/api/cases")
def list_cases(split: str | None = None) -> dict[str, Any]:
    sql = """
        SELECT d.dispute_id, d.reason_code, d.filed_at, d.delivery_status, d.split,
               t.amount_cents, t.currency, t.buyer_id, t.merchant_id,
               b.display_name AS buyer_name, m.name AS merchant_name,
               r.decision AS last_decision
        FROM disputes d
        JOIN transactions t ON t.tx_id = d.tx_id
        JOIN buyers b ON b.buyer_id = t.buyer_id
        JOIN merchants m ON m.merchant_id = t.merchant_id
        LEFT JOIN LATERAL (
            SELECT decision
            FROM adjudication_runs
            WHERE dispute_id = d.dispute_id
            ORDER BY created_at DESC
            LIMIT 1
        ) r ON TRUE
    """
    params: dict[str, Any] = {}
    if split:
        sql += " WHERE d.split = %(split)s"
        params["split"] = split
    sql += " ORDER BY d.dispute_id"
    rows = fetch_all(sql, params)
    for row in rows:
        row["filed_at"] = row["filed_at"].isoformat()
    return {"cases": rows}


@app.get("/api/cases/{dispute_id}")
def get_case(dispute_id: str) -> dict[str, Any]:
    try:
        case = load_case(dispute_id)
    except SqlToolError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    evidence = case["evidence_json"]
    latest = fetch_one(
        """
        SELECT run_id, model_name, decision, confidence, rationale, citations_json,
               tool_trace_json, injection_flagged, schema_valid, latency_ms, created_at
        FROM adjudication_runs
        WHERE dispute_id = %s
        ORDER BY created_at DESC
        LIMIT 1
        """,
        (dispute_id,),
    )
    if latest:
        latest["created_at"] = latest["created_at"].isoformat()
    return {
        "dispute_id": case["dispute_id"],
        "reason_code": case["reason_code"],
        "amount_cents": case["amount_cents"],
        "currency": case["currency"],
        "buyer_id": case["buyer_id"],
        "merchant_id": case["merchant_id"],
        "buyer_name": case["buyer_name"],
        "merchant_name": case["merchant_name"],
        "buyer_claim_text": case["buyer_claim_text"],
        "merchant_evidence_text": case["merchant_evidence_text"],
        "delivery_status": case["delivery_status"],
        "evidence": evidence,
        "filed_at": case["filed_at"].isoformat(),
        "is_adversarial": case["is_adversarial"],
        "latest_run": latest,
    }


@app.post("/api/cases/{dispute_id}/adjudicate")
def adjudicate(dispute_id: str) -> dict[str, Any]:
    try:
        load_case(dispute_id)
    except SqlToolError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return adjudicate_case(dispute_id, persist=True)


@app.get("/api/cases/{dispute_id}/graph")
def case_graph(dispute_id: str) -> dict[str, Any]:
    try:
        load_case(dispute_id)
    except SqlToolError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return query_entity_graph(dispute_id, hops=2)


@app.get("/api/eval/summary")
def eval_summary() -> dict[str, Any]:
    path = settings.eval_dir / "latest.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No eval run has been saved yet.")
    return json.loads(path.read_text())
