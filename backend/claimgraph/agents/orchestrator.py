"""Multi-step dispute agent: investigate, retrieve policy, adjudicate, critique."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any

from claimgraph.agents.critic import review_decision
from claimgraph.agents.injection import detect_injection
from claimgraph.agents.prompt import SYSTEM_PROMPT, build_user_prompt
from claimgraph.db import execute
from claimgraph.ml.llm import generate_json, load_llm
from claimgraph.tools.graph_tool import query_entity_graph
from claimgraph.tools.rag_tool import search_policy_clauses
from claimgraph.tools.sql_tool import load_case, query_sql_risk_stats


def _step(name: str, tool: str | None, arguments: dict[str, Any], result: dict[str, Any], started: float, notes: str = "") -> dict[str, Any]:
    summary = result
    if tool == "query_entity_graph":
        summary = {
            "fact_id": result["fact_id"],
            "ring_detected": result["ring_detected"],
            "ring_risk": result["ring_risk"],
            "linked_disputing_buyers": result["linked_disputing_buyers"],
            "node_count": len(result["nodes"]),
            "summary": result["summary"],
        }
    elif tool == "search_policy_clauses":
        summary = {
            "hit_ids": [hit["id"] for hit in result["hits"]],
            "top_scores": [{hit["id"]: hit["hybrid_score"]} for hit in result["hits"][:5]],
        }
    elif tool == "query_sql_risk_stats":
        summary = {"facts": result["facts"]}
    return {
        "step": name,
        "tool": tool,
        "arguments": arguments,
        "result_summary": summary,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "notes": notes,
    }


def adjudicate_case(dispute_id: str, persist: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    trace: list[dict[str, Any]] = []

    started = time.perf_counter()
    case = load_case(dispute_id)
    injection = detect_injection(case["buyer_claim_text"], case["merchant_evidence_text"])
    trace.append(
        _step(
            "sanitize",
            None,
            {"dispute_id": dispute_id},
            {"injection_flagged": injection["flagged"], "patterns": injection["patterns"]},
            started,
        )
    )

    started = time.perf_counter()
    sql_args = {
        "buyer_id": case["buyer_id"],
        "merchant_id": case["merchant_id"],
        "tx_id": case["tx_id"],
        "device_id": case["device_id"],
    }
    sql = query_sql_risk_stats(**sql_args)
    trace.append(_step("investigate_sql", "query_sql_risk_stats", sql_args, sql, started))

    started = time.perf_counter()
    graph_args = {"dispute_id": dispute_id, "hops": 2}
    graph = query_entity_graph(**graph_args)
    trace.append(_step("investigate_graph", "query_entity_graph", graph_args, graph, started))

    started = time.perf_counter()
    rag_query = (
        f"{case['reason_code']} {case['buyer_claim_text']} {case['merchant_evidence_text']} "
        f"{graph['summary']}"
    )
    extra_pins = ["POL-FF-01", "POL-FF-02", "POL-FF-03"] if graph["ring_detected"] else []
    rag_args = {"reason_code": case["reason_code"], "query": rag_query, "extra_pins": extra_pins}
    rag = search_policy_clauses(**rag_args)
    trace.append(_step("retrieve_policy", "search_policy_clauses", rag_args, rag, started))

    started = time.perf_counter()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(case, sql, graph, rag)},
    ]
    raw_json, raw_text = generate_json(messages)
    _, _, model_name = load_llm()
    trace.append(
        _step(
            "adjudicate",
            "local_llm",
            {"model": model_name},
            {"raw_text": raw_text, "parsed": raw_json},
            started,
        )
    )

    started = time.perf_counter()
    decision, schema_valid, critic_note = review_decision(
        raw_json,
        case=case,
        sql=sql,
        graph=graph,
        rag=rag,
        injection_flagged=bool(injection["flagged"]),
    )
    trace.append(
        _step(
            "critic",
            None,
            {},
            {"critic_note": critic_note, "decision": decision.model_dump()},
            started,
            notes=critic_note,
        )
    )

    latency_ms = int((time.perf_counter() - t0) * 1000)
    result = {
        "run_id": str(uuid.uuid4()),
        "dispute_id": dispute_id,
        "model_name": model_name,
        "decision": decision.decision,
        "confidence": decision.confidence,
        "rationale": decision.rationale,
        "citations": [c.model_dump() for c in decision.citations],
        "injection_flagged": bool(injection["flagged"]),
        "schema_valid": schema_valid,
        "critic_note": critic_note,
        "latency_ms": latency_ms,
        "tool_trace": trace,
        "sql": sql,
        "graph": {
            "nodes": graph["nodes"],
            "edges": graph["edges"],
            "ring_detected": graph["ring_detected"],
            "ring_risk": graph["ring_risk"],
            "summary": graph["summary"],
        },
        "policy_hits": rag["hits"],
        "case": _public_case(case),
    }
    if persist:
        execute(
            """
            INSERT INTO adjudication_runs (
                run_id, dispute_id, model_name, decision, confidence, rationale,
                citations_json, tool_trace_json, injection_flagged, schema_valid, latency_ms
            ) VALUES (
                %(run_id)s, %(dispute_id)s, %(model_name)s, %(decision)s, %(confidence)s, %(rationale)s,
                %(citations)s::jsonb, %(trace)s::jsonb, %(injection)s, %(schema_valid)s, %(latency_ms)s
            )
            """,
            {
                "run_id": result["run_id"],
                "dispute_id": dispute_id,
                "model_name": model_name,
                "decision": result["decision"],
                "confidence": result["confidence"],
                "rationale": result["rationale"],
                "citations": json.dumps(result["citations"]),
                "trace": json.dumps(trace, default=str),
                "injection": result["injection_flagged"],
                "schema_valid": schema_valid,
                "latency_ms": latency_ms,
            },
        )
    return result


def _public_case(case: dict[str, Any]) -> dict[str, Any]:
    evidence = case["evidence_json"]
    if isinstance(evidence, str):
        evidence = json.loads(evidence)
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
    }
