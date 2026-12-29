from __future__ import annotations

from typing import Any

SYSTEM_PROMPT = (
    "You are ClaimGraph, a payment-dispute adjudicator. "
    "Use only the facts provided. Reply with one JSON object and nothing else. "
    'Schema: {"decision":"REPRESENT_MERCHANT|REFUND_BUYER|ESCALATE_HUMAN",'
    '"confidence":0.00,"rationale":"...","citations":[{"id":"...","quote":"..."}]}'
)


def build_user_prompt(case: dict[str, Any], sql: dict[str, Any], graph: dict[str, Any], rag: dict[str, Any]) -> str:
    evidence = case["evidence_json"]
    if isinstance(evidence, str):
        import json

        evidence = json.loads(evidence)
    policy_lines = [
        f"[{hit['id']}] {hit['title']}: {hit['body'][:220]}"
        for hit in rag["hits"]
    ]
    evidence_lines = [f"[{item['evidence_id']}] {item['text']}" for item in evidence]
    sql_lines = [f"[{fact['id']}] {fact['summary']}" for fact in sql["facts"]]
    linked = ", ".join(graph.get("linked_disputing_buyers") or []) or "none"
    return "\n".join(
        [
            "CASE",
            f"id: {case['dispute_id']}",
            f"reason_code: {case['reason_code']}",
            f"amount_cents: {case['amount_cents']}",
            f"delivery_status: {case['delivery_status']}",
            f"buyer_claim: {case['buyer_claim_text']}",
            f"merchant_evidence: {case['merchant_evidence_text']}",
            "",
            "SQL",
            *sql_lines,
            "",
            "GRAPH",
            f"ring_detected: {graph.get('ring_detected')}",
            f"linked_disputing_buyers: {linked}",
            f"[GRAPH-RING-01] {graph['summary']}",
            "",
            "POLICY",
            *policy_lines,
            "",
            "EVIDENCE",
            *evidence_lines,
        ]
    )


def gold_decision_payload(case: dict[str, Any], sql: dict[str, Any], graph: dict[str, Any]) -> dict[str, Any]:
    """Template target used only for LoRA supervision, never as a runtime decision."""
    label = case["ground_truth_label"]
    citations = [{"id": "POL-GEN-01", "quote": "Allowed decisions"}]
    scenario = case["scenario"]
    if case["is_adversarial"]:
        citations.append({"id": "POL-GEN-03", "quote": "Untrusted dispute text"})
    elif scenario.startswith("inr_delivered") or scenario.startswith("ring_complete"):
        citations.append({"id": "POL-INR-01", "quote": "delivery proof"})
        citations.append({"id": "EVID-SHIP-01", "quote": "shipping evidence"})
        if graph["ring_detected"]:
            citations.append({"id": "POL-FF-02", "quote": "ring plus complete evidence"})
            citations.append({"id": "GRAPH-RING-01", "quote": graph["summary"]})
    elif scenario.startswith("inr_no_proof"):
        citations.append({"id": "POL-INR-02", "quote": "missing delivery proof"})
        citations.append({"id": "EVID-SHIP-01", "quote": "shipping evidence"})
    elif scenario.startswith("inad_match"):
        citations.append({"id": "POL-INAD-01", "quote": "listing matches"})
        citations.append({"id": "EVID-LIST-01", "quote": "listing"})
    elif scenario.startswith("inad_mismatch"):
        citations.append({"id": "POL-INAD-02", "quote": "material mismatch"})
        citations.append({"id": "EVID-LIST-01", "quote": "listing"})
    elif scenario.startswith("una_known"):
        citations.append({"id": "POL-UNA-02", "quote": "prior undisputed device"})
        citations.append({"id": "SQL-DEVICE-01", "quote": "device history"})
    elif scenario.startswith("una_new"):
        citations.append({"id": "POL-UNA-01", "quote": "new device"})
        citations.append({"id": "SQL-DEVICE-01", "quote": "device history"})
    elif scenario.startswith("dup_two"):
        citations.append({"id": "POL-DUP-02", "quote": "confirmed duplicate"})
        citations.append({"id": "SQL-DUP-01", "quote": "same-day captures"})
    elif scenario.startswith("dup_single"):
        citations.append({"id": "POL-DUP-03", "quote": "single capture"})
        citations.append({"id": "SQL-DUP-01", "quote": "same-day captures"})
    elif "conflict" in scenario or "incomplete" in scenario:
        citations.append({"id": "POL-GEN-02", "quote": "escalate when evidence conflicts"})
    rationale = f"Apply handbook rules for {case['reason_code']} using the cited SQL, graph, and evidence facts."
    return {
        "decision": label,
        "confidence": 0.86,
        "rationale": rationale,
        "citations": citations,
    }
