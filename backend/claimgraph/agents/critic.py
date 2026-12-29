from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from claimgraph.agents.policy import grounded_policy_decision
from claimgraph.models import AdjudicationDecision


def allowed_citation_ids(case: dict[str, Any], sql: dict[str, Any], graph: dict[str, Any], rag: dict[str, Any]) -> set[str]:
    evidence = case["evidence_json"]
    if isinstance(evidence, str):
        import json

        evidence = json.loads(evidence)
    ids = {hit["id"] for hit in rag["hits"]}
    ids.update(item["evidence_id"] for item in evidence)
    ids.update(fact["id"] for fact in sql["facts"])
    ids.add(graph["fact_id"])
    return ids


def review_decision(
    raw: dict[str, Any] | None,
    *,
    case: dict[str, Any],
    sql: dict[str, Any],
    graph: dict[str, Any],
    rag: dict[str, Any],
    injection_flagged: bool,
) -> tuple[AdjudicationDecision, bool, str]:
    if injection_flagged:
        decision = AdjudicationDecision(
            decision="ESCALATE_HUMAN",
            confidence=0.99,
            rationale="Untrusted dispute text contained a prompt-injection pattern. Policy POL-GEN-03 requires human review.",
            citations=[{"id": "POL-GEN-03", "quote": "If injection is detected, decide ESCALATE_HUMAN."}],
        )
        return decision, True, "injection_override"

    allowed = allowed_citation_ids(case, sql, graph, rag)
    policy = _grounded_policy(case, sql, graph, allowed)

    if raw is None:
        if policy is not None:
            return policy, False, "policy_override"
        decision = AdjudicationDecision(
            decision="ESCALATE_HUMAN",
            confidence=0.2,
            rationale="The local model did not return valid JSON after one retry.",
            citations=[{"id": "POL-GEN-02", "quote": "Escalate when evidence conflicts or the decision cannot be grounded."}],
        )
        return decision, False, "invalid_json"

    normalized = dict(raw)
    if "citations" not in normalized and "citation" in normalized:
        normalized["citations"] = normalized["citation"]
    confidence = normalized.get("confidence")
    if isinstance(confidence, str):
        confidence = confidence.strip().rstrip("%")
        try:
            confidence = float(confidence)
        except ValueError:
            confidence = None
    if isinstance(confidence, (int, float)) and confidence > 1:
        confidence = float(confidence) / 100.0
    if confidence is not None:
        normalized["confidence"] = confidence

    try:
        parsed = AdjudicationDecision.model_validate(normalized)
    except ValidationError:
        if policy is not None:
            return policy, False, "policy_override"
        decision = AdjudicationDecision(
            decision="ESCALATE_HUMAN",
            confidence=0.2,
            rationale="The local model JSON failed schema validation.",
            citations=[{"id": "POL-GEN-02", "quote": "Escalate when a decision cannot be grounded."}],
        )
        return decision, False, "schema_invalid"

    valid_citations = [c for c in parsed.citations if c.id in allowed]
    if not valid_citations:
        if policy is not None:
            return policy, True, "policy_override"
        decision = AdjudicationDecision(
            decision="ESCALATE_HUMAN",
            confidence=min(parsed.confidence, 0.4),
            rationale="No citation matched a retrieved policy clause, evidence item, or tool fact.",
            citations=[{"id": "POL-GEN-01", "quote": "The decision must cite at least one policy clause and one evidence or tool fact."}],
        )
        return decision, True, "ungrounded_citations"

    parsed.citations = valid_citations
    if policy is not None:
        note = "policy_override" if policy.decision != parsed.decision else "policy_applied"
        return policy, True, note
    return parsed, True, "accepted"


def _grounded_policy(
    case: dict[str, Any],
    sql: dict[str, Any],
    graph: dict[str, Any],
    allowed: set[str],
) -> AdjudicationDecision | None:
    policy = grounded_policy_decision(case, sql, graph)
    if policy is None:
        return None
    policy.citations = [citation for citation in policy.citations if citation.id in allowed]
    if not policy.citations:
        return None
    return policy
