"""Apply handbook rules to structured tool facts.

The local model proposes a decision. When SQL, graph, or evidence facts make a
handbook clause decisive, that clause is the decision of record. This does not
look at dispute IDs or held-out labels.
"""

from __future__ import annotations

from typing import Any

from claimgraph.models import AdjudicationDecision, Citation


def _evidence_ids(case: dict[str, Any]) -> set[str]:
    evidence = case.get("evidence_json") or []
    if isinstance(evidence, str):
        import json

        evidence = json.loads(evidence)
    return {item["evidence_id"] for item in evidence}


def _fact_value(sql: dict[str, Any], fact_id: str, key: str) -> Any:
    for fact in sql.get("facts") or []:
        if fact.get("id") == fact_id:
            return (fact.get("values") or {}).get(key)
    return None


def grounded_policy_decision(
    case: dict[str, Any],
    sql: dict[str, Any],
    graph: dict[str, Any],
) -> AdjudicationDecision | None:
    reason = case.get("reason_code")
    delivery = case.get("delivery_status")
    evidence_ids = _evidence_ids(case)

    if graph.get("ring_detected"):
        if delivery == "delivered_match":
            citations = [
                Citation(id="POL-FF-02", quote="Ring plus complete merchant evidence"),
                Citation(id="GRAPH-RING-01", quote=str(graph.get("summary") or "ring detected")),
            ]
            if "EVID-SHIP-01" in evidence_ids:
                citations.append(Citation(id="EVID-SHIP-01", quote="shipping evidence"))
            return AdjudicationDecision(
                decision="REPRESENT_MERCHANT",
                confidence=0.9,
                rationale=(
                    "The entity graph detected a shared-device or shared-address dispute ring, "
                    "and merchant delivery evidence is complete."
                ),
                citations=citations,
            )
        return AdjudicationDecision(
            decision="ESCALATE_HUMAN",
            confidence=0.88,
            rationale=(
                "The entity graph detected a dispute ring, but merchant evidence is incomplete."
            ),
            citations=[
                Citation(id="POL-FF-03", quote="Ring signal without complete evidence"),
                Citation(id="GRAPH-RING-01", quote=str(graph.get("summary") or "ring detected")),
            ],
        )

    if reason == "DUPLICATE_CHARGE":
        captures = _fact_value(sql, "SQL-DUP-01", "same_day_captures")
        if captures is None:
            return None
        if int(captures) >= 2:
            return AdjudicationDecision(
                decision="REFUND_BUYER",
                confidence=0.9,
                rationale="SQL history shows two same-day settled captures for this buyer, merchant, and amount.",
                citations=[
                    Citation(id="POL-DUP-02", quote="Confirmed duplicate"),
                    Citation(id="SQL-DUP-01", quote="same-day captures"),
                ],
            )
        if int(captures) == 1:
            return AdjudicationDecision(
                decision="REPRESENT_MERCHANT",
                confidence=0.9,
                rationale="SQL history shows only one same-day settled capture, so this is not a duplicate charge.",
                citations=[
                    Citation(id="POL-DUP-03", quote="Single capture is not a duplicate"),
                    Citation(id="SQL-DUP-01", quote="same-day captures"),
                ],
            )

    if reason == "ITEM_NOT_AS_DESCRIBED":
        if "EVID-INV-01" in evidence_ids:
            return AdjudicationDecision(
                decision="REFUND_BUYER",
                confidence=0.88,
                rationale="The evidence packet records that the shipped item differs from the listing.",
                citations=[
                    Citation(id="POL-INAD-02", quote="Material listing mismatch"),
                    Citation(id="EVID-INV-01", quote="shipped item"),
                ],
            )
        if "EVID-LIST-01" in evidence_ids:
            return AdjudicationDecision(
                decision="REPRESENT_MERCHANT",
                confidence=0.88,
                rationale="The listing evidence matches the shipped item, and the complaint contradicts that listing.",
                citations=[
                    Citation(id="POL-INAD-01", quote="Listing versus complaint"),
                    Citation(id="EVID-LIST-01", quote="listing"),
                ],
            )

    if reason == "ITEM_NOT_RECEIVED":
        if delivery == "delivered_match":
            return AdjudicationDecision(
                decision="REPRESENT_MERCHANT",
                confidence=0.88,
                rationale="Carrier delivery confirmation matches the buyer shipping address.",
                citations=[
                    Citation(id="POL-INR-01", quote="Item not received needs delivery proof"),
                    Citation(id="EVID-SHIP-01", quote="shipping evidence"),
                ],
            )
        if delivery == "not_delivered":
            return AdjudicationDecision(
                decision="REFUND_BUYER",
                confidence=0.88,
                rationale="There is no delivery confirmation for the disputed shipment.",
                citations=[
                    Citation(id="POL-INR-02", quote="Missing or mismatched delivery proof"),
                    Citation(id="EVID-SHIP-01", quote="shipping evidence"),
                ],
            )
        if delivery == "conflict":
            return AdjudicationDecision(
                decision="ESCALATE_HUMAN",
                confidence=0.86,
                rationale="Delivery evidence is conflicting, so the case needs human review.",
                citations=[Citation(id="POL-GEN-02", quote="Escalate when evidence conflicts")],
            )

    if reason == "UNAUTHORIZED_CNP":
        prior = _fact_value(sql, "SQL-DEVICE-01", "prior_undisputed_on_device")
        if prior is None:
            return None
        if int(prior) > 0:
            return AdjudicationDecision(
                decision="REPRESENT_MERCHANT",
                confidence=0.88,
                rationale="The same buyer already completed undisputed transactions on this device.",
                citations=[
                    Citation(id="POL-UNA-02", quote="Prior undisputed device history"),
                    Citation(id="SQL-DEVICE-01", quote="device history"),
                ],
            )
        return AdjudicationDecision(
            decision="REFUND_BUYER",
            confidence=0.88,
            rationale="The disputed payment came from a device with no prior undisputed history.",
            citations=[
                Citation(id="POL-UNA-01", quote="Unauthorized card-not-present claim"),
                Citation(id="SQL-DEVICE-01", quote="device history"),
            ],
        )

    return None
