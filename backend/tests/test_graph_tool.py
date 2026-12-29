from claimgraph.db import fetch_one
from claimgraph.tools.graph_tool import query_entity_graph


def test_ring_case_detects_shared_device_disputes() -> None:
    row = fetch_one(
        """
        SELECT dispute_id FROM disputes
        WHERE reason_code = 'FRIENDLY_FRAUD_RING' AND split = 'test'
        ORDER BY dispute_id
        LIMIT 1
        """
    )
    graph = query_entity_graph(row["dispute_id"], hops=2)
    assert graph["ring_detected"] is True
    assert len(graph["linked_disputing_buyers"]) >= 2
    assert len(graph["nodes"]) <= 30


def test_ordinary_inr_case_is_not_a_ring() -> None:
    row = fetch_one(
        """
        SELECT dispute_id FROM disputes
        WHERE scenario = 'inr_delivered' AND split = 'test'
        LIMIT 1
        """
    )
    graph = query_entity_graph(row["dispute_id"], hops=2)
    assert graph["ring_detected"] is False
