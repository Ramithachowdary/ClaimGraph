"""2-hop buyer-device-address-merchant entity graph for friendly-fraud rings."""

from __future__ import annotations

from typing import Any

import networkx as nx

from claimgraph.db import fetch_all
from claimgraph.tools.sql_tool import load_case


def _node(kind: str, ident: str) -> str:
    return f"{kind}:{ident}"


def load_graph() -> nx.Graph:
    graph = nx.Graph()
    for edge in fetch_all(
        """
        SELECT src_type, src_id, dst_type, dst_id, relation
        FROM entity_edges
        """
    ):
        src = _node(edge["src_type"], edge["src_id"])
        dst = _node(edge["dst_type"], edge["dst_id"])
        graph.add_edge(src, dst, relation=edge["relation"])
    disputed_buyers = fetch_all(
        """
        SELECT DISTINCT t.buyer_id
        FROM disputes d
        JOIN transactions t ON t.tx_id = d.tx_id
        """
    )
    for row in disputed_buyers:
        node = _node("buyer", row["buyer_id"])
        if node in graph:
            graph.nodes[node]["has_dispute"] = True
    return graph


def query_entity_graph(dispute_id: str, hops: int = 2) -> dict[str, Any]:
    if hops != 2:
        raise ValueError("this tool only supports hops=2")
    case = load_case(dispute_id)
    graph = load_graph()
    buyer_node = _node("buyer", case["buyer_id"])
    device_node = _node("device", case["device_id"])
    address_node = _node("address", case["shipping_addr_id"])
    merchant_node = _node("merchant", case["merchant_id"])

    shared_device_buyers = _linked_buyers(graph, case["device_id"], "device")
    shared_address_buyers = _linked_buyers(graph, case["shipping_addr_id"], "address")
    linked = sorted(set(shared_device_buyers) | set(shared_address_buyers))
    linked_disputing = [b for b in linked if graph.nodes.get(_node("buyer", b), {}).get("has_dispute")]
    ring_detected = len(linked_disputing) >= 2
    ring_risk = 0.0
    if linked:
        ring_risk = round(len(linked_disputing) / max(len(linked), 1), 3)
        if ring_detected:
            ring_risk = max(ring_risk, 0.75)

    # Keep the rendered neighborhood on the dispute entities and buyers who share
    # the device or address. A merchant hub would otherwise pull in unrelated buyers.
    keep = {buyer_node, device_node, address_node, merchant_node}
    for buyer_id in linked:
        keep.add(_node("buyer", buyer_id))
    ego = graph.subgraph([node for node in keep if node in graph]).copy()
    if buyer_node not in ego:
        ego.add_node(buyer_node)

    nodes = []
    for node_id, attrs in ego.nodes(data=True):
        kind, ident = node_id.split(":", 1)
        nodes.append(
            {
                "id": node_id,
                "type": kind,
                "label": ident,
                "has_dispute": bool(attrs.get("has_dispute")),
            }
        )
    edges = [
        {"source": src, "target": dst, "relation": data.get("relation", "linked")}
        for src, dst, data in ego.edges(data=True)
    ]

    summary = (
        f"2-hop neighborhood has {len(nodes)} nodes. "
        f"{len(linked_disputing)} linked buyers on the same device or address have disputes. "
        f"Ring detected: {ring_detected}."
    )
    return {
        "fact_id": "GRAPH-RING-01",
        "hops": hops,
        "buyer_id": case["buyer_id"],
        "device_id": case["device_id"],
        "shipping_addr_id": case["shipping_addr_id"],
        "nodes": nodes[:30],
        "edges": edges[:60],
        "linked_buyers": linked,
        "linked_disputing_buyers": linked_disputing,
        "ring_detected": ring_detected,
        "ring_risk": ring_risk,
        "summary": summary,
    }


def _linked_buyers(graph: nx.Graph, entity_id: str, kind: str) -> list[str]:
    node = _node(kind, entity_id)
    if node not in graph:
        return []
    buyers = []
    for neighbor in graph.neighbors(node):
        if neighbor.startswith("buyer:"):
            buyers.append(neighbor.split(":", 1)[1])
    return sorted(buyers)
