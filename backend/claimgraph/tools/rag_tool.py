"""Hybrid pgvector + lexical retrieval over the dispute policy handbook."""

from __future__ import annotations

from typing import Any

from pgvector import Vector

from claimgraph.config import settings
from claimgraph.db import fetch_all
from claimgraph.ml.embeddings import embed_query


def search_policy_clauses(
    reason_code: str,
    query: str,
    top_k: int | None = None,
    extra_pins: list[str] | None = None,
) -> dict[str, Any]:
    k = top_k or settings.rag_top_k
    vector = embed_query(f"{reason_code}. {query}")
    rows = fetch_all(
        """
        SELECT
            chunk_id,
            policy_code,
            title,
            body,
            reason_codes,
            1 - (embedding <=> %(embedding)s) AS cosine_similarity,
            ts_rank(
                to_tsvector('english', title || ' ' || body),
                plainto_tsquery('english', %(query)s)
            ) AS lexical_rank
        FROM policy_chunks
        WHERE embedding IS NOT NULL
        ORDER BY embedding <=> %(embedding)s
        LIMIT 12
        """,
        {"embedding": Vector(vector.tolist()), "query": query},
    )
    scored = []
    for row in rows:
        reason_boost = 0.15 if reason_code in (row["reason_codes"] or []) else 0.0
        hybrid = 0.7 * float(row["cosine_similarity"]) + 0.3 * float(row["lexical_rank"] or 0.0) + reason_boost
        scored.append(
            {
                "id": row["chunk_id"],
                "policy_code": row["policy_code"],
                "title": row["title"],
                "body": row["body"],
                "cosine_similarity": round(float(row["cosine_similarity"]), 4),
                "lexical_rank": round(float(row["lexical_rank"] or 0.0), 4),
                "hybrid_score": round(hybrid, 4),
            }
        )
    scored.sort(key=lambda item: item["hybrid_score"], reverse=True)
    hits = scored[:k]
    # Keep general clauses, plus every handbook clause for this reason code.
    pinned = ["POL-GEN-01", "POL-GEN-02", "POL-GEN-03", "POL-EVD-01"]
    reason_rows = fetch_all(
        """
        SELECT chunk_id
        FROM policy_chunks
        WHERE %(reason_code)s = ANY(reason_codes)
        """,
        {"reason_code": reason_code},
    )
    pinned.extend(row["chunk_id"] for row in reason_rows)
    if extra_pins:
        pinned.extend(extra_pins)
    pinned = list(dict.fromkeys(pinned))
    have = {hit["id"] for hit in hits}
    missing = [chunk_id for chunk_id in pinned if chunk_id not in have]
    if missing:
        pinned_rows = fetch_all(
            """
            SELECT chunk_id, policy_code, title, body
            FROM policy_chunks
            WHERE chunk_id = ANY(%s)
            """,
            (missing,),
        )
        for row in pinned_rows:
            hits.append(
                {
                    "id": row["chunk_id"],
                    "policy_code": row["policy_code"],
                    "title": row["title"],
                    "body": row["body"],
                    "cosine_similarity": 0.0,
                    "lexical_rank": 0.0,
                    "hybrid_score": 0.0,
                }
            )
    return {"query": query, "reason_code": reason_code, "hits": hits}
