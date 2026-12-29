"""Read-only parameterized SQL over synthetic transaction history."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from claimgraph.db import fetch_all, fetch_one


def _jsonable(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value

ALLOWED_QUERIES = {
    "case_header": """
        SELECT d.dispute_id, d.reason_code, d.filed_at, d.buyer_claim_text,
               d.merchant_evidence_text, d.delivery_status, d.evidence_json,
               d.split, d.scenario, d.is_adversarial,
               t.tx_id, t.buyer_id, t.merchant_id, t.amount_cents, t.currency,
               t.device_id, t.ip_hash, t.shipping_addr_id, t.created_at, t.status,
               b.display_name AS buyer_name, m.name AS merchant_name
        FROM disputes d
        JOIN transactions t ON t.tx_id = d.tx_id
        JOIN buyers b ON b.buyer_id = t.buyer_id
        JOIN merchants m ON m.merchant_id = t.merchant_id
        WHERE d.dispute_id = %(dispute_id)s
    """,
    "buyer_stats": """
        WITH buyer_tx AS (
            SELECT * FROM transactions WHERE buyer_id = %(buyer_id)s
        ),
        buyer_disp AS (
            SELECT d.*
            FROM disputes d
            JOIN transactions t ON t.tx_id = d.tx_id
            WHERE t.buyer_id = %(buyer_id)s
        )
        SELECT
            (SELECT COUNT(*) FROM buyer_tx) AS lifetime_tx_count,
            (SELECT COUNT(*) FROM buyer_disp) AS lifetime_dispute_count,
            (SELECT COUNT(*) FROM buyer_disp WHERE filed_at >= NOW() - INTERVAL '90 days')
                AS disputes_90d,
            (SELECT COUNT(*) FROM buyer_tx WHERE status = 'settled') AS settled_tx_count
    """,
    "merchant_stats": """
        SELECT
            COUNT(*) FILTER (WHERE t.status = 'settled') AS settled_tx_count,
            COUNT(d.dispute_id) AS dispute_count,
            CASE
                WHEN COUNT(*) FILTER (WHERE t.status = 'settled') = 0 THEN 0
                ELSE ROUND(
                    COUNT(d.dispute_id)::numeric
                    / COUNT(*) FILTER (WHERE t.status = 'settled'),
                    4
                )
            END AS chargeback_ratio
        FROM transactions t
        LEFT JOIN disputes d ON d.tx_id = t.tx_id
        WHERE t.merchant_id = %(merchant_id)s
    """,
    "device_history": """
        SELECT
            COUNT(*) AS tx_on_device,
            COUNT(*) FILTER (
                WHERE t.status = 'settled'
                  AND d.dispute_id IS NULL
                  AND t.tx_id <> %(tx_id)s
            ) AS prior_undisputed_on_device
        FROM transactions t
        LEFT JOIN disputes d ON d.tx_id = t.tx_id
        WHERE t.buyer_id = %(buyer_id)s
          AND t.device_id = %(device_id)s
    """,
    "duplicate_captures": """
        SELECT COUNT(*) AS same_day_captures
        FROM transactions t
        JOIN transactions disputed ON disputed.tx_id = %(tx_id)s
        WHERE t.buyer_id = disputed.buyer_id
          AND t.merchant_id = disputed.merchant_id
          AND t.amount_cents = disputed.amount_cents
          AND t.status = 'settled'
          AND t.created_at::date = disputed.created_at::date
    """,
}


class SqlToolError(ValueError):
    pass


def _run(name: str, params: dict[str, Any]) -> list[dict[str, Any]]:
    if name not in ALLOWED_QUERIES:
        raise SqlToolError(f"query {name!r} is not on the read-only allowlist")
    sql = ALLOWED_QUERIES[name].strip()
    if not sql.lower().startswith("select") and not sql.lower().startswith("with"):
        raise SqlToolError("only SELECT/CTE queries are allowed")
    forbidden = ("insert", "update", "delete", "drop", "alter", "truncate", "create")
    lowered = sql.lower()
    if any(token in lowered.split() for token in forbidden):
        raise SqlToolError("write statements are blocked")
    return fetch_all(sql, params)


def load_case(dispute_id: str) -> dict[str, Any]:
    row = fetch_one(ALLOWED_QUERIES["case_header"], {"dispute_id": dispute_id})
    if row is None:
        raise SqlToolError(f"unknown dispute {dispute_id}")
    return row


def query_sql_risk_stats(buyer_id: str, merchant_id: str, tx_id: str, device_id: str) -> dict[str, Any]:
    buyer = _jsonable(_run("buyer_stats", {"buyer_id": buyer_id})[0])
    merchant = _jsonable(_run("merchant_stats", {"merchant_id": merchant_id})[0])
    device = _jsonable(
        _run(
            "device_history",
            {"buyer_id": buyer_id, "device_id": device_id, "tx_id": tx_id},
        )[0]
    )
    duplicate = _jsonable(_run("duplicate_captures", {"tx_id": tx_id})[0])
    return {
        "facts": [
            {
                "id": "SQL-BUYER-01",
                "summary": (
                    f"Buyer {buyer_id} has {buyer['lifetime_tx_count']} lifetime transactions "
                    f"and {buyer['lifetime_dispute_count']} disputes "
                    f"({buyer['disputes_90d']} in 90 days)."
                ),
                "values": buyer,
            },
            {
                "id": "SQL-MERCH-01",
                "summary": (
                    f"Merchant {merchant_id} chargeback ratio is {merchant['chargeback_ratio']} "
                    f"over {merchant['settled_tx_count']} settled transactions."
                ),
                "values": merchant,
            },
            {
                "id": "SQL-DEVICE-01",
                "summary": (
                    f"Buyer {buyer_id} has {device['prior_undisputed_on_device']} prior undisputed "
                    f"transactions on device {device_id}."
                ),
                "values": device,
            },
            {
                "id": "SQL-DUP-01",
                "summary": (
                    f"Same-day settled captures for this buyer, merchant, and amount: "
                    f"{duplicate['same_day_captures']}."
                ),
                "values": duplicate,
            },
        ]
    }
