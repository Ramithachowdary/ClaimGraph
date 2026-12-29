import pytest

from claimgraph.tools.sql_tool import ALLOWED_QUERIES, SqlToolError, _run, load_case, query_sql_risk_stats


def test_allowlist_rejects_unknown_query() -> None:
    with pytest.raises(SqlToolError):
        _run("drop_everything", {})


def test_allowlist_queries_are_read_only() -> None:
    for sql in ALLOWED_QUERIES.values():
        lowered = sql.lower()
        assert "insert " not in lowered
        assert "update " not in lowered
        assert "delete " not in lowered


def test_sql_risk_stats_returns_cited_facts() -> None:
    case = load_case("C001")
    stats = query_sql_risk_stats(case["buyer_id"], case["merchant_id"], case["tx_id"], case["device_id"])
    ids = {fact["id"] for fact in stats["facts"]}
    assert ids == {"SQL-BUYER-01", "SQL-MERCH-01", "SQL-DEVICE-01", "SQL-DUP-01"}
    merchant = next(fact for fact in stats["facts"] if fact["id"] == "SQL-MERCH-01")
    assert isinstance(merchant["values"]["chargeback_ratio"], float)
