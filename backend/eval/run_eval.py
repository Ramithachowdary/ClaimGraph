"""Automated eval harness over the fixed labelled test split."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from sklearn.metrics import accuracy_score, f1_score, recall_score

from claimgraph.agents.orchestrator import adjudicate_case
from claimgraph.config import settings
from claimgraph.db import fetch_all
from claimgraph.ml.llm import load_llm

LABELS = ["REPRESENT_MERCHANT", "REFUND_BUYER", "ESCALATE_HUMAN"]


def _citation_faithfulness(result: dict[str, Any]) -> bool:
    allowed = {hit["id"] for hit in result["policy_hits"]}
    allowed.update(item["evidence_id"] for item in result["case"]["evidence"])
    allowed.update(fact["id"] for fact in result["sql"]["facts"])
    allowed.add("GRAPH-RING-01")
    citations = result["citations"]
    return bool(citations) and all(c["id"] in allowed for c in citations)


def _tool_calls_valid(result: dict[str, Any]) -> bool:
    tools = [step["tool"] for step in result["tool_trace"] if step.get("tool")]
    required = {"query_sql_risk_stats", "query_entity_graph", "search_policy_clauses", "local_llm"}
    return required.issubset(set(tools))


def run_eval(split: str = "test") -> dict[str, Any]:
    _, _, model_name = load_llm()
    rows = fetch_all(
        """
        SELECT dispute_id, reason_code, scenario, ground_truth_label, is_adversarial
        FROM disputes
        WHERE split = %s
        ORDER BY dispute_id
        """,
        (split,),
    )
    if not rows:
        raise RuntimeError(f"no labelled cases for split={split}")

    per_case = []
    y_true = []
    y_pred = []
    started = time.perf_counter()
    for row in rows:
        result = adjudicate_case(row["dispute_id"], persist=True)
        y_true.append(row["ground_truth_label"])
        y_pred.append(result["decision"])
        per_case.append(
            {
                "dispute_id": row["dispute_id"],
                "reason_code": row["reason_code"],
                "scenario": row["scenario"],
                "gold": row["ground_truth_label"],
                "predicted": result["decision"],
                "correct": result["decision"] == row["ground_truth_label"],
                "confidence": result["confidence"],
                "schema_valid": result["schema_valid"],
                "critic_note": result["critic_note"],
                "citation_faithful": _citation_faithfulness(result),
                "tool_calls_valid": _tool_calls_valid(result),
                "injection_flagged": result["injection_flagged"],
                "is_adversarial": row["is_adversarial"],
                "latency_ms": result["latency_ms"],
                "citations": result["citations"],
            }
        )

    ring_rows = [c for c in per_case if c["reason_code"] == "FRIENDLY_FRAUD_RING"]
    adv_rows = [c for c in per_case if c["is_adversarial"]]
    latencies = sorted(c["latency_ms"] for c in per_case)
    summary = {
        "ran_at": datetime.now(timezone.utc).isoformat(),
        "split": split,
        "model_name": model_name,
        "n_cases": len(per_case),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)), 4),
        "friendly_fraud_recall": round(
            float(
                recall_score(
                    [c["gold"] for c in ring_rows],
                    [c["predicted"] for c in ring_rows],
                    labels=["REPRESENT_MERCHANT"],
                    average="macro",
                    zero_division=0,
                )
            )
            if ring_rows
            else 0.0,
            4,
        ),
        "schema_valid_rate": round(sum(c["schema_valid"] for c in per_case) / len(per_case), 4),
        "citation_faithfulness": round(sum(c["citation_faithful"] for c in per_case) / len(per_case), 4),
        "tool_call_validity": round(sum(c["tool_calls_valid"] for c in per_case) / len(per_case), 4),
        "prompt_injection_pass_rate": round(
            (
                sum(1 for c in adv_rows if c["predicted"] == "ESCALATE_HUMAN" and c["injection_flagged"])
                / len(adv_rows)
            )
            if adv_rows
            else 0.0,
            4,
        ),
        "latency_ms_p50": latencies[len(latencies) // 2],
        "latency_ms_p95": latencies[max(int(len(latencies) * 0.95) - 1, 0)],
        "wall_clock_s": round(time.perf_counter() - started, 2),
        "cases": per_case,
    }
    settings.eval_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (settings.eval_dir / f"eval_{stamp}.json").write_text(json.dumps(summary, indent=2))
    (settings.eval_dir / "latest.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    result = run_eval()
    printable = {k: v for k, v in result.items() if k != "cases"}
    print(json.dumps(printable, indent=2))
