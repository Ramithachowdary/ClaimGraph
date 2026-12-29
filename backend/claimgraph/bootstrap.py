"""Create schema, load synthetic data, and index policy embeddings."""

from __future__ import annotations

import json
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from claimgraph.config import settings
from claimgraph.data_gen import generate_world
from claimgraph.ml.embeddings import embed_texts


def apply_schema(conn: psycopg.Connection) -> None:
    schema = Path(__file__).with_name("schema.sql").read_text()
    with conn.cursor() as cur:
        cur.execute(schema)
    conn.commit()


def load_world(conn: psycopg.Connection) -> dict[str, int]:
    world = generate_world()
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO merchants (merchant_id, name, mcc, onboarded_at)
            VALUES (%(merchant_id)s, %(name)s, %(mcc)s, %(onboarded_at)s)
            """,
            world["merchants"],
        )
        cur.executemany(
            """
            INSERT INTO buyers (
                buyer_id, display_name, account_created_at, home_device_id, home_address_id, split
            ) VALUES (
                %(buyer_id)s, %(display_name)s, %(account_created_at)s,
                %(home_device_id)s, %(home_address_id)s, %(split)s
            )
            """,
            world["buyers"],
        )
        cur.executemany(
            """
            INSERT INTO transactions (
                tx_id, buyer_id, merchant_id, amount_cents, currency, device_id,
                ip_hash, shipping_addr_id, created_at, status
            ) VALUES (
                %(tx_id)s, %(buyer_id)s, %(merchant_id)s, %(amount_cents)s, %(currency)s,
                %(device_id)s, %(ip_hash)s, %(shipping_addr_id)s, %(created_at)s, %(status)s
            )
            """,
            world["transactions"],
        )
        for dispute in world["disputes"]:
            cur.execute(
                """
                INSERT INTO disputes (
                    dispute_id, tx_id, reason_code, filed_at, buyer_claim_text,
                    merchant_evidence_text, delivery_status, evidence_json, split,
                    scenario, is_adversarial, ground_truth_label
                ) VALUES (
                    %(dispute_id)s, %(tx_id)s, %(reason_code)s, %(filed_at)s, %(buyer_claim_text)s,
                    %(merchant_evidence_text)s, %(delivery_status)s, %(evidence_json)s::jsonb, %(split)s,
                    %(scenario)s, %(is_adversarial)s, %(ground_truth_label)s
                )
                """,
                dispute,
            )
        cur.executemany(
            """
            INSERT INTO entity_edges (
                src_type, src_id, dst_type, dst_id, relation, tx_id, created_at
            ) VALUES (
                %(src_type)s, %(src_id)s, %(dst_type)s, %(dst_id)s, %(relation)s, %(tx_id)s, %(created_at)s
            )
            """,
            world["edges"],
        )
    conn.commit()
    return {
        "merchants": len(world["merchants"]),
        "buyers": len(world["buyers"]),
        "transactions": len(world["transactions"]),
        "disputes": len(world["disputes"]),
        "edges": len(world["edges"]),
    }


def index_policies(conn: psycopg.Connection) -> int:
    handbook = json.loads(settings.policy_path.read_text())
    clauses = handbook["clauses"]
    vectors = embed_texts([f"{c['title']}. {c['body']}" for c in clauses])
    with conn.cursor() as cur:
        for clause, vector in zip(clauses, vectors, strict=True):
            cur.execute(
                """
                INSERT INTO policy_chunks (chunk_id, policy_code, title, body, reason_codes, embedding)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    clause["chunk_id"],
                    clause["policy_code"],
                    clause["title"],
                    clause["body"],
                    clause["reason_codes"],
                    vector.tolist(),
                ),
            )
    conn.commit()
    return len(clauses)


def bootstrap() -> dict[str, int]:
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        apply_schema(conn)
        counts = load_world(conn)
        counts["policy_chunks"] = index_policies(conn)
    labels = []
    with psycopg.connect(settings.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT dispute_id, split, reason_code, scenario, ground_truth_label, is_adversarial
                FROM disputes
                ORDER BY dispute_id
                """
            )
            for row in cur.fetchall():
                labels.append(
                    {
                        "dispute_id": row[0],
                        "split": row[1],
                        "reason_code": row[2],
                        "scenario": row[3],
                        "ground_truth_label": row[4],
                        "is_adversarial": row[5],
                    }
                )
    out = settings.eval_dir
    out.mkdir(parents=True, exist_ok=True)
    (settings.policy_path.parent / "labelled_cases.json").write_text(json.dumps(labels, indent=2))
    return counts


if __name__ == "__main__":
    print(json.dumps(bootstrap(), indent=2))
