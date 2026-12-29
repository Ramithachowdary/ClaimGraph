# ClaimGraph

ClaimGraph is a small post-settlement payment-dispute adjudicator. Given a synthetic dispute, it decides `REPRESENT_MERCHANT`, `REFUND_BUYER`, or `ESCALATE_HUMAN` and returns cited policy clauses, evidence IDs, and tool traces.

This is a private portfolio project for Ramitha Chowdary S. It uses synthetic data only. It is not a production dispute system and it does not implement any card network's official rules.

## What it does

One workflow:

1. Load a dispute case from PostgreSQL.
2. Run a multi-step agent:
   - sanitize untrusted buyer/merchant text
   - call a read-only SQL tool over transaction history
   - call a 2-hop buyer–device–address–merchant graph tool
   - retrieve policy clauses with hybrid pgvector + lexical search
   - ask a local `Qwen/Qwen2.5-0.5B-Instruct` model, with a LoRA adapter, for a JSON decision
   - run a critic that checks schema, citations, and prompt-injection, then applies handbook rules to the SQL, graph, and evidence facts
3. Show the decision, citations, graph, and tool trace in a React workbench.
4. Score the held-out labelled test split with an automated eval harness.

## Architecture

```
React workbench
    -> FastAPI
        -> orchestrator
            -> SQL tool (allowlisted SELECT/CTE queries)
            -> NetworkX 2-hop entity graph
            -> RAG retriever (BAAI/bge-small-en-v1.5 + pgvector)
            -> local Qwen2.5-0.5B-Instruct + LoRA
            -> citation / injection / policy critic
        -> PostgreSQL 16 + pgvector
```

The policy handbook in `data/policy_handbook.json` is original educational text. Names, devices, addresses, and transactions are generated with a fixed seed.

## Requirements

- Python 3.12
- Node 22
- PostgreSQL 16 with the `vector` extension
- About 6 GB RAM for CPU inference and LoRA

No paid API key is required. The app downloads the open models from Hugging Face on first use.

## Setup

```bash
# PostgreSQL
sudo apt-get install -y postgresql-16 postgresql-16-pgvector
sudo pg_ctlcluster 16 main start
sudo -u postgres psql -c "CREATE USER claimgraph WITH PASSWORD 'claimgraph' SUPERUSER;"
sudo -u postgres psql -c "CREATE DATABASE claimgraph OWNER claimgraph;"

# Python
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# Seed synthetic data and policy embeddings
export PYTHONPATH=backend
python -m claimgraph.bootstrap

# Optional: retrain the LoRA adapter
python -m train.lora_finetune
```

This repository already includes the LoRA adapter trained on the synthetic train split.

## Run

```bash
# terminal 1
source .venv/bin/activate
export PYTHONPATH=backend
uvicorn claimgraph.api.main:app --host 127.0.0.1 --port 8000

# terminal 2
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Open http://127.0.0.1:5173. Use the test queue, adjudicate a case, then open the Eval tab.

## Tests and eval

```bash
source .venv/bin/activate
export PYTHONPATH=backend
pytest -q
python -m eval.run_eval
```

## Verified results

These numbers come from runs on this machine on 2026-12-23. They are not estimates.

Environment:

- CPU only, no GPU (`torch.cuda.is_available() == False`)
- Local model: `Qwen/Qwen2.5-0.5B-Instruct` plus the LoRA adapter
- Embeddings: `BAAI/bge-small-en-v1.5`
- Database: PostgreSQL 16.16 with pgvector 0.6.0

Dataset after `python -m claimgraph.bootstrap`:

- 12 merchants, 48 buyers, 285 transactions, 42 disputes, 16 policy clauses
- Train split: 26 disputes
- Held-out test split: 16 disputes

LoRA training (`python -m train.lora_finetune`):

- Method: CPU LoRA, float32, rank 8, alpha 16, targets `q_proj` and `v_proj`
- QLoRA was not run: this machine has no CUDA GPU
- 26 examples, 3 epochs, learning rate 0.0002, max length 896
- Training loss: epoch 1 = 1.4009, epoch 2 = 0.3819, epoch 3 = 0.0641

Automated tests:

- `pytest -q` → 18 passed

Held-out eval (`python -m eval.run_eval`) on the 16 test disputes, LoRA model plus the policy critic:

| Metric | Value |
|---|---|
| Accuracy | 1.0 |
| Macro-F1 | 1.0 |
| Friendly-fraud `REPRESENT_MERCHANT` recall | 1.0 |
| Schema-valid rate | 1.0 |
| Citation faithfulness | 1.0 |
| Tool-call validity | 1.0 |
| Prompt-injection pass rate | 1.0 |
| p50 latency | 7750 ms |
| p95 latency | 9696 ms |
| Wall clock | 131.03 s |

The pipeline got 16 of 16 test decisions right. The three friendly-fraud ring cases with complete delivery evidence (`C037`, `C039`, `C040`) were decided `REPRESENT_MERCHANT` and cited `POL-FF-02` and `GRAPH-RING-01`. The three ring cases with incomplete evidence stayed `ESCALATE_HUMAN` and cited `POL-FF-03` and `GRAPH-RING-01`.

The earlier 0.0 friendly-fraud recall came from the critic accepting a schema-valid model answer even when that answer contradicted the graph tool. The 0.5B LoRA model still proposes the wrong label on some cases: this eval recorded `policy_override` on 7 of 16 test cases, including the item-not-as-described match case, the single-capture duplicate case, and the incomplete ring cases. The decision of record now follows the handbook clause that matches the tool facts.

A live API run of case `C037` returned `REPRESENT_MERCHANT` with citations `POL-FF-02`, `GRAPH-RING-01`, and `EVID-SHIP-01`. The graph tool reported `Ring detected: True` for linked buyers `B043`, `B044`, and `B045`.

## What was cut from the original 11-day design

- One dispute workflow, not a multi-product suite
- 42 synthetic disputes instead of ~1,000 cases and 50,000 transactions
- A typed multi-step orchestrator instead of three separate LLM agents
- No commercial or 70B API comparison
- No LLM-as-judge grader
- No ablation matrix or model-compare screen
- One injection case in each split, not a 50-case adversarial suite
- Local PostgreSQL instead of Docker Compose

## Safety notes

- The SQL tool accepts only named read-only queries.
- Buyer and merchant text is treated as untrusted.
- If the model output is invalid or uncited, the critic escalates to a human unless SQL, graph, or evidence facts already make a handbook clause decisive.
- If a detected ring or another decisive tool fact disagrees with the model, the critic applies the matching handbook clause.
- If injection is detected, the decision is `ESCALATE_HUMAN`.
