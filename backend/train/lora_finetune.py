"""LoRA fine-tune of Qwen2.5-0.5B-Instruct on synthetic dispute decisions.

Uses 4-bit QLoRA when CUDA and bitsandbytes are available. Otherwise trains a
CPU LoRA adapter in float32. This environment has no GPU, so the CPU path is
the one that can actually run here.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from claimgraph.agents.prompt import SYSTEM_PROMPT, build_user_prompt, gold_decision_payload
from claimgraph.config import ROOT, settings
from claimgraph.db import fetch_all
from claimgraph.tools.graph_tool import query_entity_graph
from claimgraph.tools.rag_tool import search_policy_clauses
from claimgraph.tools.sql_tool import load_case, query_sql_risk_stats

OUT_DIR = settings.adapter_dir
RUN_DIR = ROOT / "artifacts" / "lora-runs"


class ChatDataset(Dataset):
    def __init__(self, rows: list[dict[str, torch.Tensor]]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return self.rows[idx]


def build_sft_examples() -> list[dict[str, str]]:
    cases = fetch_all(
        "SELECT dispute_id FROM disputes WHERE split = 'train' ORDER BY dispute_id"
    )
    examples = []
    for row in cases:
        case = load_case(row["dispute_id"])
        gold = fetch_all(
            "SELECT ground_truth_label, scenario, is_adversarial FROM disputes WHERE dispute_id = %s",
            (row["dispute_id"],),
        )[0]
        case.update(gold)
        sql = query_sql_risk_stats(case["buyer_id"], case["merchant_id"], case["tx_id"], case["device_id"])
        graph = query_entity_graph(case["dispute_id"], hops=2)
        rag = search_policy_clauses(
            case["reason_code"],
            f"{case['reason_code']} {case['buyer_claim_text']} {case['merchant_evidence_text']}",
        )
        target = gold_decision_payload(case, sql, graph)
        examples.append(
            {
                "dispute_id": case["dispute_id"],
                "prompt": build_user_prompt(case, sql, graph, rag),
                "completion": json.dumps(target, separators=(",", ":")),
            }
        )
    return examples


def tokenize_example(tokenizer, prompt: str, completion: str, max_length: int = 896) -> dict[str, torch.Tensor]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": completion},
    ]
    full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    prompt_only = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    full_ids = tokenizer(full, truncation=True, max_length=max_length, return_tensors="pt")
    prompt_ids = tokenizer(prompt_only, truncation=True, max_length=max_length, return_tensors="pt")
    input_ids = full_ids["input_ids"][0]
    labels = input_ids.clone()
    prompt_len = min(prompt_ids["input_ids"].shape[1], labels.shape[0])
    labels[:prompt_len] = -100
    return {"input_ids": input_ids, "attention_mask": full_ids["attention_mask"][0], "labels": labels}


def collate(batch: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    max_len = max(item["input_ids"].shape[0] for item in batch)
    input_ids, attention, labels = [], [], []
    for item in batch:
        pad = max_len - item["input_ids"].shape[0]
        input_ids.append(torch.nn.functional.pad(item["input_ids"], (0, pad), value=pad_id))
        attention.append(torch.nn.functional.pad(item["attention_mask"], (0, pad), value=0))
        labels.append(torch.nn.functional.pad(item["labels"], (0, pad), value=-100))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(attention),
        "labels": torch.stack(labels),
    }


def train(epochs: int = 3, lr: float = 2e-4, max_length: int = 896) -> dict[str, object]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    examples = build_sft_examples()
    (RUN_DIR / "sft_train.json").write_text(json.dumps(examples, indent=2))

    tokenizer = AutoTokenizer.from_pretrained(settings.llm_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_qlora = torch.cuda.is_available()
    load_kwargs: dict[str, object] = {"dtype": torch.float32}
    if use_qlora:
        try:
            from transformers import BitsAndBytesConfig

            load_kwargs = {
                "quantization_config": BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
                "device_map": "auto",
            }
        except Exception:
            use_qlora = False

    model = AutoModelForCausalLM.from_pretrained(settings.llm_model_id, **load_kwargs)
    lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora)
    model.train()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not use_qlora:
        model.to(device)

    tokenized = [tokenize_example(tokenizer, ex["prompt"], ex["completion"], max_length) for ex in examples]
    loader = DataLoader(
        ChatDataset(tokenized),
        batch_size=1,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=lr)

    history = []
    step = 0
    for epoch in range(1, epochs + 1):
        running = 0.0
        n = 0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            running += float(loss.item())
            n += 1
            step += 1
        epoch_loss = running / max(n, 1)
        history.append({"epoch": epoch, "loss": round(epoch_loss, 4), "steps": n})
        print(f"epoch {epoch} loss {epoch_loss:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR)
    tokenizer.save_pretrained(OUT_DIR)
    report = {
        "base_model": settings.llm_model_id,
        "method": "qlora-4bit" if use_qlora else "lora-cpu-fp32",
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "n_examples": len(examples),
        "epochs": epochs,
        "learning_rate": lr,
        "max_length": max_length,
        "lora_r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
        "history": history,
        "adapter_dir": str(OUT_DIR),
    }
    (RUN_DIR / "train_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
