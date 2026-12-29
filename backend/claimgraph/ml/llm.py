from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from claimgraph.config import settings

JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


@lru_cache(maxsize=1)
def load_llm() -> tuple[Any, Any, str]:
    tokenizer = AutoTokenizer.from_pretrained(settings.llm_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(settings.llm_model_id, dtype=torch.float32)
    model_name = settings.llm_model_id
    adapter = settings.adapter_dir
    if adapter.exists() and (adapter / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(adapter))
        model_name = f"{settings.llm_model_id}+lora"
    model.eval()
    return model, tokenizer, model_name


def generate_text(messages: list[dict[str, str]], max_new_tokens: int | None = None) -> str:
    model, tokenizer, _ = load_llm()
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([prompt], return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens or settings.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    new_tokens = output[0][inputs.input_ids.shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def extract_json(text: str) -> dict[str, Any] | None:
    match = JSON_RE.search(text)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def generate_json(messages: list[dict[str, str]]) -> tuple[dict[str, Any] | None, str]:
    raw = generate_text(messages)
    parsed = extract_json(raw)
    if parsed is not None:
        return parsed, raw
    retry_messages = messages + [
        {"role": "assistant", "content": raw},
        {
            "role": "user",
            "content": "Return only one JSON object with keys decision, confidence, rationale, citations.",
        },
    ]
    raw_retry = generate_text(retry_messages)
    return extract_json(raw_retry), raw_retry
