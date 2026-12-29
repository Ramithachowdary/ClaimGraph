from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CLAIMGRAPH_", extra="ignore")

    database_url: str = "postgresql://claimgraph:claimgraph@127.0.0.1:5432/claimgraph"
    llm_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    embed_model_id: str = "BAAI/bge-small-en-v1.5"
    adapter_dir: Path = ROOT / "artifacts" / "lora-adapter"
    eval_dir: Path = ROOT / "artifacts" / "eval"
    policy_path: Path = ROOT / "data" / "policy_handbook.json"
    embed_dim: int = 384
    rag_top_k: int = 5
    max_new_tokens: int = 220
    seed: int = 42


settings = Settings()
