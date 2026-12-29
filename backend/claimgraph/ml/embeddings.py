from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from claimgraph.config import settings


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(settings.embed_model_id)


def embed_texts(texts: list[str]) -> np.ndarray:
    vectors = _model().encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    # bge-small-en-v1.5 retrieval instruction for short queries.
    instructed = f"Represent this sentence for searching relevant passages: {text}"
    return embed_texts([instructed])[0]
