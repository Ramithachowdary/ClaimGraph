import pytest

from claimgraph.ml.llm import generate_text, load_llm


@pytest.mark.llm
def test_local_model_generates_text() -> None:
    _, _, name = load_llm()
    assert "Qwen2.5-0.5B-Instruct" in name
    text = generate_text(
        [
            {"role": "system", "content": "Reply with the single word OK."},
            {"role": "user", "content": "Say OK."},
        ],
        max_new_tokens=8,
    )
    assert isinstance(text, str)
    assert len(text) > 0
