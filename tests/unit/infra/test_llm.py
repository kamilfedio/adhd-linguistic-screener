import logging

import pytest
from loguru import logger

from adhd_screener.infra.llm import CompletionError, LLMClient

from .conftest import OpenAICalls


@pytest.mark.unit
def test_ask_allows_overriding_model_token_limit_and_thinking_flag(
    patched_openai: OpenAICalls,
) -> None:
    client = LLMClient(model="default-model", max_completion_tokens=128)

    client.ask(
        prompt="Przeanalizuj segment",
        model="override-model",
        max_completion_tokens=32,
        disable_thinking=False,
    )

    assert patched_openai["create_calls"] == [
        {
            "model": "override-model",
            "messages": [{"role": "user", "content": "Przeanalizuj segment"}],
            "temperature": 0.0,
            "max_completion_tokens": 32,
            "extra_body": None,
        }
    ]


@pytest.mark.unit
def test_ask_raises_completion_error_when_response_has_no_text_content(
    patched_openai: OpenAICalls,
) -> None:
    patched_openai["response_contents"] = [None]
    client = LLMClient(model="test-model")

    with pytest.raises(
        CompletionError, match="LLM response did not contain text content"
    ):
        client.ask(prompt="Pytanie")


@pytest.mark.unit
def test_logs_never_contain_prompt_or_response_text(
    patched_openai: OpenAICalls, caplog: pytest.LogCaptureFixture
) -> None:
    sentinel = "SENTINEL-Jan-Kowalski-4711"
    patched_openai["response_contents"] = [f"ask {sentinel}"]
    records: list[str] = []
    sink = logger.add(lambda m: records.append(str(m)), level="DEBUG")
    caplog.set_level(logging.DEBUG)
    try:
        client = LLMClient(model="test-model")
        client.ask(prompt=f"prompt {sentinel}", system_prompt=f"system {sentinel}")
    finally:
        logger.remove(sink)

    assert any("response_chars=" in r for r in records)
    assert not [r for r in records if sentinel in r]
    assert sentinel not in caplog.text
