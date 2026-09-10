import pytest

from adhd_screener.clients.llm import CompletionError, LLMClient, Message

from .conftest import OpenAICalls


@pytest.mark.unit
def test_llm_client_initializes_openai_with_configured_url_and_api_key(
    patched_openai: OpenAICalls,
) -> None:
    LLMClient(
        url="http://localhost:1234/v1",
        api_key="test-api-key",
        model="test-model",
    )

    assert patched_openai["base_urls"] == ["http://localhost:1234/v1"]
    assert patched_openai["api_keys"] == ["test-api-key"]


@pytest.mark.unit
def test_message_returns_openai_chat_message_param_for_each_role() -> None:
    assert Message(role="system", content="Instrukcja").to_message_param() == {
        "role": "system",
        "content": "Instrukcja",
    }
    assert Message(role="user", content="Pytanie").to_message_param() == {
        "role": "user",
        "content": "Pytanie",
    }
    assert Message(role="assistant", content="Odpowiedz").to_message_param() == {
        "role": "assistant",
        "content": "Odpowiedz",
    }


@pytest.mark.unit
def test_ask_sends_prompt_with_system_prompt_and_default_generation_settings(
    patched_openai: OpenAICalls,
) -> None:
    client = LLMClient(model="test-model", max_completion_tokens=128)

    response = client.ask(
        prompt="Czy w wypowiedzi jest marker?",
        system_prompt="Odpowiadaj po polsku",
        temperature=0.2,
    )

    assert response == "Tak, odpowiedz testowa"
    assert patched_openai["create_calls"] == [
        {
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "Odpowiadaj po polsku"},
                {"role": "user", "content": "Czy w wypowiedzi jest marker?"},
            ],
            "temperature": 0.2,
            "max_completion_tokens": 128,
            "extra_body": LLMClient.disable_thinking,
        }
    ]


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
def test_chat_persists_history_for_session_and_adds_system_prompt_once(
    patched_openai: OpenAICalls,
) -> None:
    patched_openai["response_contents"] = ["Pierwsza odpowiedz", "Druga odpowiedz"]
    client = LLMClient(model="test-model")

    first_response = client.chat(
        prompt="Pierwsze pytanie",
        session_id="session-1",
        system_prompt="Staly system prompt",
    )
    second_response = client.chat(
        prompt="Drugie pytanie",
        session_id="session-1",
        system_prompt="Ten prompt nie powinien zostac dodany drugi raz",
    )

    assert first_response == "Pierwsza odpowiedz"
    assert second_response == "Druga odpowiedz"
    assert patched_openai["create_calls"][0]["messages"] == [
        {"role": "system", "content": "Staly system prompt"},
        {"role": "user", "content": "Pierwsze pytanie"},
    ]
    assert patched_openai["create_calls"][1]["messages"] == [
        {"role": "system", "content": "Staly system prompt"},
        {"role": "user", "content": "Pierwsze pytanie"},
        {"role": "assistant", "content": "Pierwsza odpowiedz"},
        {"role": "user", "content": "Drugie pytanie"},
    ]


@pytest.mark.unit
def test_chat_keeps_histories_separate_between_sessions(
    patched_openai: OpenAICalls,
) -> None:
    patched_openai["response_contents"] = ["Odpowiedz A", "Odpowiedz B"]
    client = LLMClient(model="test-model")

    client.chat(prompt="Pytanie A", session_id="session-a", system_prompt="System A")
    client.chat(prompt="Pytanie B", session_id="session-b", system_prompt="System B")

    assert patched_openai["create_calls"][0]["messages"] == [
        {"role": "system", "content": "System A"},
        {"role": "user", "content": "Pytanie A"},
    ]
    assert patched_openai["create_calls"][1]["messages"] == [
        {"role": "system", "content": "System B"},
        {"role": "user", "content": "Pytanie B"},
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
