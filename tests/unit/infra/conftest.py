from typing import Any, TypedDict

import numpy as np
import pytest
from sentence_transformers.sentence_transformer import SentenceTransformer

import adhd_screener.infra.llm as llm_module
from tests.fakes import deterministic_embedding


class SentenceTransformerCalls(TypedDict):
    model_names: list[str]
    encoded_texts: list[str | list[str]]
    normalize_embeddings: list[bool | None]
    prompt_names: list[str | None]


@pytest.fixture
def patched_sentence_transformer(
    monkeypatch: pytest.MonkeyPatch,
) -> SentenceTransformerCalls:
    calls: SentenceTransformerCalls = {
        "model_names": [],
        "encoded_texts": [],
        "normalize_embeddings": [],
        "prompt_names": [],
    }

    def init_without_download(
        self: SentenceTransformer,
        model_name_or_path: str | None = None,
        *_args: Any,
        **_kwargs: Any,
    ) -> None:
        del self
        calls["model_names"].append(model_name_or_path or "")

    def encode_without_model(
        self: SentenceTransformer,
        sentences: str | list[str],
        *_args: Any,
        normalize_embeddings: bool | None = None,
        prompt_name: str | None = None,
        **_kwargs: Any,
    ) -> Any:
        del self
        calls["encoded_texts"].append(sentences)
        calls["normalize_embeddings"].append(normalize_embeddings)
        calls["prompt_names"].append(prompt_name)
        if isinstance(sentences, list):
            return np.array(
                [deterministic_embedding(sentence) for sentence in sentences],
                dtype=float,
            )
        return np.array(deterministic_embedding(sentences), dtype=float)

    monkeypatch.setattr(SentenceTransformer, "__init__", init_without_download)
    monkeypatch.setattr(SentenceTransformer, "encode", encode_without_model)

    return calls


class LLMCreateCall(TypedDict):
    model: str
    messages: list[dict[str, str]]
    temperature: float
    max_completion_tokens: int
    extra_body: dict[str, Any] | None


class OpenAICalls(TypedDict):
    base_urls: list[str]
    api_keys: list[str]
    create_calls: list[LLMCreateCall]
    response_contents: list[str | None]


@pytest.fixture
def patched_openai(monkeypatch: pytest.MonkeyPatch) -> OpenAICalls:
    calls: OpenAICalls = {
        "base_urls": [],
        "api_keys": [],
        "create_calls": [],
        "response_contents": ["Tak, odpowiedz testowa"],
    }

    class FakeMessage:
        def __init__(self, content: str | None) -> None:
            self.content = content

    class FakeChoice:
        def __init__(self, content: str | None) -> None:
            self.message = FakeMessage(content)
            self.finish_reason = "stop"

    class FakeResponse:
        def __init__(self, content: str | None) -> None:
            self.choices = [FakeChoice(content)]
            self.usage = None

    class FakeCompletions:
        def create(
            self,
            *,
            model: str,
            messages: list[dict[str, str]],
            temperature: float,
            max_completion_tokens: int,
            extra_body: dict[str, Any] | None,
        ) -> FakeResponse:
            calls["create_calls"].append(
                {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_completion_tokens": max_completion_tokens,
                    "extra_body": extra_body,
                }
            )
            return FakeResponse(calls["response_contents"].pop(0))

    class FakeChat:
        def __init__(self) -> None:
            self.completions = FakeCompletions()

    class FakeOpenAI:
        def __init__(self, *, base_url: str, api_key: str) -> None:
            calls["base_urls"].append(base_url)
            calls["api_keys"].append(api_key)
            self.chat = FakeChat()

    monkeypatch.setattr(llm_module, "OpenAI", FakeOpenAI)

    return calls
