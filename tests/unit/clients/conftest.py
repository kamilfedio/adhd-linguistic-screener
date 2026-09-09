from typing import Any, TypedDict

import numpy as np
import pytest
from sentence_transformers.sentence_transformer import SentenceTransformer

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
