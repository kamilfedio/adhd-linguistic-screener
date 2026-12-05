from pathlib import Path

import numpy as np
import pytest

from adhd_screener.infra.embeddings import SentenceTransformerEmbedder, model_id

from .conftest import SentenceTransformerCalls


@pytest.mark.unit
@pytest.mark.embeddings
def test_embed_returns_batch_as_numpy_matrix(
    patched_sentence_transformer: SentenceTransformerCalls,
) -> None:
    embedder = SentenceTransformerEmbedder("test-embedding-model")
    texts = [
        "Wczoraj miałem ochotę na zjedzenie zupy",
        "Zaczynam zdanie i nagle zmieniam temat na coś innego",
    ]

    result = embedder.embed(texts)

    assert isinstance(result, np.ndarray), "Model output should be a numpy array"
    assert result.shape == (len(texts), 8), "Model output should have the correct shape"
    assert np.issubdtype(result.dtype, np.floating), (
        "Model output should be floating-point"
    )
    assert not np.array_equal(result[0], result[1]), (
        "Model output should be different for different inputs"
    )
    assert patched_sentence_transformer["encoded_texts"] == [texts], (
        "SentenceTransformer should be called with the correct text"
    )
    assert patched_sentence_transformer["normalize_embeddings"] == [True], (
        "SentenceTransformer should normalize embeddings"
    )
    assert patched_sentence_transformer["prompt_names"] == [None], (
        "SentenceTransformer should not use query prompt by default"
    )


@pytest.mark.unit
@pytest.mark.embeddings
def test_embed_uses_query_prompt_when_query_flag_is_enabled(
    patched_sentence_transformer: SentenceTransformerCalls,
) -> None:
    embedder = SentenceTransformerEmbedder("test-embedding-model")

    embedder.embed(["Jak dożyć 100 lat?"], query=True)

    assert patched_sentence_transformer["encoded_texts"] == [["Jak dożyć 100 lat?"]]
    assert patched_sentence_transformer["normalize_embeddings"] == [True]
    assert patched_sentence_transformer["prompt_names"] == ["query"]


@pytest.mark.unit
def test_model_id_reads_the_revision_from_the_hub_cache(tmp_path: Path) -> None:
    refs = tmp_path / "models--OPI-PIB--PolDense-400M" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("abc123\n")

    assert model_id("OPI-PIB/PolDense-400M", tmp_path) == "OPI-PIB/PolDense-400M@abc123"
    assert model_id("other/model", tmp_path) == "other/model@unknown"
