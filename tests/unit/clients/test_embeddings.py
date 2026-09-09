import numpy as np
import pytest
from numpy.linalg import norm
from sklearn.metrics.pairwise import cosine_similarity

from adhd_screener.clients.embeddings import DEFAULT_MODEL, EmbeddingsClient

from .conftest import SentenceTransformerCalls


@pytest.mark.unit
@pytest.mark.embeddings
def test_embeddings_client_initializes_real_sentence_transformer_class(
    patched_sentence_transformer: SentenceTransformerCalls,
) -> None:
    EmbeddingsClient(model_name="test-embedding-model")

    assert patched_sentence_transformer["model_names"] == ["test-embedding-model"]


@pytest.mark.unit
@pytest.mark.embeddings
def test_embed_returns_vector_as_numpy_array(
    patched_sentence_transformer: SentenceTransformerCalls,
) -> None:

    client = EmbeddingsClient(model_name="test-embedding-model")
    vector = client.embed("Wczoraj miałem ochotę na zjedzenie zupy")

    assert isinstance(vector, np.ndarray)
    assert vector.shape == (8,)
    assert np.issubdtype(vector.dtype, np.floating), (
        "Model output should be floating-point"
    )
    assert patched_sentence_transformer["encoded_texts"] == [
        "Wczoraj miałem ochotę na zjedzenie zupy",
    ]
    assert patched_sentence_transformer["normalize_embeddings"] == [True], (
        "SentenceTransformer should normalize embeddings"
    )
    assert patched_sentence_transformer["prompt_names"] == [None]


@pytest.mark.unit
@pytest.mark.embeddings
def test_embed_is_deterministic_for_same_text(
    patched_sentence_transformer: SentenceTransformerCalls,
) -> None:
    del patched_sentence_transformer

    client = EmbeddingsClient(model_name="test-embedding-model")

    assert np.array_equal(
        client.embed("ten sam tekst"), client.embed("ten sam tekst")
    ), "Model output should be deterministic for the same text"


@pytest.mark.unit
@pytest.mark.embeddings
def test_embed_returns_batch_as_numpy_matrix(
    patched_sentence_transformer: SentenceTransformerCalls,
) -> None:
    client = EmbeddingsClient(model_name="test-embedding-model")
    texts = [
        "Wczoraj miałem ochotę na zjedzenie zupy",
        "Zaczynam zdanie i nagle zmieniam temat na coś innego",
    ]

    result = client.embed(texts)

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
    client = EmbeddingsClient(model_name="test-embedding-model")

    client.embed("Jak dożyć 100 lat?", query=True)

    assert patched_sentence_transformer["encoded_texts"] == ["Jak dożyć 100 lat?"]
    assert patched_sentence_transformer["normalize_embeddings"] == [True]
    assert patched_sentence_transformer["prompt_names"] == ["query"]


@pytest.mark.unit
@pytest.mark.embeddings
@pytest.mark.slow
def test_embed_returns_real_model_vector_as_numpy_array() -> None:
    client = EmbeddingsClient(model_name=DEFAULT_MODEL)
    vector = client.embed("Wczoraj miałem ochotę na zjedzenie zupy")

    assert isinstance(vector, np.ndarray), "Model output should be a numpy array"
    assert vector.shape == (1024,), "Model output should have the correct shape"
    assert np.issubdtype(vector.dtype, np.floating), (
        "Model output should be floating-point"
    )


@pytest.mark.unit
@pytest.mark.embeddings
@pytest.mark.slow
def test_embed_returns_real_model_batch_as_numpy_matrix() -> None:
    client = EmbeddingsClient(model_name=DEFAULT_MODEL)
    texts = [
        "Wczoraj miałem ochotę na zjedzenie zupy",
        "Zmieniam zdanie, chce coś innego",
    ]

    result = client.embed(texts)

    assert isinstance(result, np.ndarray), "Model output should be a numpy array"
    assert result.shape == (len(texts), 1024), (
        "Model output should have the correct shape"
    )
    assert np.issubdtype(result.dtype, np.floating), (
        "Model output should be floating-point"
    )
    assert not np.array_equal(result[0], result[1]), (
        "Model output should be different for different inputs"
    )


@pytest.mark.unit
@pytest.mark.embeddings
@pytest.mark.slow
def test_embed_result_normalization() -> None:
    client = EmbeddingsClient(model_name=DEFAULT_MODEL)
    vector = client.embed("Wczoraj miałem ochotę na zjedzenie zupy")

    assert pytest.approx(norm(vector), rel=1e-3) == 1.0, (
        "Model output should be normalized"
    )


@pytest.mark.unit
@pytest.mark.embeddings
@pytest.mark.slow
def test_semantic_sanity() -> None:
    client = EmbeddingsClient(model_name=DEFAULT_MODEL)
    query_embedding = client.embed("Jak dożyć 100 lat?", query=True).reshape(1, -1)
    answers = [
        "Trzeba zdrowo się odżywiać i uprawiać sport.",
        "Trzeba pić alkohol, imprezować i jeździć szybkimi autami.",
        "Gdy trwała kampania politycy zapewniali, że rozprawią się z zakazem "
        "niedzielnego handlu.",
    ]
    answer_embeddings = client.embed(answers)

    scores = cosine_similarity(query_embedding, answer_embeddings)[0]
    best_answer = int(scores.argmax())

    assert best_answer == 0, "Model should rank the semantically best answer first"
    assert scores[0] > scores[1]
    assert scores[0] > scores[2]
