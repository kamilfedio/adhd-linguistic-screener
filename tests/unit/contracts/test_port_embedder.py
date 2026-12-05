"""The contract of the `Embedder` port, on the adapter that needs no model download."""

import numpy as np
import pytest

from tests.fakes import HashEmbedder

pytestmark = pytest.mark.unit

TEXTS = [
    "Pętle jednego węzła są częstsze w grupie z ADHD",
    "Średnia długość wypowiedzi w słowach",
    "",
]


def test_vectors_are_normalised_floats_of_shape_n_by_dim() -> None:
    embedder = HashEmbedder()
    assert embedder.model_id
    vectors = embedder.embed(TEXTS, query=True)
    assert vectors.shape == (len(TEXTS), embedder.dim)
    assert np.issubdtype(vectors.dtype, np.floating)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert embedder.embed([]).shape == (0, embedder.dim)
    assert not np.array_equal(vectors[0], vectors[1])


def test_embedding_is_deterministic_and_does_not_depend_on_the_batch() -> None:
    first, second = HashEmbedder().embed(TEXTS), HashEmbedder().embed(TEXTS)
    assert np.array_equal(first, second)
    assert np.array_equal(HashEmbedder().embed(TEXTS[:1])[0], first[0])
