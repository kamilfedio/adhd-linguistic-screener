"""The `VectorStore` contract on sqlite-vec."""

from pathlib import Path

import numpy as np
import pytest

from adhd_screener.contracts import Filter, VectorItem
from adhd_screener.contracts.retrieval import FieldType, table_name
from adhd_screener.infra.sqlite import Database
from adhd_screener.infra.sqlite_vec import SqliteVecStore
from adhd_screener.knowledge import Retriever, VectorStore
from tests.fakes import HashEmbedder

pytestmark = pytest.mark.unit

TABLE = "cards__test"
DIM = 8
FIELDS: dict[str, FieldType] = {"direction": str, "version": int}
ROWS: dict[str, dict[str, str | int]] = {
    "a": {"direction": "more", "version": 1},
    "b": {"direction": "less", "version": 2},
    "c": {"direction": "more", "version": 3},
    "d": {"direction": "less", "version": 1},
    "e": {"direction": "more", "version": 2},
}
# Random unit vectors: no two scores tie, so the order is defined.
VECTORS = np.random.default_rng(7).normal(size=(len(ROWS) + 1, DIM))
VECTORS /= np.linalg.norm(VECTORS, axis=1, keepdims=True)
QUERY = VECTORS[-1]


@pytest.fixture
def store(tmp_path: Path) -> VectorStore:
    return SqliteVecStore(Database(tmp_path / "app.db"))


def item(ref_id: str, vector: np.ndarray, **fields: str | int) -> VectorItem:
    return VectorItem(
        ref_id=ref_id,
        vector=tuple(float(x) for x in vector),
        fields=fields or ROWS[ref_id],
    )


def fill(store: VectorStore) -> None:
    store.ensure_table(TABLE, DIM, FIELDS)
    store.upsert(TABLE, [item(r, v) for r, v in zip(ROWS, VECTORS, strict=False)])


def reference(ids: list[str] | None = None) -> list[tuple[str, float]]:
    """Cosine similarity by numpy, best first."""
    scores = dict(zip(ROWS, (VECTORS[: len(ROWS)] @ QUERY).tolist(), strict=True))
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    return [(r, s) for r, s in ranked if ids is None or r in ids]


def test_search_ranks_by_cosine_like_numpy(store: VectorStore) -> None:
    fill(store)
    hits = store.search(TABLE, QUERY, 3)
    expected = reference()[:3]
    assert [h.ref_id for h in hits] == [r for r, _ in expected]
    for hit, (_, score) in zip(hits, expected, strict=True):
        assert hit.score == pytest.approx(score, abs=1e-5)
        assert -1.0 <= hit.score <= 1.0
        assert hit.fields == ROWS[hit.ref_id]


def test_equals_and_at_least_filters(store: VectorStore) -> None:
    fill(store)
    more = store.search(TABLE, QUERY, 10, Filter(equals={"direction": "more"}))
    assert [h.ref_id for h in more] == [r for r, _ in reference(["a", "c", "e"])]
    recent = store.search(TABLE, QUERY, 10, Filter(at_least={"version": 2}))
    assert [h.ref_id for h in recent] == [r for r, _ in reference(["b", "c", "e"])]
    both = Filter(equals={"direction": "more"}, at_least={"version": 2})
    assert [h.ref_id for h in store.search(TABLE, QUERY, 10, both)] == [
        r for r, _ in reference(["c", "e"])
    ]


def test_delete_removes_only_those_ids(store: VectorStore) -> None:
    fill(store)
    store.delete(TABLE, ["a", "c", "unknown"])
    hits = store.search(TABLE, QUERY, 10)
    assert [h.ref_id for h in hits] == [r for r, _ in reference(["b", "d", "e"])]


def test_a_re_upsert_replaces_the_stored_vector(store: VectorStore) -> None:
    fill(store)
    store.upsert(TABLE, [item("a", QUERY, direction="less", version=9)])
    hits = store.search(TABLE, QUERY, 10)
    assert len(hits) == len(ROWS)
    assert hits[0].ref_id == "a"
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert hits[0].fields == {"direction": "less", "version": 9}


def test_an_empty_table_and_a_large_k(store: VectorStore) -> None:
    assert store.search("cards__never", QUERY, 3) == []
    store.delete("cards__never", ["a"])  # nothing to delete, no dim needed
    store.ensure_table(TABLE, DIM, FIELDS)
    store.ensure_table(TABLE, DIM, FIELDS)  # idempotent
    assert store.search(TABLE, QUERY, 3) == []
    fill(store)
    assert len(store.search(TABLE, QUERY, 50)) == len(ROWS)


def test_an_undeclared_field_is_refused(store: VectorStore) -> None:
    store.ensure_table(TABLE, DIM, FIELDS)
    with pytest.raises(ValueError, match="not declared"):
        store.upsert(TABLE, [item("a", VECTORS[0], direction="more", version=1, x=1)])


def test_a_table_refuses_another_dimension(store: VectorStore) -> None:
    store.ensure_table(TABLE, DIM, FIELDS)
    with pytest.raises(ValueError, match="dim"):
        store.ensure_table(TABLE, DIM + 1, FIELDS)


def test_the_retriever_names_the_table_by_kind_and_model(store: VectorStore) -> None:
    retriever = Retriever(HashEmbedder(), store)
    assert retriever.table("cards") == table_name("cards", "hash@1") == "cards__hash_1"
    retriever.ensure("cards", FIELDS)
    texts = {"a": "pętle jednego węzła", "b": "różnorodność leksykalna tekstu"}
    retriever.index("cards", texts, {r: ROWS[r] for r in texts})
    (best, _) = retriever.search("cards", "pętle jednego węzła", 2)
    assert (best.ref_id, round(best.score, 4)) == ("a", 1.0)
    retriever.forget("cards", ["a"])
    assert [h.ref_id for h in retriever.search("cards", "pętle", 2)] == ["b"]
