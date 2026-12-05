from collections.abc import Mapping, Sequence
from typing import Protocol

import numpy as np

from adhd_screener.contracts import Filter, Hit, VectorItem
from adhd_screener.contracts.retrieval import FieldType, FieldValue, table_name


class Embedder(Protocol):
    @property
    def model_id(self) -> str:
        """Name and revision, e.g. "OPI-PIB/PolDense-400M@<commit>"."""
        ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        """(n, dim), L2-normalised; `query` selects the model's query prompt."""
        ...


class VectorStore(Protocol):
    """Tables of vectors keyed by `ref_id`; one table per kind and model.

    `search` on a table that does not exist yet returns no hits and `delete`
    does nothing, so neither needs the dimension.
    """

    def ensure_table(
        self, table: str, dim: int, fields: Mapping[str, FieldType]
    ) -> None:
        """Create the table once; a different dimension raises `ValueError`."""
        ...

    def upsert(self, table: str, items: Sequence[VectorItem]) -> None:
        """An item whose `ref_id` is stored replaces the stored vector."""
        ...

    def search(
        self, table: str, vector: np.ndarray, k: int, where: Filter | None = None
    ) -> list[Hit]: ...

    def delete(self, table: str, ref_ids: Sequence[str]) -> None: ...


class Retriever:
    """Embeds texts and stores or finds them in the table of their kind."""

    def __init__(self, embedder: Embedder, store: VectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def table(self, kind: str) -> str:
        return table_name(kind, self.embedder.model_id)

    def ensure(self, kind: str, fields: Mapping[str, FieldType]) -> None:
        self.store.ensure_table(self.table(kind), self.embedder.dim, fields)

    def index(
        self,
        kind: str,
        texts: Mapping[str, str],
        fields: Mapping[str, Mapping[str, FieldValue]] | None = None,
    ) -> None:
        """Embed `texts` (ref id to text) as documents; `fields` per ref id."""
        if not texts:
            return
        vectors = self.embedder.embed(list(texts.values()))
        self.store.upsert(
            self.table(kind),
            [
                VectorItem(
                    ref_id=ref_id,
                    vector=tuple(float(x) for x in vector),
                    fields=(fields or {}).get(ref_id, {}),
                )
                for ref_id, vector in zip(texts, vectors, strict=True)
            ],
        )

    def search(
        self,
        kind: str,
        text: str,
        k: int,
        where: Filter | None = None,
        *,
        query: bool = True,
    ) -> list[Hit]:
        """`query=False` embeds `text` as a document (symmetric comparison)."""
        vector = self.embedder.embed([text], query=query)[0]
        return self.store.search(self.table(kind), vector, k, where)

    def forget(self, kind: str, ref_ids: Sequence[str]) -> None:
        if ref_ids:
            self.store.delete(self.table(kind), ref_ids)
