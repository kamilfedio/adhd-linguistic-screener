import json
import re
from pathlib import Path
from typing import Protocol

import numpy as np
from qdrant_client import QdrantClient, models

from adhd_screener.metrics import disfluency_spans

COLLECTION = "examples"
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
MIN_WORDS = 4


class Embedder(Protocol):
    def embed(self, text: str | list[str], query: bool = False) -> np.ndarray: ...


def sentences(text: str) -> list[str]:
    parts = (p.strip() for p in SENTENCE_RE.split(text))
    return [p for p in parts if len(p.split()) >= MIN_WORDS]


class ExampleStore:
    def __init__(self, path: Path | None, embedder: Embedder) -> None:
        self._embedder = embedder
        self._db = QdrantClient(path=str(path)) if path else QdrantClient(":memory:")

    def index(self, examples_path: Path) -> int:
        rows = [json.loads(line) for line in examples_path.read_text().splitlines()]
        items = [(row, sentence) for row in rows for sentence in sentences(row["text"])]
        vectors = self._embedder.embed([s for _, s in items])
        if self._db.collection_exists(COLLECTION):
            self._db.delete_collection(COLLECTION)
        self._db.create_collection(
            COLLECTION,
            models.VectorParams(size=vectors.shape[1], distance=models.Distance.COSINE),
        )
        self._db.upsert(
            COLLECTION,
            [
                models.PointStruct(
                    id=i,
                    vector=vector.tolist(),
                    payload={
                        "text": sentence,
                        "label": row["label"],
                        "measure": row["measure"],
                        "example": row["id"],
                        "candidates": len(disfluency_spans(sentence)),
                    },
                )
                for i, ((row, sentence), vector) in enumerate(
                    zip(items, vectors, strict=True)
                )
            ],
        )
        return len(items)

    def nearest(
        self, passage: str, label: str, k: int = 3, with_candidates: bool = True
    ) -> list[tuple[str, float]]:
        must: list[models.Condition] = [
            models.FieldCondition(key="label", match=models.MatchValue(value=label))
        ]
        if with_candidates:
            must.append(
                models.FieldCondition(key="candidates", range=models.Range(gte=1))
            )
        vector = self._embedder.embed(passage, query=True)
        hits = self._db.query_points(
            COLLECTION,
            query=vector.tolist(),
            query_filter=models.Filter(must=must),
            limit=k,
        ).points
        return [(str((h.payload or {})["text"]), h.score) for h in hits]
