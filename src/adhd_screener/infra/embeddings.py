from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from huggingface_hub.constants import HF_HUB_CACHE

DEFAULT_MODEL = "OPI-PIB/PolDense-400M"


def model_id(name: str, cache: Path | str = HF_HUB_CACHE) -> str:
    """`name@revision`, the revision read from the hub cache without loading
    the model; "unknown" when the cache has no ref for it."""
    ref = Path(cache) / f"models--{name.replace('/', '--')}" / "refs" / "main"
    return f"{name}@{ref.read_text().strip() if ref.is_file() else 'unknown'}"


class SentenceTransformerEmbedder:
    def __init__(
        self, model: str = DEFAULT_MODEL, prompts: Mapping[str, str] | None = None
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            model, prompts=dict(prompts) if prompts else None
        )
        self._model_id = model_id(model)

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return int(self._model.get_embedding_dimension() or 0)

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        return np.asarray(
            self._model.encode(
                list(texts),
                normalize_embeddings=True,
                prompt_name="query" if query else None,
            )
        )
