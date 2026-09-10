"""Embedding client"""

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer


class EmbeddingsClient:
    def __init__(
        self,
        model_name: str = "OPI-PIB/PolDense-400M",
        prompts: dict[str, str] | None = None,
    ) -> None:
        self._client = SentenceTransformer(model_name, prompts=prompts)

        logger.debug("Initialized embeddings client with model: {}", model_name)

    def embed(self, text: str | list[str], query: bool = False) -> np.ndarray:
        logger.debug("Embedding texts: {}", len(text) if isinstance(text, list) else 1)
        embedded = self._client.encode(
            text, normalize_embeddings=True, prompt_name="query" if query else None
        )
        return np.asarray(embedded)


if __name__ == "__main__":
    from argparse import ArgumentParser

    from adhd_screener.config import Config

    config = Config()

    parser = ArgumentParser("embedding client")

    parser.add_argument("--model", type=str, default=config.embedding.model)
    parser.add_argument("--text", type=str, required=True)

    args = parser.parse_args()
    client = EmbeddingsClient(model_name=args.model, prompts=config.embedding.prompts)
    embeddings = client.embed(args.text)
    logger.info("Embeddings length: {}", len(embeddings))
    logger.debug("Embeddings: {}", embeddings)
