"""Embedding client"""

from loguru import logger
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL: str = "OPI-PIB/PolDense-400M"


class EmbeddingsClient:
    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        self._client = SentenceTransformer(model_name)

        logger.debug("Initialized embeddings client with model: {}", model_name)

    def embed(self, text: str) -> list[float]:
        logger.debug("Embedding text: {}", text)
        return self._client.encode(text).tolist()


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser("embedding client")

    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--text", type=str, required=True)

    args = parser.parse_args()
    client = EmbeddingsClient(model_name=args.model)
    embeddings = client.embed(args.text)
    logger.info("Embeddings length: {}", len(embeddings))
