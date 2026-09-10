from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings


class Base(BaseSettings): ...


class OpenAIConfig(Base):
    url: str = Field(default="http://127.0.0.1:8080/")
    api_key: SecretStr = Field(SecretStr("not-given"))
    model: str = Field("mlx-community/gemma-4-e4b-it-4bit")


class EmbeddingConfig(Base):
    model: str = Field("OPI-PIB/PolDense-400M")
    prompts: dict[str, str] = Field(default_factory=lambda: {"query": "[query]"})


class DocumentLoaderConfig(Base):
    save_path: Path = Field(Path("./data/cleaned"))
    raw_path: Path = Field(Path("./data/raw"))


class Config(Base):
    open_ai: OpenAIConfig = OpenAIConfig()  # type: ignore
    embedding: EmbeddingConfig = EmbeddingConfig()  # type: ignore
    document_loader: DocumentLoaderConfig = DocumentLoaderConfig()  # type: ignore
