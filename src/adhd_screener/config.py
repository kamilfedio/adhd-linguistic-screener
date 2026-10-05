from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Base(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_nested_delimiter="__",
    )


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


class DocumentChunkerConfig(Base):
    chunk_size: int = Field(2300)
    chunk_overlap: int = Field(3)


class ExtractRulesStepConfig(Base):
    temperature: float = Field(0.0)
    system_prompt_path: Path = Field(Path("./prompts/rule_prompt.txt"))
    max_completions: int = Field(8192)
    disable_thinking: bool = Field(False)


class Config(Base):
    open_ai: OpenAIConfig = OpenAIConfig()  # type: ignore
    embedding: EmbeddingConfig = EmbeddingConfig()  # type: ignore
    document_loader: DocumentLoaderConfig = DocumentLoaderConfig()  # type: ignore
    document_chunker: DocumentChunkerConfig = DocumentChunkerConfig()  # type: ignore
    extract_rules_step: ExtractRulesStepConfig = ExtractRulesStepConfig()  # type: ignore
