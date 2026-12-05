from pathlib import Path

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]  # the repository, not the working dir


class OpenAIConfig(BaseModel):
    url: str = "http://127.0.0.1:8080/"
    api_key: SecretStr = SecretStr("not-given")
    model: str = "mlx-community/gemma-4-e4b-it-4bit"


class EmbeddingConfig(BaseModel):
    model: str = "OPI-PIB/PolDense-400M"
    prompts: dict[str, str] = Field(default_factory=lambda: {"query": "[query]"})


class DocumentChunkerConfig(BaseModel):
    chunk_size: int = 3000
    chunk_overlap: int = 3


class ExtractRulesStepConfig(BaseModel):
    disable_thinking: bool = False


class ChatConfig(BaseModel):
    # The patient waits for each answer, so the chat runs without reasoning.
    disable_thinking: bool = True


class AdaptersConfig(BaseModel):
    """Which adapter `app.bootstrap.build` picks for each port."""

    ingestor: str = "docling"
    anonymiser: str = "ner"


class ScreeningConfig(BaseModel):
    # The defaults assume a source checkout (data/ next to src/); set
    # SCREENING__NORM_PATH / SCREENING__NULL_PATH for an installed package.
    norm_path: Path = ROOT / "data/norms/polemo.json"
    null_path: Path = ROOT / "data/norms/polemo_null.json"


class StorageConfig(BaseModel):
    db_path: Path = ROOT / "data/app.db"


class ApiConfig(BaseModel):
    clinician_password: SecretStr = SecretStr("")
    session_secret: SecretStr = SecretStr("")
    cookie_secure: bool = False


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_nested_delimiter="__",
    )

    open_ai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    document_chunker: DocumentChunkerConfig = Field(
        default_factory=DocumentChunkerConfig
    )
    extract_rules_step: ExtractRulesStepConfig = Field(
        default_factory=ExtractRulesStepConfig
    )
    chat: ChatConfig = Field(default_factory=ChatConfig)
    adapters: AdaptersConfig = Field(default_factory=AdaptersConfig)
    screening: ScreeningConfig = Field(default_factory=ScreeningConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)
