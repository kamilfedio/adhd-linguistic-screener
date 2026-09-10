from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings


class Base(BaseSettings): ...


class OpenAIConfig(Base):
    url: str = Field(default="http://127.0.0.1:8080/")
    api_key: SecretStr = Field(SecretStr("not-given"))
    model: str = Field("mlx-community/gemma-4-e4b-it-4bit")


class Config(Base):
    open_ai: OpenAIConfig = OpenAIConfig()  # type: ignore
