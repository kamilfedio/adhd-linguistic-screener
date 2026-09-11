import uuid
from typing import Literal

from pydantic import BaseModel, Field


def _new_id() -> str:
    return str(uuid.uuid4())


class BaseStoreSchema(BaseModel):
    id: str = Field(default_factory=_new_id)


class RuleExample(BaseModel):
    text: str
    label: Literal["positive", "negative"]


class RuleSchema(BaseModel):
    chunk_index: int | None = None
    name: str
    description: str
    type: Literal["global", "local"]
    source_fragment: str
    examples: list[RuleExample]


class ExtractRulesResponse(BaseModel):
    explanation: str
    rules: list[RuleSchema] = Field(default_factory=list)
