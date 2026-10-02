import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator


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
    source_fragment: str
    examples: list[RuleExample]

    @field_validator("source_fragment", mode="before")
    @classmethod
    def _coerce_source_fragment(cls, value: object) -> object:
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return " ".join(value)
        return value

    @field_validator("examples")
    @classmethod
    def _examples_must_be_balanced(cls, value: list[RuleExample]) -> list[RuleExample]:
        labels = {example.label for example in value}
        if "positive" not in labels or "negative" not in labels:
            raise ValueError(
                "rule examples must include at least one 'positive' and "
                "one 'negative' example"
            )
        return value


class ExtractRulesResponse(BaseModel):
    explanation: str
    rules: list[RuleSchema] = Field(default_factory=list)
