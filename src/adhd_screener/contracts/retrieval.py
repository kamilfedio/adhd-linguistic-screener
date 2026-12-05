import re
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field

type FieldType = type[str] | type[int]
type FieldValue = str | int

CARDS = "cards"
JUDGE_EXAMPLES = "judge_examples"


def slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")


def table_prefix(kind: str) -> str:
    return f"{kind}__"


def table_name(kind: str, model_id: str) -> str:
    return table_prefix(kind) + slug(model_id)


class Hit(BaseModel):
    """One retrieval result: the id of what was found, its cosine similarity
    and the fields stored with it (a dict, so a `Hit` is not hashable)."""

    model_config = ConfigDict(frozen=True)

    ref_id: str
    score: float
    fields: Mapping[str, FieldValue] = Field(default_factory=dict)


class VectorItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    ref_id: str
    vector: tuple[float, ...]
    fields: Mapping[str, FieldValue] = Field(default_factory=dict)


class Filter(BaseModel):
    """Every condition must hold: `field == value` and `field >= value`."""

    model_config = ConfigDict(frozen=True)

    equals: Mapping[str, str] = Field(default_factory=dict)
    at_least: Mapping[str, int] = Field(default_factory=dict)
