from typing import Literal

from pydantic import BaseModel, Field


class Metric(BaseModel):
    id: str
    aliases: list[str] = Field(default_factory=list)
    name_pl: str = ""
    what_pl: str = ""
    phenomenon_pl: str = ""


class Statement(BaseModel):
    quote: str
    statement_type: str = ""
    effect: str = ""
    scope: str = ""
    population: str = ""
    metric_id: str = "other"
    metric_as_written: str = ""
    chunk_index: int = 0
    quote_ok: bool = False
    zone: str = "front"


class FlashcardSchema(BaseModel):
    feature: str
    measure: str
    direction: Literal["more", "less"]
    population: str
    scope: str
    attention_required: bool
    description: str
    source_fragment: str
    quotes: list[str]
    chunk_ids: list[int]
    metric_id: str = ""
    metric_key: str = ""  # registered function, "" when none matches
    example_decision: str = "unknown"
