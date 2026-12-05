from typing import Literal

from pydantic import BaseModel, ConfigDict

ExampleLabel = Literal["present", "absent"]


class Example(BaseModel):
    """A few-shot example for the judge: of one card version or of one measure."""

    model_config = ConfigDict(frozen=True)

    id: str
    card_id: str | None = None
    card_version: int | None = None
    metric_key: str | None = None
    text: str
    label: ExampleLabel
    status: Literal["proposed", "accepted", "rejected"] = "proposed"
    schema_version: Literal[1] = 1


class ExampleSnippet(BaseModel):
    """What an example source hands the judge."""

    model_config = ConfigDict(frozen=True)

    id: str
    text: str
    label: ExampleLabel
    card_id: str | None = None
    card_version: int | None = None
    metric_key: str | None = None
