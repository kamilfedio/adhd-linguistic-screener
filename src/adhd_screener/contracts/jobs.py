from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

JobStatus = Literal["queued", "running", "done", "failed"]


class Job(BaseModel):
    """Slow work for the worker (extraction, judge, re-indexing).

    The payload carries ids only, never patient or document text. It is typed
    read-only (`Mapping`); pydantic stores a dict, so a `Job` is not hashable.
    """

    model_config = ConfigDict(frozen=True)

    id: str
    kind: str
    status: JobStatus = "queued"
    payload: Mapping[str, str | int] = Field(default_factory=dict)
    attempts: int = 0
    error: str | None = None
    schema_version: Literal[1] = 1
