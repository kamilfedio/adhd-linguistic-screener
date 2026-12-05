from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

DocumentStatus = Literal["active", "withdrawn"]


class Document(BaseModel):
    """A cleaned source document: an article or a clinician's note."""

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    source: str
    text: str
    schema_version: Literal[1] = 1


class DocumentInfo(BaseModel):
    """A stored document without its text (the repository keeps no text)."""

    model_config = ConfigDict(frozen=True)

    id: str
    title: str
    source: str
    status: DocumentStatus = "active"
    added_at: datetime
    schema_version: Literal[1] = 1
