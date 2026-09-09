"""Schemas"""

import uuid

from pydantic import BaseModel, Field


def _new_id() -> str:
    return str(uuid.uuid4())


class BaseStoreSchema(BaseModel):
    id: str = Field(default_factory=_new_id)
