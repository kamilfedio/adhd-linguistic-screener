from pydantic import BaseModel, ConfigDict


class NormVersion(BaseModel):
    """Which reference norm a report used: its name and the hash of its definition."""

    model_config = ConfigDict(frozen=True)

    name: str
    hash: str
