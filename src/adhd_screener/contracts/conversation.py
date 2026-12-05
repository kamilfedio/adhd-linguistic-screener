from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .flashcards import Population


class Turn(BaseModel):
    """One anonymised turn of a session."""

    model_config = ConfigDict(frozen=True)

    index: int
    role: Literal["patient", "assistant"]
    text: str


class Transcript(BaseModel):
    """Stored only after anonymisation; only patient turns are analysed."""

    model_config = ConfigDict(frozen=True)

    id: str
    session_id: str
    turns: tuple[Turn, ...] = ()
    anonymiser: str = ""
    schema_version: Literal[1] = 1

    def patient_turns(self) -> list[Turn]:
        return [turn for turn in self.turns if turn.role == "patient"]


class PatientSession(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    code: str
    population: Population
    note: str
    expires_at: datetime
    status: Literal["open", "closed"]
    consented: bool
    created_at: datetime
