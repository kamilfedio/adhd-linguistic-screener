from typing import TypedDict

from pydantic import BaseModel


class RuleSimilarityChecker(BaseModel):
    result: bool


class SimilarRulePair(TypedDict):
    idx: int
    score: float
