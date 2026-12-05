from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator

from .flashcards import Direction, Flashcard, Population
from .norm import NormVersion

ResultStatus = Literal["deviation", "in_range", "not_checked"]
NotCheckedReason = Literal[
    "context_only",
    "too_short",
    "untestable",
    "speech_only",
    "needs_annotation",
    "awaiting_llm",
    "no_match",
]
Method = Literal["norm", "llm"]
JudgeVerdict = Literal["confirmed", "rejected", "abstained"]


class AnalysisInput(BaseModel):
    """What the caller resolved: anonymised patient turns only (FR8)."""

    model_config = ConfigDict(frozen=True)

    patient_turns: tuple[str, ...]
    population: Population | None = None
    source: str = "tekst własny"


class EvidenceSpan(BaseModel):
    """A character range of the analysed text that supports a result."""

    model_config = ConfigDict(frozen=True)

    start: int
    end: int
    kind: str
    metric_key: str


class CardResult(BaseModel):
    """The result for one card version; the same shape for every analyzer."""

    model_config = ConfigDict(frozen=True)

    card_id: str
    card_version: int
    metric_key: str | None = None
    metric_name: str | None = None
    status: ResultStatus
    reason: NotCheckedReason | None = None
    method: Method = "norm"
    evidence: tuple[EvidenceSpan, ...] = ()
    show: bool = False
    value: float | None = None
    observed: float | None = None
    cutoff: float | None = None
    basis: Literal["value", "count"] | None = None
    judge: JudgeVerdict | None = None
    note: str | None = None
    judge_examples: tuple[str, ...] = ()
    judge_raw: str | None = None


class Unmatched(BaseModel):
    """A phenomenon that deviates in a direction no active card names."""

    model_config = ConfigDict(frozen=True)

    metric_key: str
    metric_name: str
    phenomenon: str
    direction: Direction
    value: float


class ContextItem(BaseModel):
    """A measure shown for context and never tested (word count, ALD)."""

    model_config = ConfigDict(frozen=True)

    metric_key: str
    metric_name: str
    value: float
    where: Literal["below", "within", "above"]


class NormSection(BaseModel):
    """Only for analyzers that compare with a reference norm."""

    model_config = ConfigDict(frozen=True)

    norm: NormVersion
    alpha: float
    unmatched_deviations: tuple[Unmatched, ...] = ()
    context: tuple[ContextItem, ...] = ()


class AnalysisProvenance(BaseModel):
    """Which analyzer produced a report, and with what."""

    model_config = ConfigDict(frozen=True)

    analyzer: str
    analyzer_version: str
    registry_hash: str | None = None
    model: str | None = None
    prompt_hash: str | None = None
    judge_pass: str | None = None
    anonymiser: str | None = None


class AnalysisReport(BaseModel):
    """One analysis of one text; later card edits do not change it (BR4)."""

    model_config = ConfigDict(frozen=True)

    text: str
    n_words: int
    population: Population | None
    source: str
    created_on: date
    card_snapshots: tuple[Flashcard, ...]  # one per item, in item order
    items: tuple[CardResult, ...]
    highlights: tuple[EvidenceSpan, ...] = ()
    n_active: int = 0
    n_deviating: int = 0
    n_cards_deviating: int = 0
    base_rate: float | None = None
    norm_section: NormSection | None = None
    provenance: AnalysisProvenance
    schema_version: Literal[1] = 1

    @model_validator(mode="after")
    def _items_follow_the_snapshots(self) -> "AnalysisReport":
        items = [(i.card_id, i.card_version) for i in self.items]
        if items != [(c.id, c.version) for c in self.card_snapshots]:
            raise ValueError("items must follow card_snapshots, one per card in order")
        return self
