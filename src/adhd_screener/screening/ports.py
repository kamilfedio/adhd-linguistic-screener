from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from adhd_screener.contracts import Flashcard
from adhd_screener.contracts.screening import (
    AnalysisInput,
    AnalysisProvenance,
    AnalysisReport,
)


class Analyzer(Protocol):
    """A whole screening method: text and card versions in, one report out.

    The caller resolves the cards (accepted versions); ids never reach the port.
    """

    @property
    def provenance(self) -> AnalysisProvenance: ...

    def analyze(
        self, request: AnalysisInput, cards: Sequence[Flashcard]
    ) -> AnalysisReport: ...


class ReportRenderer(Protocol):
    def render(self, report: AnalysisReport) -> str: ...


@runtime_checkable
class Recounting(Protocol):
    """An analyzer that can redo the counts of a report whose items changed."""

    def recount(self, report: AnalysisReport) -> AnalysisReport: ...
