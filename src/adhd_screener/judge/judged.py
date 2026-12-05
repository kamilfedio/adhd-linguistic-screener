from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from adhd_screener.contracts import Flashcard
from adhd_screener.contracts.screening import (
    AnalysisInput,
    AnalysisProvenance,
    AnalysisReport,
    CardResult,
)
from adhd_screener.llm import prompt_hash

from .assessor import CardAssessor
from .candidates import CandidateJudge
from .explainer import Explainer
from .ports import CardSource

JUDGE_PROMPT_HASH = prompt_hash("judge_*.txt")


class InnerAnalyzer(Protocol):
    @property
    def provenance(self) -> AnalysisProvenance: ...

    def analyze(
        self, request: AnalysisInput, cards: Sequence[Flashcard]
    ) -> AnalysisReport: ...


@runtime_checkable
class Recounting(Protocol):
    def recount(self, report: AnalysisReport) -> AnalysisReport: ...


class JudgedAnalyzer:
    """Revision 2 of a code report: the judge confirms or rejects the candidates of
    judged measures; per window of patient turns the card index (RAG) picks cards
    without a code function (`awaiting_llm`) for the LLM, one call per card with
    its source quotes (variant B of tools/experiments_v5/); each code deviation
    gets a note from its card's source article."""

    def __init__(
        self,
        inner: InnerAnalyzer,
        judge: CandidateJudge,
        assessor: CardAssessor,
        model: str,
        *,
        cards: CardSource,
        explainer: Explainer,
    ) -> None:
        self._inner = inner
        self._judge = judge
        self._assessor = assessor
        self._model = model
        self._cards = cards
        self._explainer = explainer

    def analyze(
        self, request: AnalysisInput, cards: Sequence[Flashcard]
    ) -> AnalysisReport:
        return self.judge_report(request, self._inner.analyze(request, cards))

    def judge_report(
        self, request: AnalysisInput, report: AnalysisReport
    ) -> AnalysisReport:
        text = report.text
        items = [
            self._downgrade(self._judge.judge(text, item)) for item in report.items
        ]
        pairs = list(enumerate(zip(report.items, report.card_snapshots, strict=True)))
        # only awaiting_llm: never speech_only, needs_annotation, context_only, ...
        eligible = [card for _, (it, card) in pairs if it.reason == "awaiting_llm"]
        found = self._assessor.assess_retrieved(
            request.patient_turns, eligible, self._cards
        )
        for i, (_, card) in pairs:
            item = found.get(card.id, items[i])
            if item.method == "norm" and item.status == "deviation":
                note = self._explainer.explain(text, item, card)
                if note:
                    item = item.model_copy(update={"note": note})
            items[i] = item
        judge_pass = f"{self._model}:{JUDGE_PROMPT_HASH}"
        provenance = report.provenance.model_copy(
            update={
                "judge_pass": judge_pass,
                "model": self._model,
                "prompt_hash": JUDGE_PROMPT_HASH,
            }
        )
        out = report.model_copy(
            update={"items": tuple(items), "provenance": provenance}
        )
        # the counts, highlights and base rate follow the statuses after the judge
        return self._inner.recount(out) if isinstance(self._inner, Recounting) else out

    @staticmethod
    def _downgrade(item: CardResult) -> CardResult:
        """A judged deviation whose candidates the judge rejected is in range."""
        if item.status == "deviation" and item.judge == "rejected":
            return item.model_copy(update={"status": "in_range", "show": False})
        return item
