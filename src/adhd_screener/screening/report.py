from collections.abc import Sequence
from datetime import date
from typing import Literal

from adhd_screener.contracts import AnalysisInput, Flashcard
from adhd_screener.screening.metrics import METRICS, Registry
from adhd_screener.screening.norm import Norm, Null
from adhd_screener.screening.norm_analyzer import NormAnalyzer
from adhd_screener.screening.renderer import HtmlReportRenderer


def build_report(
    text: str,
    cards: Sequence[Flashcard],
    norm: Norm,
    null: Null | None = None,
    population: Literal["adult", "kids"] | None = None,
    source: str = "tekst własny",
    *,
    registry: Registry = METRICS,
) -> str:
    """Analyse one text and render the report page (notebook 03)."""
    analyzer = NormAnalyzer(registry, norm, null, clock=date.today)
    request = AnalysisInput(patient_turns=(text,), population=population, source=source)
    report = analyzer.analyze(request, cards)
    return HtmlReportRenderer().render(report)
