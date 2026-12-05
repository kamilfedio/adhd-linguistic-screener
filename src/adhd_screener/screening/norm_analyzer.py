import hashlib
from collections.abc import Callable, Sequence
from datetime import date

from adhd_screener.contracts import Flashcard, NormVersion
from adhd_screener.contracts.screening import (
    AnalysisInput,
    AnalysisProvenance,
    AnalysisReport,
    CardResult,
    EvidenceSpan,
    NormSection,
)
from adhd_screener.screening.analysis import CardStatus, analyze, tally
from adhd_screener.screening.definition import (
    NormMismatchError,
    expected_hash,
    registry_hash,
)
from adhd_screener.screening.metrics import Registry
from adhd_screener.screening.norm import Norm, Null, base_rate, count_cutoff
from adhd_screener.screening.spans import Span, merge_spans


def norm_version(norm: Norm, null: Null | None) -> NormVersion:
    """The reference data: `Norm.source` and a hash of the norm and null content."""
    content = norm.model_dump_json() + (null.model_dump_json() if null else "")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
    return NormVersion(name=norm.source, hash=digest)


def evidence(spans: Sequence[Span]) -> tuple[EvidenceSpan, ...]:
    return tuple(
        EvidenceSpan(start=s.start, end=s.end, kind=s.kind, metric_key=s.metric_key)
        for s in spans
    )


class NormAnalyzer:
    """Code measures compared with the reference norm (today's `analyze`)."""

    name = "norm"
    version = "1"

    def __init__(
        self,
        registry: Registry,
        norm: Norm,
        null: Null | None,
        *,
        clock: Callable[[], date] = date.today,
    ) -> None:
        actual, expected = registry_hash(registry), expected_hash(norm)
        if actual != expected:
            raise NormMismatchError(
                f"Measure definitions hash {actual}, the norm expects {expected}; "
                "rebuild the norm (tools/build_norm.py) or restore the registry."
            )
        self._registry = registry
        self._norm = norm
        self._null = null
        self._clock = clock
        self._norm_version = norm_version(norm, null)
        self._provenance = AnalysisProvenance(
            analyzer=self.name, analyzer_version=self.version, registry_hash=actual
        )

    @property
    def provenance(self) -> AnalysisProvenance:
        return self._provenance

    def analyze(
        self, request: AnalysisInput, cards: Sequence[Flashcard]
    ) -> AnalysisReport:
        text = "\n\n".join(request.patient_turns)
        population = request.population
        rep = analyze(
            text, cards, self._norm, self._null, population, registry=self._registry
        )
        by_id = {id(c): c for c in cards}
        kept = [by_id[id(item.card)] for item in rep.items]  # the analysed cards
        return AnalysisReport(
            text=text,
            n_words=rep.n_words,
            population=population,
            source=request.source,
            created_on=self._clock(),
            card_snapshots=tuple(kept),
            items=tuple(
                self._result(card, item, rep.n_words)
                for card, item in zip(kept, rep.items, strict=True)
            ),
            highlights=evidence(rep.highlights),
            n_active=rep.n_active,
            n_deviating=rep.n_deviating,
            n_cards_deviating=rep.n_cards_deviating,
            base_rate=rep.base_rate,
            norm_section=NormSection(
                norm=self._norm_version,
                alpha=self._norm.alpha,
                unmatched_deviations=tuple(rep.unmatched_deviations),
                context=tuple(rep.context),
            ),
            provenance=self._provenance,
        )

    def recount(self, report: AnalysisReport) -> AnalysisReport:
        """The counts, the highlights and the base rate of `report` as its items
        stand now (after the judge downgraded some). Unmatched deviations stay: a
        downgraded card still names its (phenomenon, direction)."""
        pairs = [
            (i, c)
            for i, c in zip(report.items, report.card_snapshots, strict=True)
            if i.method == "norm"
        ]
        units, deviating, _ = tally(
            ((i.metric_key, c.direction, i.status) for i, c in pairs), self._registry
        )
        rate = None
        if self._null is not None and units:
            rate = base_rate(self._null, list(units.values()), max(len(deviating), 1))
        shown = [
            Span(s.start, s.end, s.kind, s.metric_key)
            for i, _ in pairs
            if i.show
            for s in i.evidence
        ]
        return report.model_copy(
            update={
                "n_active": len(units),
                "n_deviating": len(deviating),
                "n_cards_deviating": sum(i.status == "deviation" for i, _ in pairs),
                "base_rate": rate,
                "highlights": evidence(merge_spans(shown)),
            }
        )

    def _result(self, card: Flashcard, item: CardStatus, n_words: int) -> CardResult:
        key = item.metric_key
        cutoff, basis = None, None
        if key is not None and item.observed is not None:
            tail = self._norm.tails[key]
            basis = tail.basis
            cutoff = (
                count_cutoff(tail, n_words, self._norm.alpha)
                if card.direction == "more"
                else tail.low
            )
        return CardResult(
            card_id=card.id,
            card_version=card.version,
            metric_key=key,
            metric_name=None if key is None else self._registry[key].name,
            status=item.status,
            reason=item.reason,
            evidence=evidence(item.spans),
            show=item.show,
            value=item.value,
            observed=item.observed,
            cutoff=cutoff,
            basis=basis,
        )
