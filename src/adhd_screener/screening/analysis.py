from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Literal

from adhd_screener.contracts.screening import ContextItem, Unmatched
from adhd_screener.screening.matching import CardLike, card_decision, card_key
from adhd_screener.screening.metrics import (
    METRICS,
    NORM_MIN_WORDS,
    Registry,
    evaluate,
    evidence_spans,
)
from adhd_screener.screening.norm import (
    Norm,
    Null,
    base_rate,
    deviates,
    observed,
    where,
)
from adhd_screener.screening.spans import Result, Span, merge_spans
from adhd_screener.screening.tokens import tokenize

Status = Literal["deviation", "in_range", "not_checked"]
Reason = Literal[
    "context_only",
    "too_short",
    "untestable",
    "speech_only",
    "needs_annotation",
    "awaiting_llm",
]


@dataclass
class CardStatus:
    card: CardLike
    metric_key: str | None
    status: Status
    value: float | None = None
    observed: float | None = None
    spans: list[Span] = field(default_factory=list)
    show: bool = False
    reason: Reason | None = None


@dataclass
class Report:
    n_words: int
    items: list[CardStatus]
    unmatched_deviations: list[Unmatched]
    context: list[ContextItem]
    highlights: list[Span]
    n_active: int = 0
    n_deviating: int = 0
    base_rate: float | None = None

    n_cards_deviating: int = 0

    @property
    def headline(self) -> str:
        return headline(
            self.n_words, self.n_active, self.n_deviating, self.n_cards_deviating
        )

    @property
    def base_rate_note(self) -> str:
        return base_rate_note(self.base_rate, self.n_deviating)


def headline(n_words: int, n_active: int, n_deviating: int, n_cards: int) -> str:
    if n_words < NORM_MIN_WORDS:
        return (
            f"Tekst ma mniej niż {NORM_MIN_WORDS} słów (dolna granica referencji), "
            "dlatego żadna miara nie została przetestowana."
        )
    if n_active == 0:
        return "Żadna z fiszek nie jest sprawdzalna na tym tekście."
    count = f"Zjawisk z odchyleniem: {n_deviating} z {n_active} (fiszek: {n_cards})."
    if n_deviating == 0:
        return f"Nie stwierdzono odchylenia od referencji. {count}"
    return f"Stwierdzono odchylenia od referencji. {count}"


def base_rate_note(base_rate: float | None, n_deviating: int) -> str:
    if base_rate is None:
        return "Brak kart sprawdzalnych w tekście albo brak rozkładu zerowego."
    share = f"{100 * base_rate:.1f}%" if base_rate >= 0.001 else "< 0.1%"
    tail = (
        "Odsetek tekstów referencyjnych (recenzje PolEmo, nie czat), które mają "
        "co najmniej jedno odchylenie wśród tych zjawisk: "
        if n_deviating == 0
        else "Odsetek tekstów referencyjnych (recenzje PolEmo, nie czat), które "
        f"mają co najmniej tyle zjawisk z odchyleniem ({n_deviating}): "
    )
    return (
        f"{tail}{share}. To udział w tekstach referencyjnych, "
        "a nie prawdopodobieństwo dla pacjenta."
    )


def card_status(
    card: CardLike,
    results: dict[str, Result],
    text: str,
    norm: Norm,
    n_words: int,
    *,
    registry: Registry = METRICS,
) -> CardStatus:
    decision = card_decision(card, registry=registry)
    if decision == "speech_only":
        return CardStatus(card, None, "not_checked", reason="speech_only")
    if decision == "needs_annotation":
        return CardStatus(card, None, "not_checked", reason="needs_annotation")
    key = card_key(card, registry=registry)
    if key is None:
        return CardStatus(card, None, "not_checked", reason="awaiting_llm")
    result = results[key]
    item = CardStatus(card, key, "not_checked", reason="too_short")
    if result.value is None:
        return item
    tail = norm.tails[key]
    x = observed(key, text, result.value, registry=registry)
    item.value, item.observed = result.value, x
    item.spans = (
        result.spans
        if card.direction == "more"
        else evidence_spans(key, text, card.direction, registry=registry)
    )
    if registry[key].context_only:
        item.status, item.reason = "not_checked", "context_only"
    elif card.direction == "less" and tail.basis == "count" and tail.low <= 0:
        item.status, item.reason = "not_checked", "untestable"
    elif deviates(tail, x, card.direction, n_words, norm.alpha):
        item.status, item.show, item.reason = "deviation", True, None
    else:
        item.status, item.reason = "in_range", None
    return item


def tally(
    entries: Iterable[tuple[str | None, str, str]], registry: Registry
) -> tuple[dict[str, set[str]], set[str], set[tuple[str, str]]]:
    """Phenomena of the tested cards: the units (phenomenon to its (measure,
    direction) tails), the deviating phenomena and the (phenomenon, direction)
    pairs some active card names. `entries` are (metric_key, direction, status)."""
    units: dict[str, set[str]] = {}
    deviating: set[str] = set()
    named: set[tuple[str, str]] = set()
    for key, direction, status in entries:
        if key is None or status not in ("deviation", "in_range"):
            continue
        phenomenon = registry[key].phenomenon
        units.setdefault(phenomenon, set()).add(f"{key}:{direction}")
        named.add((phenomenon, direction))
        if status == "deviation":
            deviating.add(phenomenon)
    return units, deviating, named


def analyze(
    text: str,
    cards: Sequence[CardLike],
    norm: Norm,
    null: Null | None = None,
    population: Literal["adult", "kids"] | None = None,
    *,
    registry: Registry = METRICS,
) -> Report:
    if population is not None:
        cards = [c for c in cards if c.population == population]
    elif len({c.population for c in cards}) > 1:
        raise ValueError(
            "Fiszki dotyczą różnych populacji; podaj population='adult' lub 'kids'."
        )
    n_words = len(tokenize(text))
    results = (
        evaluate(text, registry=registry)
        if n_words >= NORM_MIN_WORDS
        else {key: Result(None) for key in registry}
    )
    items = [
        card_status(c, results, text, norm, n_words, registry=registry) for c in cards
    ]

    units, deviating, named = tally(
        ((i.metric_key, i.card.direction, i.status) for i in items), registry
    )

    unmatched: list[Unmatched] = []
    context: list[ContextItem] = []
    for key, spec in registry.items():
        value = results[key].value
        if value is None:
            continue
        x, tail = observed(key, text, value, registry=registry), norm.tails[key]
        if spec.context_only:
            context.append(
                ContextItem(
                    metric_key=key,
                    metric_name=spec.name,
                    value=value,
                    where=where(tail, x),
                )
            )
            continue
        for direction in ("more", "less"):
            pair = (spec.phenomenon, direction)
            if deviates(tail, x, direction, n_words, norm.alpha) and pair not in named:
                named.add(pair)
                unmatched.append(
                    Unmatched(
                        metric_key=key,
                        metric_name=spec.name,
                        phenomenon=spec.phenomenon,
                        direction=direction,
                        value=value,
                    )
                )

    report = Report(
        n_words=n_words,
        items=items,
        unmatched_deviations=unmatched,
        context=context,
        highlights=merge_spans([s for i in items if i.show for s in i.spans]),
        n_active=len(units),
        n_deviating=len(deviating),
        n_cards_deviating=sum(i.status == "deviation" for i in items),
    )
    if null is not None and units:
        report.base_rate = base_rate(null, list(units.values()), max(len(deviating), 1))
    return report
