from dataclasses import dataclass, field
from typing import Literal

from adhd_screener.matching import card_decision, card_key
from adhd_screener.metrics import (
    METRICS,
    NORM_MIN_WORDS,
    Direction,
    evaluate,
    evidence_spans,
)
from adhd_screener.norm import Norm, Null, base_rate, deviates, observed, position
from adhd_screener.schemas import FlashcardSchema
from adhd_screener.spans import Result, Span, merge_spans
from adhd_screener.tokens import tokenize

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
    card: FlashcardSchema
    metric_key: str | None
    status: Status
    value: float | None = None
    observed: float | None = None
    percentile: float | None = None
    spans: list[Span] = field(default_factory=list)
    show: bool = False
    reason: Reason | None = None


@dataclass
class Unmatched:
    metric_key: str
    phenomenon: str
    direction: Direction
    value: float
    percentile: float


@dataclass
class ContextItem:
    metric_key: str
    value: float
    percentile: float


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
        if self.n_words < NORM_MIN_WORDS:
            return (
                f"Tekst ma mniej niż {NORM_MIN_WORDS} słów (dolna granica referencji), "
                "dlatego żadna miara nie została przetestowana."
            )
        if self.n_active == 0:
            return "Żadna z fiszek nie jest sprawdzalna na tym tekście."
        count = (
            f"Zjawisk z odchyleniem: {self.n_deviating} z {self.n_active} "
            f"(fiszek: {self.n_cards_deviating})."
        )
        if self.n_deviating == 0:
            return f"Nie stwierdzono odchylenia od referencji. {count}"
        return f"Stwierdzono odchylenia od referencji. {count}"

    @property
    def base_rate_note(self) -> str:
        if self.base_rate is None:
            return "Brak kart sprawdzalnych w tekście albo brak rozkładu zerowego."
        share = f"{100 * self.base_rate:.1f}%" if self.base_rate >= 0.001 else "< 0.1%"
        tail = (
            "Odsetek tekstów referencyjnych (recenzje PolEmo, nie czat), które mają "
            "co najmniej jedno odchylenie wśród tych zjawisk: "
            if self.n_deviating == 0
            else "Odsetek tekstów referencyjnych (recenzje PolEmo, nie czat), które "
            f"mają co najmniej tyle zjawisk z odchyleniem ({self.n_deviating}): "
        )
        return (
            f"{tail}{share}. To udział w tekstach referencyjnych, "
            "a nie prawdopodobieństwo dla pacjenta."
        )


def card_status(
    card: FlashcardSchema,
    results: dict[str, Result],
    text: str,
    norm: Norm,
    n_words: int,
) -> CardStatus:
    decision = card_decision(card)
    if decision == "speech_only":
        return CardStatus(card, None, "not_checked", reason="speech_only")
    if decision == "needs_annotation":
        return CardStatus(card, None, "not_checked", reason="needs_annotation")
    key = card_key(card)
    if key is None:
        return CardStatus(card, None, "not_checked", reason="awaiting_llm")
    result = results[key]
    item = CardStatus(card, key, "not_checked", reason="too_short")
    if result.value is None:
        return item
    tail = norm.tails[key]
    x = observed(key, text, result.value)
    item.value, item.observed = result.value, x
    item.percentile = position(tail, x)
    item.spans = (
        result.spans
        if card.direction == "more"
        else evidence_spans(key, text, card.direction)
    )
    if METRICS[key].context_only:
        item.status, item.reason = "not_checked", "context_only"
    elif card.direction == "less" and tail.basis == "count" and tail.low <= 0:
        item.status, item.reason = "not_checked", "untestable"
    elif deviates(tail, x, card.direction, n_words, norm.alpha):
        item.status, item.show, item.reason = "deviation", True, None
    else:
        item.status, item.reason = "in_range", None
    return item


def analyze(
    text: str,
    cards: list[FlashcardSchema],
    norm: Norm,
    null: Null | None = None,
    population: Literal["adult", "kids"] | None = None,
) -> Report:
    if population is not None:
        cards = [c for c in cards if c.population == population]
    elif len({c.population for c in cards}) > 1:
        raise ValueError(
            "Fiszki dotyczą różnych populacji; podaj population='adult' lub 'kids'."
        )
    n_words = len(tokenize(text))
    results = (
        evaluate(text)
        if n_words >= NORM_MIN_WORDS
        else {key: Result(None) for key in METRICS}
    )
    items = [card_status(c, results, text, norm, n_words) for c in cards]

    units: dict[str, set[str]] = {}
    deviating: set[str] = set()
    named: set[tuple[str, str]] = set()
    for item in items:
        if item.metric_key is None or item.status not in ("deviation", "in_range"):
            continue
        phenomenon = METRICS[item.metric_key].phenomenon
        units.setdefault(phenomenon, set()).add(
            f"{item.metric_key}:{item.card.direction}"
        )
        named.add((phenomenon, item.card.direction))
        if item.status == "deviation":
            deviating.add(phenomenon)

    unmatched: list[Unmatched] = []
    context: list[ContextItem] = []
    for key, spec in METRICS.items():
        value = results[key].value
        if value is None:
            continue
        x, tail = observed(key, text, value), norm.tails[key]
        if spec.context_only:
            context.append(ContextItem(key, value, position(tail, x)))
            continue
        for direction in ("more", "less"):
            pair = (spec.phenomenon, direction)
            if deviates(tail, x, direction, n_words, norm.alpha) and pair not in named:
                named.add(pair)
                unmatched.append(
                    Unmatched(key, spec.phenomenon, direction, value, position(tail, x))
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
