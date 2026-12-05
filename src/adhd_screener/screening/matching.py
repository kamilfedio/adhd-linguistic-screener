import re
from collections.abc import Sequence
from typing import Literal, Protocol

from adhd_screener.screening.metrics import METRICS, Direction, Registry
from adhd_screener.screening.wordlists import NEEDS_ANNOTATION, SPEECH_ONLY

STOPWORDS = {"a", "an", "and", "in", "of", "per", "the", "to"}
_TERM_RE = re.compile(r"[^\W_]+")
_PARENS_RE = re.compile(r"\(([^()]*)\)")

ExampleDecision = Literal[
    "speech_only", "needs_annotation", "computed", "judged", "unknown"
]


class CardLike(Protocol):
    """What screening reads from a card: `FlashcardSchema` and `Flashcard` both fit."""

    @property
    def measure(self) -> str: ...
    @property
    def metric_id(self) -> str: ...
    @property
    def direction(self) -> Direction: ...
    @property
    def population(self) -> str: ...
    @property
    def quotes(self) -> Sequence[str]: ...


def terms(text: str) -> list[str]:
    words = _TERM_RE.findall(text.casefold())
    return [w.removesuffix("s") for w in words if w not in STOPWORDS]


def _name(text: str) -> str:
    return " ".join(terms(text))


def _names(*names: str) -> set[str]:
    return {_name(n) for n in names}


def metric_names(registry: Registry) -> dict[str, set[str]]:
    return {key: _names(key, *spec.aliases) for key, spec in registry.items()}


SPEECH_NAMES = _names(*SPEECH_ONLY)
ANNOTATION_NAMES = _names(*NEEDS_ANNOTATION)


def card_aliases(card: CardLike) -> list[str]:
    return _PARENS_RE.findall(card.measure)


def match_metric(
    metric_id: str, aliases: list[str], *, registry: Registry = METRICS
) -> str | None:
    names = _names(metric_id, *aliases)
    found = metric_names(registry)
    hits = {key: len(names & keys) for key, keys in found.items()}
    best = max(hits, key=lambda key: hits[key], default=None)
    return best if best is not None and hits[best] else None


def card_key(card: CardLike, *, registry: Registry = METRICS) -> str | None:
    return match_metric(card.metric_id, card_aliases(card), registry=registry)


# cards whose few-shot examples are generated: the judge's code measures and the
# cards the LLM assesses (no code function)
EXAMPLE_DECISIONS = ("judged", "unknown")


def card_decision(card: CardLike, *, registry: Registry = METRICS) -> str:
    return example_decision(card.metric_id, card_aliases(card), registry=registry)


def example_decision(
    metric_id: str, aliases: list[str], *, registry: Registry = METRICS
) -> ExampleDecision:
    names = _names(metric_id, *aliases)
    if names & SPEECH_NAMES:
        return "speech_only"
    if names & ANNOTATION_NAMES:
        return "needs_annotation"
    key = match_metric(metric_id, aliases, registry=registry)
    if key is None:
        return "unknown"
    return "judged" if registry[key].judged else "computed"
