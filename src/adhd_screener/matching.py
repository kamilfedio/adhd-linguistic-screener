import re
from typing import Literal

from adhd_screener.metrics import METRICS
from adhd_screener.schemas import FlashcardSchema
from adhd_screener.wordlists import NEEDS_ANNOTATION, SPEECH_ONLY

STOPWORDS = {"a", "an", "and", "in", "of", "per", "the", "to"}
_TERM_RE = re.compile(r"[^\W_]+")
_PARENS_RE = re.compile(r"\(([^()]*)\)")

ExampleDecision = Literal[
    "speech_only", "needs_annotation", "computed", "judged", "unknown"
]


def terms(text: str) -> list[str]:
    words = _TERM_RE.findall(text.casefold())
    return [w.removesuffix("s") for w in words if w not in STOPWORDS]


def _name(text: str) -> str:
    return " ".join(terms(text))


def _names(*names: str) -> set[str]:
    return {_name(n) for n in names}


METRIC_NAMES = {key: _names(key, *spec.aliases) for key, spec in METRICS.items()}
SPEECH_NAMES = _names(*SPEECH_ONLY)
ANNOTATION_NAMES = _names(*NEEDS_ANNOTATION)


def card_aliases(card: FlashcardSchema) -> list[str]:
    return _PARENS_RE.findall(card.measure)


def match_metric(metric_id: str, aliases: list[str]) -> str | None:
    names = _names(metric_id, *aliases)
    hits = {key: len(names & found) for key, found in METRIC_NAMES.items()}
    best = max(hits, key=lambda key: hits[key])
    return best if hits[best] else None


def card_key(card: FlashcardSchema) -> str | None:
    return match_metric(card.metric_id, card_aliases(card))


def card_decision(card: FlashcardSchema) -> str:
    return example_decision(card.metric_id, card_aliases(card))


def example_decision(metric_id: str, aliases: list[str]) -> ExampleDecision:
    names = _names(metric_id, *aliases)
    if names & SPEECH_NAMES:
        return "speech_only"
    if names & ANNOTATION_NAMES:
        return "needs_annotation"
    key = match_metric(metric_id, aliases)
    if key is None:
        return "unknown"
    return "judged" if METRICS[key].judged else "computed"
