"""Measures → norm band → flashcards of that measure → observed vs flashcard direction.

A flashcard is linked to a registered function by its English names: an exact
(normalised) name match first, BM25 over the registry only as a flagged fallback.
The same link drives the extraction-side gate (`example_decision`).
Evaluation: docs/eval_metrics_matching_2026-10-20.md.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from adhd_screener.metrics import METRICS, NEEDS_ANNOTATION, SPEECH_ONLY, compute_all
from adhd_screener.schemas import FlashcardSchema

# BM25 fallback threshold. Scores grow with the number of aliases, so lower values
# matched unrelated measures on the 111-entry glossary evaluation.
MIN_SCORE = 5.0
REPEAT_MIN = 2  # raw repeats that put a count-ruled measure in the "more" band
STOPWORDS = {"a", "an", "and", "in", "of", "per", "the", "to"}
_TERM_RE = re.compile(r"[^\W_]+")
_PARENS_RE = re.compile(r"\(([^()]*)\)")

ExampleDecision = Literal[
    "speech_only", "needs_annotation", "computed", "judged", "unknown"
]
GENERATE_EXAMPLES = {"judged", "unknown"}
MatchKind = Literal["exact", "bm25"]
Band = Literal["less", "normal", "more", "too_short", "no_norm"]


def terms(text: str) -> list[str]:
    """'Type-Token Ratios' -> ['type', 'token', 'ratio'], as in norm_metric_name."""
    words = _TERM_RE.findall(text.casefold())
    return [w.removesuffix("s") for w in words if w not in STOPWORDS]


def _name(text: str) -> str:
    """'Unfilled_Pauses' and 'unfilled pauses' become the same key."""
    return " ".join(terms(text))


def _metric_names(key: str) -> set[str]:
    return {_name(n) for n in [key, *METRICS[key].aliases]}


def card_names(card: FlashcardSchema) -> list[str]:
    """English names only: metric_id and the id in `measure` parens."""
    return [card.metric_id, *_PARENS_RE.findall(card.measure)]


def match_metric(
    metric_id: str, aliases: list[str], min_score: float = MIN_SCORE
) -> tuple[str, MatchKind] | None:
    """The registered function for this measure, and how it was found.

    Exact: the key whose names share the most normalised names with the measure
    (a tie goes to the first key in the registry). BM25: only when no name matches.
    """
    names = {_name(n) for n in [metric_id, *aliases]}
    hits = {key: len(names & _metric_names(key)) for key in METRICS}
    best = max(hits, key=lambda key: hits[key])
    if hits[best]:
        return best, "exact"
    keys = list(METRICS)
    corpus = [terms(" ".join([k, *METRICS[k].aliases])) for k in keys]
    scores = BM25Okapi(corpus).get_scores(terms(" ".join(names)))
    top = max(range(len(keys)), key=lambda i: scores[i])
    if scores[top] > 0 and scores[top] >= min_score:
        return keys[top], "bm25"
    return None


def card_key(card: FlashcardSchema) -> tuple[str, MatchKind] | None:
    """The function a card was linked to at extraction, else matched by its names."""
    if card.metric_key:
        return card.metric_key, "exact"
    return match_metric(card.metric_id, card_names(card)[1:])


def card_decision(card: FlashcardSchema) -> str:
    """Set by the pipeline; "unknown" (also the default) is recomputed from names."""
    if card.example_decision != "unknown":
        return card.example_decision
    return example_decision(card.metric_id, card_names(card)[1:])


def match_cards(
    metric_key: str, cards: list[FlashcardSchema]
) -> list[tuple[FlashcardSchema, MatchKind]]:
    """Flashcards linked to this function. Direction is not looked at."""
    found: list[tuple[FlashcardSchema, MatchKind]] = []
    for card in cards:
        match = card_key(card)
        if match is not None and match[0] == metric_key:
            found.append((card, match[1]))
    return found


def example_decision(metric_id: str, aliases: list[str]) -> ExampleDecision:
    """Speech-only and annotation measures first, then the function registry."""
    names = {_name(n) for n in [metric_id, *aliases]}
    if names & {_name(n) for n in SPEECH_ONLY}:
        return "speech_only"
    if names & {_name(n) for n in NEEDS_ANNOTATION}:
        return "needs_annotation"
    match = match_metric(metric_id, aliases)
    if match is None:
        return "unknown"
    return "judged" if METRICS[match[0]].judged else "computed"


class Percentiles(BaseModel):
    n: int
    p10: float
    p20: float
    p50: float
    p80: float
    p90: float


class Norm(BaseModel):
    source: str
    metrics: dict[str, Percentiles]


def load_norm(path: Path) -> Norm:
    return Norm.model_validate(json.loads(path.read_text()))


def band(
    value: float, pct: Percentiles, low: str = "p20", high: str = "p80"
) -> Literal["less", "normal", "more"]:
    if value < getattr(pct, low):
        return "less"
    if value > getattr(pct, high):
        return "more"
    return "normal"


@dataclass
class CardMatch:
    card: FlashcardSchema
    match: MatchKind  # "bm25" is a suggestion for the clinician to confirm
    verdict: Literal["zgodne", "przeciwne"]


@dataclass
class Finding:
    metric_key: str
    value: float | None
    band: Band
    matches: list[CardMatch] = field(default_factory=list)


def analyze(
    text: str,
    cards: list[FlashcardSchema],
    norm: Norm,
    population: Literal["adult", "kids"] | None = None,
    low: str = "p20",
    high: str = "p80",
) -> list[Finding]:
    """Every measure is reported; flashcards are looked up only outside the norm.

    Card matching skips speech-only and annotation measures, which no text shows.
    """
    if population is not None:
        cards = [c for c in cards if c.population == population]
    cards = [
        c for c in cards if card_decision(c) not in ("speech_only", "needs_annotation")
    ]
    findings: list[Finding] = []
    for key, value in compute_all(text).items():
        if value is None:
            findings.append(Finding(key, None, "too_short"))
            continue
        count = METRICS[key].count
        if count is not None:
            observed = "more" if count(text) >= REPEAT_MIN else "normal"
        elif key in norm.metrics:
            observed = band(value, norm.metrics[key], low, high)
        else:
            findings.append(Finding(key, value, "no_norm"))
            continue
        finding = Finding(key, value, observed)
        if observed != "normal":
            finding.matches = [
                CardMatch(c, m, "zgodne" if c.direction == observed else "przeciwne")
                for c, m in match_cards(key, cards)
            ]
        findings.append(finding)
    return findings
