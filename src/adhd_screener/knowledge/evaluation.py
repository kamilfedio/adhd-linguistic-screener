import csv
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from adhd_screener.contracts import Flashcard, Provenance
from adhd_screener.pipelines.utils import norm_metric_name

from .ports import Extractor, Ingestor

KeyOf = Callable[[str, str], str | None]  # (metric_id, measure) -> registry key


@dataclass(frozen=True)
class ReviewedCard:
    article: str
    measure: str
    metric_id: str
    direction: str
    population: str

    @property
    def label(self) -> str:
        return f"{self.metric_id} {self.direction} {self.population}"


@dataclass(frozen=True)
class ArticleScore:
    article: str
    expected: int
    produced: int
    hits: list[str] = field(default_factory=list)
    misses: list[str] = field(default_factory=list)
    extras: list[str] = field(default_factory=list)
    wrong_direction: list[str] = field(default_factory=list)
    wrong_population: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class RunScore:
    articles: list[ArticleScore]

    def totals(self) -> dict[str, int]:
        return {
            "expected": sum(a.expected for a in self.articles),
            "produced": sum(a.produced for a in self.articles),
            "hits": sum(len(a.hits) for a in self.articles),
            "misses": sum(len(a.misses) for a in self.articles),
            "extras": sum(len(a.extras) for a in self.articles),
            "wrong_direction": sum(len(a.wrong_direction) for a in self.articles),
            "wrong_population": sum(len(a.wrong_population) for a in self.articles),
        }


def metric_id_of(measure: str) -> str:
    """`"pętle jednego węzła (L1)"` -> `"L1"` (the last parentheses)."""
    return measure.rsplit("(", 1)[-1].rstrip(") ") if "(" in measure else measure


def load_reviewed(path: Path) -> list[ReviewedCard]:
    with path.open(encoding="utf-8", newline="") as f:
        return [
            ReviewedCard(
                article=row["article"],
                measure=row["measure"],
                metric_id=metric_id_of(row["measure"]),
                direction=row["direction"],
                population=row["population"],
            )
            for row in csv.DictReader(f)
        ]


def _names(metric_id: str, measure: str) -> set[str]:
    polish = measure.split("(", 1)[0]
    return {n for n in (norm_metric_name(metric_id), norm_metric_name(polish)) if n}


def _same_measure(
    reviewed: ReviewedCard, card: Flashcard, key_of: KeyOf | None = None
) -> bool:
    card_id = card.metric_id or metric_id_of(card.measure)
    if _names(reviewed.metric_id, reviewed.measure) & _names(card_id, card.measure):
        return True
    if key_of is None:
        return False
    key = key_of(reviewed.metric_id, reviewed.measure)
    return key is not None and key == key_of(card_id, card.measure)


def _label(card: Flashcard) -> str:
    return f"{card.metric_id or card.measure} {card.direction} {card.population}"


def score_article(
    article: str,
    expected: Sequence[ReviewedCard],
    produced: Sequence[Flashcard],
    key_of: KeyOf | None = None,
) -> ArticleScore:
    """Match produced cards to reviewed cards one to one.

    - `hits`: reviewed cards with a produced card of the same measure, direction
      and population.
    - `misses`: every reviewed card without a hit.
    - `wrong_direction` and `wrong_population` are subsets of `misses`: the
      measure was found, but only in the other direction or for the other
      population.
    - `extras`: every produced card that is not a hit. A wrong-direction or
      wrong-population card is counted here too, so it is both a miss and a
      false alarm.
    """
    score = ArticleScore(article, expected=len(expected), produced=len(produced))
    used: set[int] = set()
    for reviewed in expected:
        same = [
            i
            for i, card in enumerate(produced)
            if i not in used
            and _same_measure(reviewed, card, key_of)
            and card.population == reviewed.population
        ]
        hit = next(
            (i for i in same if produced[i].direction == reviewed.direction), None
        )
        if hit is not None:
            used.add(hit)
            score.hits.append(reviewed.label)
            continue
        score.misses.append(reviewed.label)
        if same:
            score.wrong_direction.append(reviewed.label)
        elif any(
            i not in used
            and _same_measure(reviewed, card, key_of)
            and card.direction == reviewed.direction
            for i, card in enumerate(produced)
        ):
            score.wrong_population.append(reviewed.label)
    score.extras.extend(_label(c) for i, c in enumerate(produced) if i not in used)
    return score


def evaluate(
    extractor: Extractor,
    ingestor: Ingestor,
    articles: Mapping[str, Path],
    reviewed: Sequence[ReviewedCard],
    key_of: KeyOf | None = None,
) -> RunScore:
    scores: list[ArticleScore] = []
    for article, path in articles.items():
        cards = extractor.extract(ingestor.ingest(path))
        expected = [r for r in reviewed if r.article == article]
        scores.append(score_article(article, expected, cards, key_of))
    return RunScore(scores)


def artefact(
    runs: Sequence[RunScore],
    provenance: Provenance,
    meta: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """A JSON-ready record: who was evaluated, per-run totals and per-article rows.

    `provenance` comes from the extractor that ran (`Extractor.provenance`), so
    the extractor id/version, model and prompt hash are never guessed.
    """
    return {
        **(meta or {}),
        **provenance.model_dump(),
        "runs": [
            {"totals": run.totals(), "articles": [asdict(a) for a in run.articles]}
            for run in runs
        ],
    }
