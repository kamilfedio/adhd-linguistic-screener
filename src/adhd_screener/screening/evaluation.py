import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from adhd_screener.contracts import (
    AnalysisInput,
    Flashcard,
    Population,
    Provenance,
    card_id,
)
from adhd_screener.screening.ports import Analyzer

TESTED = ("deviation", "in_range")
REVIEW_PROVENANCE = Provenance(extractor="review", model="none", prompt_hash="none")


@dataclass(frozen=True)
class PairRow:
    measure: str
    pair: int
    present: str
    absent: str

    @property
    def testable(self) -> bool:
        return self.present in TESTED

    @property
    def hit(self) -> bool:
        return (
            self.testable and self.present == "deviation" and self.absent != "deviation"
        )


@dataclass(frozen=True)
class PairSummary:
    pairs: int
    testable: int
    present_dev: int
    absent_dev: int
    hits: int
    incomplete: int = 0


@dataclass(frozen=True)
class CardSummary:
    card_id: str
    metric_id: str
    testable: int
    present_dev: int
    absent_dev: int


@dataclass(frozen=True)
class CardAlarms:
    metric_id: str
    deviations: int = 0


@dataclass(frozen=True)
class FalseAlarms:
    population: Population | None
    texts: int
    with_deviation: int
    per_card: dict[str, CardAlarms]  # by card id

    @property
    def rate(self) -> float:
        return self.with_deviation / self.texts if self.texts else 0.0


def metric_id_of(measure: str) -> str:
    """`"pętle jednego węzła (L1)"` -> `"L1"`, as notebook 03 reads the cards."""
    return measure.rsplit("(", 1)[-1].rstrip(") ")


def load_review_cards(path: Path) -> list[Flashcard]:
    """The reviewed cards of `docs/flashcards_review.csv` as contract cards."""
    with path.open(encoding="utf-8", newline="") as f:
        cards = [
            Flashcard.model_validate(
                {
                    "id": "",
                    "feature": row["feature"],
                    "measure": row["measure"],
                    "direction": row["direction"],
                    "population": row["population"],
                    "description": row["description"],
                    "quotes": (row["quotes"],),
                    "metric_id": metric_id_of(row["measure"]),
                    "provenance": REVIEW_PROVENANCE,
                }
            )
            for row in csv.DictReader(f)
        ]
    return [
        c.model_copy(update={"id": card_id(c.measure, c.direction, c.population)})
        for c in cards
    ]


def status(analyzer: Analyzer, text: str, card: Flashcard) -> str:
    item = analyzer.analyze(AnalysisInput(patient_turns=(text,)), [card]).items[0]
    return item.reason or item.status


def pair_rows(
    analyzer: Analyzer,
    examples: Sequence[Mapping[str, Any]],
    cards: Sequence[Flashcard],
) -> tuple[list[PairRow], int]:
    """The complete pairs, sorted, and the number of incomplete ones."""
    by_id = {c.metric_id.casefold(): c for c in cards}
    found: dict[tuple[str, int], dict[str, str]] = {}
    for example in examples:
        card = by_id[str(example["measure"]).casefold()]
        key = (str(example["measure"]), int(example["pair"]))
        found.setdefault(key, {})[str(example["label"])] = status(
            analyzer, str(example["text"]), card
        )
    rows = [
        PairRow(measure, pair, labels["present"], labels["absent"])
        for (measure, pair), labels in sorted(found.items())
        if {"present", "absent"} <= labels.keys()
    ]
    return rows, len(found) - len(rows)


def pair_summary(rows: Sequence[PairRow], incomplete: int = 0) -> PairSummary:
    testable = [r for r in rows if r.testable]
    return PairSummary(
        pairs=len(rows),
        testable=len(testable),
        present_dev=sum(r.present == "deviation" for r in testable),
        absent_dev=sum(r.absent == "deviation" for r in testable),
        hits=sum(r.hit for r in testable),
        incomplete=incomplete,
    )


def card_summaries(
    rows: Sequence[PairRow], cards: Sequence[Flashcard]
) -> list[CardSummary]:
    out: list[CardSummary] = []
    for card in cards:
        mine = [
            r
            for r in rows
            if r.testable and r.measure.casefold() == card.metric_id.casefold()
        ]
        out.append(
            CardSummary(
                card_id=card.id,
                metric_id=card.metric_id,
                testable=len(mine),
                present_dev=sum(r.present == "deviation" for r in mine),
                absent_dev=sum(r.absent == "deviation" for r in mine),
            )
        )
    return out


def false_alarms(
    analyzer: Analyzer,
    texts: Sequence[str],
    cards: Sequence[Flashcard],
    population: Population | None,
) -> FalseAlarms:
    kept = [c for c in cards if population is None or c.population == population]
    counts = {c.id: 0 for c in kept}
    with_deviation = 0
    for text in texts:
        request = AnalysisInput(patient_turns=(text,), population=population)
        report = analyzer.analyze(request, kept)
        deviating = [
            c.id
            for c, item in zip(report.card_snapshots, report.items, strict=True)
            if item.status == "deviation"
        ]
        with_deviation += bool(deviating)
        for cid in deviating:
            counts[cid] += 1
    per_card = {c.id: CardAlarms(c.metric_id, counts[c.id]) for c in kept}
    return FalseAlarms(population, len(texts), with_deviation, per_card)
