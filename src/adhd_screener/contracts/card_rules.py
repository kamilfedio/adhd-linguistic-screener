from datetime import UTC, datetime

from .flashcards import CardSource, CardStatus, Flashcard

type MergeKey = tuple[str, str, str]

TRANSITIONS: dict[CardStatus, frozenset[CardStatus]] = {
    "proposed": frozenset({"accepted", "rejected"}),
    "accepted": frozenset({"withdrawn"}),
    "rejected": frozenset({"proposed"}),
    "withdrawn": frozenset(),
}


def utc_now() -> datetime:
    return datetime.now(UTC)


def norm_metric_name(name: str) -> str:
    words = name.casefold().replace("_", " ").replace("-", " ").split()
    return " ".join(word.removesuffix("s") for word in words)


def merge_key(card: Flashcard) -> MergeKey:
    """Cards with equal keys are one card with several sources."""
    return (
        norm_metric_name(card.metric_id or card.measure),
        card.direction,
        card.population,
    )


def can_transition(old: CardStatus, new: CardStatus) -> bool:
    return new in TRANSITIONS[old]


def check_transition(old: CardStatus, new: CardStatus) -> None:
    if not can_transition(old, new):
        raise ValueError(f"a {old} card cannot become {new}")


def card_sources(card: Flashcard, doc_id: str | None) -> list[CardSource]:
    """One source per quote; a document with no quote still gets one source."""
    if not card.quotes and doc_id is not None:
        return [CardSource(doc_id=doc_id, quote="")]
    return [CardSource(doc_id=doc_id, quote=q) for q in dict.fromkeys(card.quotes)]
