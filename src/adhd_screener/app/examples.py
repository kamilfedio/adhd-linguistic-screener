import hashlib
import json

from loguru import logger

from adhd_screener.app.bootstrap import Services, count_candidates
from adhd_screener.contracts import Example, ExampleLabel
from adhd_screener.llm import extract_json_content, load_prompt
from adhd_screener.screening.matching import EXAMPLE_DECISIONS, card_decision, card_key
from adhd_screener.screening.metrics import METRICS, word_count

SYSTEM = load_prompt("examples_generate")
MIN_WORDS = 60
MAX_WORDS = 150
REPEAT_HINT = (
    "słowo lub dwuwyrazowa fraza powtórzona od razu po sobie "
    "(„i i”, „było było”, „a potem a potem”)"
)
REPAIR_HINT = (
    "poprawianie się w trakcie, oznaczone słowem „znaczy”, „a nie,”, „czekaj”, "
    "„sorry” albo „poprawka”"
)
HINTS = {
    "repetitions_per100": REPEAT_HINT + "; bez poprawiania się w trakcie",
    "disfluencies_per100": REPAIR_HINT + " oraz " + REPEAT_HINT,
}


def _example_id(card_id: str, version: int, label: str) -> str:
    return hashlib.sha256(f"{card_id}|{version}|{label}".encode()).hexdigest()[:16]


def _ask(services: Services, card, label: str) -> str | None:
    hint = HINTS.get(card_key(card) or "")
    prompt = (
        f"etykieta: {label}\n"
        f"miara: {card.measure}\n"
        f"kierunek: {card.direction}\n"
        f"opis: {card.description}" + (f"\nwskazówka: {hint}" if hint else "")
    )
    raw = services.llm.ask(prompt, SYSTEM, disable_thinking=services.disable_thinking)
    text = json.loads(extract_json_content(raw))["text"].strip()
    n = int(word_count(text))
    if n < MIN_WORDS or n > MAX_WORDS:
        return None
    return text


def _length_ok(a: int, b: int) -> bool:
    lo, hi = min(a, b), max(a, b)
    return hi * 4 <= lo * 5


def _candidates_ok(key: str | None, present: str, absent: str) -> bool:
    if key is None or not METRICS[key].judged:
        return True
    return count_candidates(present) >= 1 and count_candidates(absent) == 0


def _pending(services: Services, card_id: str) -> bool:
    """A queued or running examples job of the card."""
    return any(
        job.kind == "examples"
        and job.status in ("queued", "running")
        and job.payload.get("card_id") == card_id
        for job in services.jobs.list()
    )


def enqueue_missing_examples(services: Services) -> int:
    """Queue generation for accepted cards that need examples, have none yet
    and have no generation job waiting."""
    have = {(e.card_id, e.card_version) for e in services.examples.list()}
    queued = [
        card
        for card in services.cards.list("accepted")
        if card_decision(card) in EXAMPLE_DECISIONS
        and (card.id, card.version) not in have
        and not _pending(services, card.id)
    ]
    for card in queued:
        services.jobs.enqueue("examples", {"card_id": card.id})
    return len(queued)


def generate_examples(services: Services, card_id: str) -> list[str]:
    card = services.cards.get(card_id)
    if card_decision(card) not in EXAMPLE_DECISIONS:
        return []
    present = _ask(services, card, "present")
    absent = _ask(services, card, "absent")
    if present is None or absent is None:
        logger.warning(
            "Examples {}: a text is outside {}-{} words", card_id, MIN_WORDS, MAX_WORDS
        )
        return []
    if not _length_ok(int(word_count(present)), int(word_count(absent))):
        logger.warning(
            "Examples {}: the two texts differ in length by over 25%", card_id
        )
        return []
    key = card_key(card)
    if not _candidates_ok(key, present, absent):
        logger.warning(
            "Examples {}: the candidate gate failed (present needs one, absent none)",
            card_id,
        )
        return []
    ids: list[str] = []
    pairs: tuple[tuple[ExampleLabel, str], ...] = (
        ("present", present),
        ("absent", absent),
    )
    for label, text in pairs:
        eid = _example_id(card.id, card.version, label)
        services.examples.add(
            Example(
                id=eid,
                card_id=card.id,
                card_version=card.version,
                metric_key=key,
                text=text,
                label=label,
                status="proposed",
            )
        )
        ids.append(eid)
    return ids
