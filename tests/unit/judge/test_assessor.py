"""`CardAssessor.assess_retrieved` on one card: quote rules, spans and notes."""

import pytest

from adhd_screener.contracts import ExampleSnippet, Flashcard
from adhd_screener.contracts.screening import CardResult
from adhd_screener.judge.assessor import (
    NEUTRAL_NOTE,
    SINGLE_SYSTEM,
    CardAssessor,
    span_for_quote,
)
from tests.fakes import ScriptedLLM
from tests.unit.screening.cards import contract_card

pytestmark = pytest.mark.unit

CARD = contract_card("ND", "more")


class FakeExamples:
    def snippets(self, text, *, metric_key=None, card=None, k=3):
        return list[ExampleSnippet]()


class OneCard:
    def search(self, query: str, k: int = 5) -> list[tuple[Flashcard, float]]:
        return [(CARD, 0.5)]


def pad(text: str) -> str:
    """`text` followed by enough filler to reach the 60-word window minimum."""
    return text + " " + " ".join(["tło"] * 60)


def assess(llm: ScriptedLLM, turns: tuple[str, ...]) -> CardResult:
    found = CardAssessor(llm, FakeExamples()).assess_retrieved(turns, [CARD], OneCard())
    return found[CARD.id]


def reply(evidence: str, reason: str = "r", verdict: str = "present") -> ScriptedLLM:
    return ScriptedLLM(
        {SINGLE_SYSTEM: {"verdict": verdict, "evidence": evidence, "reason": reason}}
    )


def test_present_with_a_quote_over_20_words_becomes_absent() -> None:
    long = " ".join(["słowo"] * 21)
    out = assess(reply(long), (pad(long),))
    assert (out.status, out.evidence) == ("in_range", ())


def test_the_span_is_in_the_window_not_an_earlier_duplicate() -> None:
    turns = (" ".join(["a"] * 300) + " tak tak", pad("Drugie tak tak na końcu."))

    def answer(prompt: str) -> dict:
        window = prompt.split("<text>")[1].split("</text>")[0].strip()
        if window.startswith("Drugie"):
            return {"verdict": "present", "evidence": "tak tak", "reason": "tu"}
        return {"verdict": "absent", "evidence": "", "reason": "nie"}

    out = assess(ScriptedLLM({SINGLE_SYSTEM: answer}), turns)
    full = "\n\n".join(turns)
    span = out.evidence[0]
    assert (out.status, full[span.start : span.end]) == ("deviation", "tak tak")
    assert full[: span.start].count("tak tak") == 1


def test_a_short_tail_window_is_skipped_but_the_long_one_is_assessed() -> None:
    llm = reply("", verdict="absent")
    out = assess(llm, (" ".join(["słowo"] * 290), "Krótki ogon tak tak."))
    assert (out.status, llm.ask_count) == ("in_range", 1)


def test_a_diagnostic_note_is_replaced_but_the_verdict_and_quote_stay() -> None:
    reason = "Charakterystyczne dla ADHD, wskazuje na zaburzenie."
    out = assess(reply("powtarza", reason), (pad("Tekst z powtarza słowo."),))
    assert (out.status, out.method) == ("deviation", "llm")
    assert out.evidence[0].kind == "llm"
    assert out.note is not None
    assert out.note.startswith(NEUTRAL_NOTE)


def test_span_for_quote_covers_the_quote_without_punctuation() -> None:
    window = "Znaczy, to jest, no właściwie, nie wiem od czego zacząć."
    span = span_for_quote(
        window, 100, "znaczy to jest no właściwie nie wiem od czego zacząć", "k"
    )
    assert span is not None
    assert window[span.start - 100 : span.end - 100] == window[:-1]
