import pytest

from adhd_screener.clients.llm import CompletionError
from adhd_screener.ui.assistant import (
    FALLBACK_TEXT,
    MAX_COMPLETION_TOKENS,
    UNPARSABLE_TEXT,
    FlashcardAssistant,
)
from adhd_screener.ui.flashcards import Flashcard

pytestmark = pytest.mark.unit

CARD = Flashcard(id="r", description="stara", source_fragment="f")
CARDS = [CARD, Flashcard("done", "d", "f", status="accepted")]


class FakeLLM:
    def __init__(self, response: str | Exception) -> None:
        self._response = response
        self.max_completion_tokens: int | None = None

    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        self.max_completion_tokens = max_completion_tokens
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


def test_reply_requests_room_for_thinking() -> None:
    llm = FakeLLM('{"message":"ok","description":""}')
    FlashcardAssistant(llm).reply(CARD, "?")
    assert llm.max_completion_tokens == MAX_COMPLETION_TOKENS


def test_reply_proposes_new_description() -> None:
    llm = FakeLLM('```json\n{"message":"Proponuję","description":"nowa"}\n```')
    reply = FlashcardAssistant(llm).reply(CARD, "zaostrz")
    assert reply.text == "Proponuję"
    assert reply.proposal is not None
    assert (reply.proposal.before, reply.proposal.after) == ("stara", "nowa")


def test_reply_without_change_has_no_proposal() -> None:
    llm = FakeLLM('{"message":"nic do zmiany","description":"stara"}')
    assert FlashcardAssistant(llm).reply(CARD, "?").proposal is None


@pytest.mark.parametrize(
    ("response", "expected"),
    [("not json", UNPARSABLE_TEXT), (CompletionError("down"), FALLBACK_TEXT)],
)
def test_reply_falls_back_on_bad_llm_output(
    response: str | Exception, expected: str
) -> None:
    reply = FlashcardAssistant(FakeLLM(response)).reply(CARD, "?")
    assert (reply.text, reply.proposal) == (expected, None)


def test_detached_add_uses_doctor_comment_as_source() -> None:
    llm = FakeLLM(
        '{"message":"Proponuję","action":"add","id":"Nowa Fiszka!",'
        '"measure":"liczba pauz","feature":"pauzy","description":"opis"}'
    )
    reply = FlashcardAssistant(llm).reply_detached("  dodaj fiszkę o pauzach ", CARDS)
    assert reply.proposal is not None
    card = reply.proposal.new_flashcard
    assert card is not None
    assert card.source_fragment == "dodaj fiszkę o pauzach"
    assert (card.id, card.origin, card.status) == ("nowa-fiszka", "manual", "staged")
    assert (card.measure, card.feature) == ("liczba pauz", "pauzy")


def test_detached_add_id_is_made_unique() -> None:
    llm = FakeLLM('{"message":"m","action":"add","id":"r","description":"opis"}')
    reply = FlashcardAssistant(llm).reply_detached("x", CARDS)
    assert reply.proposal is not None
    assert reply.proposal.flashcard_id == "r-2"


def test_detached_delete_staged_flashcard() -> None:
    llm = FakeLLM('{"message":"m","action":"delete","ids":["r","done","x"]}')
    reply = FlashcardAssistant(llm).reply_detached("usuń r", CARDS)
    assert reply.proposal is not None
    assert [c.id for c in reply.proposal.delete_flashcards] == ["r"]


def test_detached_delete_accepts_dict_shaped_ids() -> None:
    llm = FakeLLM('{"message":"m","action":"delete","ids":[{"id":"r"},{"id":"x"}]}')
    reply = FlashcardAssistant(llm).reply_detached("usuń r", CARDS)
    assert reply.proposal is not None
    assert [c.id for c in reply.proposal.delete_flashcards] == ["r"]


@pytest.mark.parametrize("ids", ['""', '"none"', "[]", '["none"]'])
def test_detached_delete_without_ids_is_a_clarifying_reply(ids: str) -> None:
    llm = FakeLLM(f'{{"message":"Które?","action":"delete","ids":{ids}}}')
    reply = FlashcardAssistant(llm).reply_detached("usuń fiszki", CARDS)
    assert (reply.text, reply.proposal) == ("Które?", None)


@pytest.mark.parametrize("card_id", ["done", "nie-ma"])
def test_detached_delete_rejects_accepted_and_unknown(card_id: str) -> None:
    llm = FakeLLM(f'{{"message":"m","action":"delete","ids":["{card_id}"]}}')
    reply = FlashcardAssistant(llm).reply_detached("usuń", CARDS)
    assert reply.proposal is None
    assert "Nie udało się" in reply.text


def test_detached_none() -> None:
    llm = FakeLLM('{"message":"Doprecyzuj","action":"none"}')
    reply = FlashcardAssistant(llm).reply_detached("hm", CARDS)
    assert (reply.text, reply.proposal) == ("Doprecyzuj", None)
