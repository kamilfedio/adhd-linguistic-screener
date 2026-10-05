import pytest

from adhd_screener.clients.llm import CompletionError
from adhd_screener.ui.assistant import (
    FALLBACK_TEXT,
    MAX_COMPLETION_TOKENS,
    UNPARSABLE_TEXT,
    RuleAssistant,
)
from adhd_screener.ui.rules import StudioRule

pytestmark = pytest.mark.unit

RULE = StudioRule(
    id="r",
    description="stara",
    source_fragment="f",
    positives=["p"],
    negatives=["krótki", "ten jest najdłuższy"],
)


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
    RuleAssistant(llm).reply(RULE, "?")
    assert llm.max_completion_tokens == MAX_COMPLETION_TOKENS


def test_reply_builds_proposal_with_additions_and_removals() -> None:
    llm = FakeLLM(
        '```json\n{"message":"Proponuję","description":"nowa",'
        '"add_negative_examples":["g"],"remove_negative_indices":[2]}\n```'
    )
    reply = RuleAssistant(llm).reply(RULE, "zaostrz")
    assert reply.text == "Proponuję"
    assert reply.proposal is not None
    assert (reply.proposal.before, reply.proposal.after) == ("stara", "nowa")
    assert reply.proposal.add_negatives == ["g"]
    assert reply.proposal.remove_negatives == ["ten jest najdłuższy"]


def test_reply_removal_only_keeps_description() -> None:
    llm = FakeLLM('{"message":"ok","remove_negative_indices":[1,2]}')
    proposal = RuleAssistant(llm).reply(RULE, "usuń").proposal
    assert proposal is not None
    assert not proposal.changes_description
    assert proposal.remove_negatives == RULE.negatives


def test_reply_with_only_invalid_indices_has_no_proposal_and_says_so() -> None:
    llm = FakeLLM('{"message":"Usunąłem.","remove_negative_indices":[9]}')
    reply = RuleAssistant(llm).reply(RULE, "usuń")
    assert reply.proposal is None
    assert "nic nie zostanie zmienione" in reply.text


def test_reply_without_change_has_no_proposal() -> None:
    llm = FakeLLM('{"message":"nic do zmiany","description":""}')
    assert RuleAssistant(llm).reply(RULE, "?").proposal is None


def test_reply_accepts_examples_echoed_as_objects() -> None:
    llm = FakeLLM(
        '{"message":"Proponuję","add_negative_examples":'
        '[{"index":2,"text":"nowy graniczny"}],'
        '"remove_negative_indices":[{"index":1}]}'
    )
    proposal = RuleAssistant(llm).reply(RULE, "?").proposal
    assert proposal is not None
    assert proposal.add_negatives == ["nowy graniczny"]
    assert proposal.remove_negatives == ["krótki"]


@pytest.mark.parametrize(
    ("response", "expected"),
    [("not json", UNPARSABLE_TEXT), (CompletionError("down"), FALLBACK_TEXT)],
)
def test_reply_falls_back_on_bad_llm_output(
    response: str | Exception, expected: str
) -> None:
    reply = RuleAssistant(FakeLLM(response)).reply(RULE, "?")
    assert reply.text == expected
    assert reply.proposal is None


RULES = [RULE, StudioRule("done", "d", "f", [], [], status="accepted")]


def test_detached_add_uses_doctor_comment_as_source() -> None:
    llm = FakeLLM(
        '{"message":"Proponuję","action":"add","id":"Nowa Reguła!",'
        '"description":"opis","positive_examples":[{"text":"a"}],'
        '"negative_examples":["b"]}'
    )
    reply = RuleAssistant(llm).reply_detached("  dodaj regułę o pauzach ", RULES)
    assert reply.proposal is not None
    rule = reply.proposal.new_rule
    assert rule is not None
    assert rule.source_fragment == "dodaj regułę o pauzach"
    assert (rule.id, rule.origin, rule.status) == ("nowa-reguła", "manual", "staged")
    assert (rule.positives, rule.negatives) == (["a"], ["b"])


def test_detached_add_id_is_made_unique() -> None:
    llm = FakeLLM('{"message":"m","action":"add","id":"r","description":"opis"}')
    reply = RuleAssistant(llm).reply_detached("x", RULES)
    assert reply.proposal is not None
    assert reply.proposal.rule_id == "r-2"


def test_detached_delete_staged_rule() -> None:
    llm = FakeLLM('{"message":"m","action":"delete","rule_ids":["r","done","x"]}')
    reply = RuleAssistant(llm).reply_detached("usuń r", RULES)
    assert reply.proposal is not None
    assert [r.id for r in reply.proposal.delete_rules] == ["r"]


@pytest.mark.parametrize("ids", ['""', '"none"', "[]", '["none"]'])
def test_detached_delete_without_ids_is_a_clarifying_reply(ids: str) -> None:
    llm = FakeLLM(f'{{"message":"Które?","action":"delete","rule_ids":{ids}}}')
    reply = RuleAssistant(llm).reply_detached("usuń reguły", RULES)
    assert (reply.text, reply.proposal) == ("Które?", None)


@pytest.mark.parametrize("rule_id", ["done", "nie-ma"])
def test_detached_delete_rejects_accepted_and_unknown(rule_id: str) -> None:
    llm = FakeLLM(f'{{"message":"m","action":"delete","rule_ids":["{rule_id}"]}}')
    reply = RuleAssistant(llm).reply_detached("usuń", RULES)
    assert reply.proposal is None
    assert "Nie udało się" in reply.text


def test_detached_none_and_failures() -> None:
    assistant = RuleAssistant(FakeLLM('{"message":"Doprecyzuj","action":"none"}'))
    reply = assistant.reply_detached("hm", RULES)
    assert (reply.text, reply.proposal) == ("Doprecyzuj", None)
    bad = RuleAssistant(FakeLLM("nie json")).reply_detached("x", RULES)
    assert bad.text == UNPARSABLE_TEXT
    down = RuleAssistant(FakeLLM(CompletionError("x"))).reply_detached("x", RULES)
    assert down.text == FALLBACK_TEXT
