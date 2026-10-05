import pytest

from adhd_screener.schemas import RuleExample, RuleSchema
from adhd_screener.ui.components import rule_card
from adhd_screener.ui.rules import (
    Proposal,
    StudioRule,
    accept_all_staged,
    apply_proposal,
    count_by_status,
    filter_rules,
    merge_new_rules,
    set_status,
    unique_rule_id,
)

pytestmark = pytest.mark.unit


def _rule(rule_id: str, status: str = "staged") -> StudioRule:
    return StudioRule(
        id=rule_id,
        description=f"opis {rule_id}",
        source_fragment="źródło",
        positives=["poz"],
        negatives=["krótki", "ten jest najdłuższy"],
        status=status,  # type: ignore[arg-type]
    )


def sample_rules() -> list[StudioRule]:
    return [
        _rule("a"),
        _rule("b"),
        _rule("c", "accepted"),
        _rule("d", "deleted"),
    ]


def test_from_schema_splits_examples_and_humanizes_title() -> None:
    schema = RuleSchema(
        chunk_index=2,
        name="petle-l1",
        description="d",
        source_fragment="s",
        examples=[
            RuleExample(text="a", label="positive"),
            RuleExample(text="b", label="negative"),
        ],
    )
    rule = StudioRule.from_schema(schema)
    assert (rule.positives, rule.negatives) == (["a"], ["b"])
    assert rule.title == "Petle l1"
    assert rule.section == "fragment 3"
    assert rule.status == "staged"


def test_status_transitions_and_counts() -> None:
    rules = sample_rules()
    assert count_by_status(rules) == {
        "all": 4,
        "staged": 2,
        "accepted": 1,
        "deleted": 1,
    }
    rules = accept_all_staged(rules)
    assert count_by_status(rules)["staged"] == 0
    assert count_by_status(rules)["deleted"] == 1
    rules = set_status(rules, "a", "deleted")
    assert [r.id for r in filter_rules(rules, "deleted")] == ["a", "d"]


def test_merge_new_rules_skips_known_ids() -> None:
    rules = sample_rules()
    assert merge_new_rules(rules, rules[:2]) == rules


def test_apply_proposal_edits_staged_rule() -> None:
    proposal = Proposal(
        "a",
        "opis a",
        "nowa definicja",
        add_negatives=["gr"],
        remove_negatives=["krótki"],
    )
    rule = apply_proposal(sample_rules(), proposal)[0]
    assert rule.edited
    assert rule.description == "nowa definicja"
    assert rule.negatives == ["ten jest najdłuższy", "gr"]
    assert rule.status == "staged"


def test_apply_proposal_keeps_description_when_proposal_does_not_change_it() -> None:
    rules = apply_proposal(
        sample_rules(),
        Proposal("a", "opis a", "nowa definicja"),
    )
    example_only = Proposal("a", "opis a", "opis a", add_positives=["extra"])
    rule = apply_proposal(rules, example_only)[0]
    assert rule.description == "nowa definicja"
    assert rule.positives == ["poz", "extra"]


@pytest.mark.parametrize("rule_id", ["c", "d"])
def test_apply_proposal_never_edits_accepted_or_deleted_rule(rule_id: str) -> None:
    rules = sample_rules()
    assert apply_proposal(rules, Proposal(rule_id, "x", "nowa")) == rules


def test_rule_card_escapes_user_text() -> None:
    rule = StudioRule(
        id="x",
        description="<script>alert(1)</script>",
        source_fragment="a&b",
        positives=[],
        negatives=[],
    )
    html = rule_card(rule)
    assert "<script>" not in html
    assert "a&amp;b" in html


def test_rule_card_shows_examples_by_default() -> None:
    html = rule_card(_rule("a"))
    assert "Przykłady pozytywne" in html
    assert "Przykłady graniczne" in html
    assert "wygenerowane na podstawie" in html


def test_deleted_rule_card_hides_examples() -> None:
    html = rule_card(_rule("d", "deleted"))
    assert "Przykłady pozytywne" not in html


def test_apply_delete_proposal_only_deletes_staged() -> None:
    rules = sample_rules()
    proposal = Proposal("a", "", "", delete_rules=[rules[0], rules[1], rules[2]])
    out = {r.id: r.status for r in apply_proposal(rules, proposal)}
    assert out == {"a": "deleted", "b": "deleted", "c": "accepted", "d": "deleted"}


def test_apply_new_rule_appends_with_unique_id() -> None:
    rules = sample_rules()
    new = StudioRule("a", "opis", "komentarz", [], [], origin="manual")
    out = apply_proposal(rules, Proposal("a", "", "", new_rule=new))
    assert [r.id for r in out] == ["a", "b", "c", "d", "a-2"]
    assert out[-1].status == "staged"


def test_new_rule_and_delete_count_as_changes() -> None:
    assert Proposal("a", "", "", delete_rules=[_rule("a")]).has_changes
    assert Proposal("a", "", "", new_rule=_rule("a")).has_changes


def test_unique_rule_id_slugifies() -> None:
    assert unique_rule_id("  Moja Reguła! ", []) == "moja-reguła"
    assert unique_rule_id("", []) == "nowa-regula"
    assert unique_rule_id("a", sample_rules()) == "a-2"
