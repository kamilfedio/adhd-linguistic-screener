import re
from dataclasses import dataclass, field, replace
from typing import Literal

from adhd_screener.schemas import RuleSchema

RuleStatus = Literal["staged", "accepted", "deleted"]
RuleFilter = Literal["all", "staged", "accepted", "deleted"]
ProposalStatus = Literal["pending", "applied", "discarded"]

STATUS_LABELS: dict[RuleStatus, str] = {
    "staged": "Oczekująca",
    "accepted": "Zaakceptowana",
    "deleted": "Usunięta",
}
FILTER_LABELS: dict[RuleFilter, str] = {
    "all": "Wszystkie",
    "staged": "Oczekujące",
    "accepted": "Zaakceptowane",
    "deleted": "Usunięte",
}


@dataclass(frozen=True)
class StudioRule:
    id: str
    description: str
    source_fragment: str
    positives: list[str]
    negatives: list[str]
    section: str | None = None
    status: RuleStatus = "staged"
    edited: bool = False
    origin: Literal["extracted", "manual"] = "extracted"

    @property
    def title(self) -> str:
        text = self.id.replace("-", " ").replace("_", " ").strip()
        return text[:1].upper() + text[1:]

    @classmethod
    def from_schema(cls, rule: RuleSchema) -> "StudioRule":
        section = (
            None if rule.chunk_index is None else f"fragment {rule.chunk_index + 1}"
        )
        return cls(
            id=rule.name,
            description=rule.description,
            source_fragment=rule.source_fragment,
            positives=[e.text for e in rule.examples if e.label == "positive"],
            negatives=[e.text for e in rule.examples if e.label == "negative"],
            section=section,
        )


@dataclass(frozen=True)
class Proposal:
    rule_id: str
    before: str
    after: str
    add_positives: list[str] = field(default_factory=list)
    add_negatives: list[str] = field(default_factory=list)
    remove_positives: list[str] = field(default_factory=list)
    remove_negatives: list[str] = field(default_factory=list)
    delete_rules: list[StudioRule] = field(default_factory=list)
    new_rule: StudioRule | None = None
    status: ProposalStatus = "pending"

    @property
    def changes_description(self) -> bool:
        return self.after.strip() != self.before.strip()

    @property
    def has_changes(self) -> bool:
        return (
            self.changes_description
            or bool(self.delete_rules)
            or any(
                (
                    self.new_rule,
                    self.add_positives,
                    self.add_negatives,
                    self.remove_positives,
                    self.remove_negatives,
                )
            )
        )


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "bot"]
    text: str
    proposal: Proposal | None = None


def count_by_status(rules: list[StudioRule]) -> dict[RuleFilter, int]:
    counts: dict[RuleFilter, int] = {
        "all": len(rules),
        "staged": 0,
        "accepted": 0,
        "deleted": 0,
    }
    for rule in rules:
        counts[rule.status] += 1
    return counts


def filter_rules(rules: list[StudioRule], flt: RuleFilter) -> list[StudioRule]:
    return [rule for rule in rules if flt == "all" or rule.status == flt]


def set_status(
    rules: list[StudioRule], rule_id: str, status: RuleStatus
) -> list[StudioRule]:
    return [
        replace(rule, status=status) if rule.id == rule_id else rule for rule in rules
    ]


def accept_all_staged(rules: list[StudioRule]) -> list[StudioRule]:
    return [
        replace(rule, status="accepted") if rule.status == "staged" else rule
        for rule in rules
    ]


def merge_new_rules(
    existing: list[StudioRule], incoming: list[StudioRule]
) -> list[StudioRule]:
    """Append incoming rules, skipping ids the reviewer already has."""
    known = {rule.id for rule in existing}
    return existing + [rule for rule in incoming if rule.id not in known]


def unique_rule_id(base: str, existing: list[StudioRule]) -> str:
    """Kebab-case id derived from ``base`` that no existing rule uses yet."""
    slug = re.sub(r"[^\w]+", "-", base.strip().lower()).strip("-_") or "nowa-regula"
    known = {rule.id for rule in existing}
    candidate, n = slug, 2
    while candidate in known:
        candidate = f"{slug}-{n}"
        n += 1
    return candidate


def apply_proposal(rules: list[StudioRule], proposal: Proposal) -> list[StudioRule]:
    """Apply a proposal: add a manual rule, delete a staged rule or revise one.

    Accepted and deleted rules are never edited or deleted.
    """
    if proposal.new_rule is not None:
        new = replace(proposal.new_rule, id=unique_rule_id(proposal.new_rule.id, rules))
        return [*rules, new]
    if proposal.delete_rules:
        doomed = {rule.id for rule in proposal.delete_rules}
        return [
            replace(rule, status="deleted")
            if rule.id in doomed and rule.status == "staged"
            else rule
            for rule in rules
        ]
    return [
        replace(
            rule,
            description=(
                proposal.after if proposal.changes_description else rule.description
            ),
            positives=[p for p in rule.positives if p not in proposal.remove_positives]
            + proposal.add_positives,
            negatives=[n for n in rule.negatives if n not in proposal.remove_negatives]
            + proposal.add_negatives,
            edited=True,
        )
        if rule.id == proposal.rule_id and rule.status == "staged"
        else rule
        for rule in rules
    ]


def initial_messages() -> list[ChatMessage]:
    return [
        ChatMessage(
            "bot",
            "Wybierz oczekującą regułę po lewej i napisz, jak ją zmienić. Mogę "
            "zaostrzyć definicję oraz dodać lub usunąć przykłady. Gdy żadna reguła "
            "nie jest wybrana, napisz, jaką regułę dodać albo którą usunąć. "
            "Zaakceptowanych reguł nie można edytować.",
        )
    ]
