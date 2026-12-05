import json
from dataclasses import dataclass
from typing import Literal

from loguru import logger
from pydantic import BaseModel, ValidationError

from adhd_screener.contracts import Flashcard
from adhd_screener.llm import LLM, CompletionError, extract_json_content, load_prompt

from .ports import FlashcardRepo

MAX_COMPLETION_TOKENS = 8192

UNPARSABLE_TEXT = (
    "Model odpowiedział w nieoczekiwanym formacie, więc nie mogę przygotować "
    "propozycji. Spróbuj ponownie lub sformułuj prośbę inaczej."
)
FALLBACK_TEXT = (
    "Nie udało się teraz przygotować poprawki. Sprawdź, czy model działa, "
    "i spróbuj ponownie."
)

# `stale`: approved, but the card changed after the proposal, so nothing applied.
ProposalStatus = Literal["pending", "applied", "discarded", "stale"]


@dataclass(frozen=True)
class Proposal:
    flashcard_id: str
    before: str
    after: str
    new_version: bool = False  # an edit of an accepted card
    status: ProposalStatus = "pending"

    @property
    def changes_description(self) -> bool:
        return self.after.strip() != self.before.strip()


@dataclass(frozen=True)
class AssistantReply:
    text: str
    proposal: Proposal | None = None


def apply_proposal(repo: FlashcardRepo, proposal: Proposal, *, actor: str) -> bool:
    """Apply an edit of a proposed card; False when nothing applies.

    Edits of accepted cards go through `app.cards`.
    """
    if proposal.new_version:
        return False
    card = repo.get(proposal.flashcard_id)
    stale = card.description != proposal.before
    if card.status != "proposed" or stale or not proposal.changes_description:
        return False
    repo.update_proposal(card.id, description=proposal.after, actor=actor)
    return True


class _EditPayload(BaseModel):
    message: str
    description: str = ""


def build_prompt(card: Flashcard, request: str) -> str:
    card_json = json.dumps(
        {
            "measure": card.measure,
            "feature": card.feature,
            "direction": card.direction,
            "population": card.population,
            "description": card.description,
            "source_fragment": card.quotes[0] if card.quotes else "",
        },
        ensure_ascii=False,
    )
    return f"Fiszka:\n{card_json}\n\nProśba lekarza:\n{request}"


class FlashcardAssistant:
    def __init__(
        self,
        llm: LLM,
        temperature: float = 0.2,
        max_completion_tokens: int = MAX_COMPLETION_TOKENS,
        disable_thinking: bool = True,
    ) -> None:
        self._llm = llm
        self._temperature = temperature
        self._max_completion_tokens = max_completion_tokens
        self._disable_thinking = disable_thinking
        self._edit_prompt = load_prompt("assistant_edit")

    def _ask[T: BaseModel](
        self, prompt: str, system_prompt: str, schema: type[T]
    ) -> T | str:
        try:
            content = self._llm.ask(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=self._temperature,
                max_completion_tokens=self._max_completion_tokens,
                disable_thinking=self._disable_thinking,
            )
        except CompletionError as error:
            logger.warning("Assistant: LLM call failed: {}", error)
            return FALLBACK_TEXT
        try:
            return schema.model_validate_json(extract_json_content(content))
        except ValidationError:
            logger.warning("Assistant: unparsable response ({} chars)", len(content))
            return UNPARSABLE_TEXT

    def reply(self, card: Flashcard, request: str) -> AssistantReply:
        """A proposed edit of a proposed or an accepted card (a new version)."""
        payload = self._ask(
            build_prompt(card, request), self._edit_prompt, _EditPayload
        )
        if isinstance(payload, str):
            return AssistantReply(payload)
        proposal = Proposal(
            card.id,
            before=card.description,
            after=payload.description.strip() or card.description,
            new_version=card.status == "accepted",
        )
        if proposal.changes_description:
            return AssistantReply(payload.message, proposal)
        return AssistantReply(payload.message)
