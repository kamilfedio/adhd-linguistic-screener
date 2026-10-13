import json
from dataclasses import dataclass
from typing import Literal

from loguru import logger
from pydantic import BaseModel, Field, ValidationError, field_validator

from adhd_screener.clients.llm import CompletionError
from adhd_screener.pipelines.utils import (
    SupportsLLMAsk,
    extract_json_content,
    load_prompt,
)
from adhd_screener.ui.flashcards import Flashcard, Proposal, unique_flashcard_id

MANUAL_SECTION = "ręcznie"
DESCRIPTION_LIMIT = 240
MAX_COMPLETION_TOKENS = 8192

UNPARSABLE_TEXT = (
    "Model odpowiedział w nieoczekiwanym formacie, więc nie mogę przygotować "
    "propozycji. Spróbuj ponownie lub sformułuj prośbę inaczej."
)
FALLBACK_TEXT = (
    "Nie udało się teraz przygotować poprawki. Sprawdź, czy model działa, "
    "i spróbuj ponownie."
)
INVALID_CHANGE_NOTE = (
    "Nie udało się przygotować konkretnej zmiany fiszki, więc nic nie zostanie "
    "zmienione. Spróbuj sformułować prośbę dokładniej."
)


class _EditPayload(BaseModel):
    message: str
    description: str = ""


class _DetachedPayload(BaseModel):
    message: str
    action: Literal["add", "delete", "none"] = "none"
    id: str = ""
    measure: str = ""
    feature: str = ""
    description: str = ""
    ids: list[str] = Field(default_factory=list)

    @field_validator("ids", mode="before")
    @classmethod
    def _ids_as_list(cls, value: object) -> object:
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [
                item.get("id", "") if isinstance(item, dict) else item for item in value
            ]
        return value


@dataclass(frozen=True)
class AssistantReply:
    text: str
    proposal: Proposal | None = None


def build_prompt(card: Flashcard, request: str) -> str:
    card_json = json.dumps(
        {
            "measure": card.measure,
            "feature": card.feature,
            "direction": card.direction,
            "population": card.population,
            "description": card.description,
            "source_fragment": card.source_fragment,
        },
        ensure_ascii=False,
    )
    return f"Fiszka:\n{card_json}\n\nProśba lekarza:\n{request}"


def build_detached_prompt(cards: list[Flashcard], request: str) -> str:
    listing = json.dumps(
        [
            {"id": card.id, "description": card.description[:DESCRIPTION_LIMIT]}
            for card in cards
            if card.status == "staged"
        ],
        ensure_ascii=False,
    )
    return f"Oczekujące fiszki:\n{listing}\n\nWiadomość lekarza:\n{request}"


class FlashcardAssistant:
    def __init__(
        self,
        llm: SupportsLLMAsk,
        temperature: float = 0.2,
        max_completion_tokens: int = MAX_COMPLETION_TOKENS,
        disable_thinking: bool = True,
    ) -> None:
        self._llm = llm
        self._temperature = temperature
        self._max_completion_tokens = max_completion_tokens
        self._disable_thinking = disable_thinking
        self._edit_prompt = load_prompt("assistant_edit")
        self._detached_prompt = load_prompt("assistant_detached")

    def _ask[T: BaseModel](
        self, prompt: str, system_prompt: str, schema: type[T]
    ) -> T | str:
        """Parsed payload, or the text to show the doctor when the call failed."""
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
            logger.warning("Assistant: unparsable response: {!r}", content)
            return UNPARSABLE_TEXT

    def reply_detached(self, request: str, cards: list[Flashcard]) -> AssistantReply:
        """Chat with no flashcard selected: add a new one or delete staged ones."""
        payload = self._ask(
            build_detached_prompt(cards, request),
            self._detached_prompt,
            _DetachedPayload,
        )
        if isinstance(payload, str):
            return AssistantReply(payload)

        if payload.action == "add":
            description = payload.description.strip()
            if not description:
                return AssistantReply(f"{payload.message}\n\n{INVALID_CHANGE_NOTE}")
            card_id = unique_flashcard_id(payload.id or description[:40], cards)
            new_card = Flashcard(
                id=card_id,
                description=description,
                source_fragment=request.strip(),
                measure=payload.measure.strip(),
                feature=payload.feature.strip(),
                section=MANUAL_SECTION,
                origin="manual",
            )
            proposal = Proposal(card_id, before="", after="", new_flashcard=new_card)
            return AssistantReply(payload.message, proposal)
        if payload.action == "delete":
            wanted = {i.strip() for i in payload.ids if i.strip()} - {"none", "null"}
            if not wanted:
                return AssistantReply(payload.message)
            targets = [c for c in cards if c.id in wanted and c.status == "staged"]
            if not targets:
                return AssistantReply(f"{payload.message}\n\n{INVALID_CHANGE_NOTE}")
            proposal = Proposal(
                targets[0].id, before="", after="", delete_flashcards=targets
            )
            return AssistantReply(payload.message, proposal)
        return AssistantReply(payload.message)

    def reply(self, card: Flashcard, request: str) -> AssistantReply:
        payload = self._ask(
            build_prompt(card, request), self._edit_prompt, _EditPayload
        )
        if isinstance(payload, str):
            return AssistantReply(payload)
        proposal = Proposal(
            card.id,
            before=card.description,
            after=payload.description.strip() or card.description,
        )
        if proposal.has_changes:
            return AssistantReply(payload.message, proposal)
        return AssistantReply(payload.message)
