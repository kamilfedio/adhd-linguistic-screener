import json
from dataclasses import dataclass
from typing import Literal

from loguru import logger
from pydantic import BaseModel, Field, ValidationError, field_validator

from adhd_screener.clients.llm import CompletionError
from adhd_screener.pipelines.utils import SupportsLLMAsk, extract_json_content
from adhd_screener.ui.rules import Proposal, StudioRule, unique_rule_id

SYSTEM_PROMPT = """\
Jesteś asystentem, który pomaga psychiatrze doprecyzować regułę językową \
wykrywającą korelaty ADHD w transkrypcji rozmowy.
Dostajesz regułę (opis, fragment źródła, ponumerowane przykłady) i prośbę o zmianę.
Zasady:
- Opieraj się wyłącznie na podanym fragmencie źródła. Nie dodawaj wiedzy spoza niego.
- Odpowiadaj po polsku.
- Niczego nie zmieniasz sam. Twoja odpowiedź to PROPOZYCJA, którą lekarz zatwierdza \
przyciskiem. W "message" pisz "Proponuję…", nigdy "Zmieniłem" ani "Usunąłem".
- "description": pełny nowy opis reguły albo pusty tekst, gdy opis ma zostać bez \
zmian. Gdy lekarz prosi o dodanie czegoś "jako dodatek", zachowaj dotychczasowy \
opis w całości i dopisz nowe zdanie na końcu.
- "add_positive_examples" / "add_negative_examples": listy zwykłych tekstów (same \
wypowiedzi, bez numerów i obiektów), np. ["Nie wiem… może jutro."]. Przykład \
negatywny (graniczny) NIE spełnia reguły, ale jest do niej podobny.
- "remove_positive_indices" / "remove_negative_indices": numery istniejących \
przykładów do usunięcia, dokładnie takie, jak w danych (np. [2]). Gdy lekarz prosi \
o usunięcie "najdłuższego", wybierz przykład o największej liczbie znaków. Gdy prosi \
o usunięcie wszystkich, podaj wszystkie numery.
- Jeśli prośba nie wymaga żadnej zmiany reguły, zostaw wszystkie listy puste.
Zwróć wyłącznie JSON:
{"message": "<krótka odpowiedź dla lekarza>", "description": "<opis lub pusty \
tekst>", "add_positive_examples": [], "add_negative_examples": [], \
"remove_positive_indices": [], "remove_negative_indices": []}
"""

DETACHED_PROMPT = """\
Jesteś asystentem, który pomaga psychiatrze zarządzać listą reguł językowych \
wykrywających korelaty ADHD w transkrypcji rozmowy.
Dostajesz listę oczekujących reguł (id i opis) oraz wiadomość lekarza. Zasady:
- Odpowiadaj po polsku. Niczego nie zmieniasz sam. Twoja odpowiedź to PROPOZYCJA, \
którą lekarz zatwierdza przyciskiem. W "message" pisz "Proponuję…".
- "action": "add", gdy lekarz opisuje nową regułę. Wtedy wypełnij "id" (krótka nazwa \
małymi literami z myślnikami, np. "unikanie-szczegolow"), "description" (opis reguły \
oparty wyłącznie na wiadomości lekarza, bez wiedzy spoza niej), \
"positive_examples" i "negative_examples" (listy zwykłych tekstów, same wypowiedzi; \
przykład negatywny NIE spełnia reguły, ale jest do niej podobny). Przykłady podawaj \
tylko, gdy lekarz o nie prosi lub je podał.
- "action": "delete", gdy lekarz prosi o usunięcie jednej lub wielu reguł. Wtedy w \
"rule_ids" podaj dokładnie id z listy (np. ["a", "b"]). Przy "usuń wszystkie" podaj \
id wszystkich reguł z listy. Dopasuj reguły do opisu lekarza po ich opisach. Gdy \
naprawdę nie da się wskazać reguły, użyj "none" i dopytaj, a nie wymyślaj id.
- "action": "none", gdy wiadomość nie wymaga zmiany listy reguł.
Zwróć wyłącznie JSON:
{"message": "<krótka odpowiedź>", "action": "add|delete|none", "id": "", \
"description": "", "positive_examples": [], "negative_examples": [], "rule_ids": []}
"""

MANUAL_SECTION = "ręcznie"
DESCRIPTION_LIMIT = 240
MAX_COMPLETION_TOKENS = 8192

UNPARSABLE_TEXT = (
    "Model odpowiedział w nieoczekiwanym formacie, więc nie mogę przygotować "
    "propozycji. Spróbuj ponownie lub sformułuj prośbę inaczej."
)
FALLBACK_TEXT = (
    "Nie udało się teraz przygotować poprawki. Sprawdź, czy lokalny model działa, "
    "i spróbuj ponownie."
)
INVALID_CHANGE_NOTE = (
    "Nie udało się przygotować konkretnej zmiany reguły, więc nic nie zostanie "
    "zmienione. Spróbuj sformułować prośbę dokładniej."
)


class _TolerantPayload(BaseModel):
    @field_validator(
        "add_positive_examples",
        "add_negative_examples",
        "positive_examples",
        "negative_examples",
        mode="before",
        check_fields=False,
    )
    @classmethod
    def _examples_as_text(cls, value: object) -> object:
        """Models sometimes echo the numbered input format: {"index": 2, "text": …}."""
        if not isinstance(value, list):
            return value
        return [
            item.get("text", "") if isinstance(item, dict) else item for item in value
        ]


class _AssistantPayload(_TolerantPayload):
    message: str
    description: str = ""
    add_positive_examples: list[str] = Field(default_factory=list)
    add_negative_examples: list[str] = Field(default_factory=list)
    remove_positive_indices: list[int] = Field(default_factory=list)
    remove_negative_indices: list[int] = Field(default_factory=list)

    @field_validator(
        "remove_positive_indices", "remove_negative_indices", mode="before"
    )
    @classmethod
    def _indices_as_int(cls, value: object) -> object:
        if not isinstance(value, list):
            return value
        return [item.get("index") if isinstance(item, dict) else item for item in value]


class _DetachedPayload(_TolerantPayload):
    message: str
    action: Literal["add", "delete", "none"] = "none"
    id: str = ""
    description: str = ""
    positive_examples: list[str] = Field(default_factory=list)
    negative_examples: list[str] = Field(default_factory=list)
    rule_ids: list[str] = Field(default_factory=list)

    @field_validator("rule_ids", mode="before")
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


def _numbered(examples: list[str]) -> list[dict[str, object]]:
    return [{"index": i, "text": text} for i, text in enumerate(examples, start=1)]


def build_prompt(rule: StudioRule, request: str) -> str:
    rule_json = json.dumps(
        {
            "name": rule.id,
            "description": rule.description,
            "source_fragment": rule.source_fragment,
            "positive_examples": _numbered(rule.positives),
            "negative_examples": _numbered(rule.negatives),
        },
        ensure_ascii=False,
    )
    return f"Reguła:\n{rule_json}\n\nProśba lekarza:\n{request}"


def build_detached_prompt(rules: list[StudioRule], request: str) -> str:
    listing = json.dumps(
        [
            {"id": rule.id, "description": rule.description[:DESCRIPTION_LIMIT]}
            for rule in rules
            if rule.status == "staged"
        ],
        ensure_ascii=False,
    )
    return f"Oczekujące reguły:\n{listing}\n\nWiadomość lekarza:\n{request}"


def _pick(examples: list[str], indices: list[int]) -> tuple[list[str], int]:
    """Resolve 1-based indices to example texts; also count the invalid ones."""
    valid = sorted({i for i in indices if 1 <= i <= len(examples)})
    return [examples[i - 1] for i in valid], len(set(indices)) - len(valid)


def _clean(items: list[str]) -> list[str]:
    return [item.strip() for item in items if item.strip()]


class RuleAssistant:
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

    def _ask(self, prompt: str, system_prompt: str) -> str | None:
        try:
            return self._llm.ask(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=self._temperature,
                max_completion_tokens=self._max_completion_tokens,
                disable_thinking=self._disable_thinking,
            )
        except CompletionError as error:
            logger.warning("RuleAssistant: LLM call failed: {}", error)
            return None

    def reply_detached(self, request: str, rules: list[StudioRule]) -> AssistantReply:
        """Chat with no rule selected: add a new rule or delete a staged one."""
        content = self._ask(build_detached_prompt(rules, request), DETACHED_PROMPT)
        if content is None:
            return AssistantReply(FALLBACK_TEXT)
        try:
            payload = _DetachedPayload.model_validate_json(
                extract_json_content(content)
            )
        except ValidationError:
            logger.warning("RuleAssistant: unparsable response: {!r}", content)
            return AssistantReply(UNPARSABLE_TEXT)

        if payload.action == "add":
            description = payload.description.strip()
            if not description:
                return AssistantReply(f"{payload.message}\n\n{INVALID_CHANGE_NOTE}")
            rule_id = unique_rule_id(payload.id or description[:40], rules)
            new_rule = StudioRule(
                id=rule_id,
                description=description,
                source_fragment=request.strip(),
                positives=_clean(payload.positive_examples),
                negatives=_clean(payload.negative_examples),
                section=MANUAL_SECTION,
                origin="manual",
            )
            proposal = Proposal(rule_id=rule_id, before="", after="", new_rule=new_rule)
            return AssistantReply(payload.message, proposal)
        if payload.action == "delete":
            wanted = {i.strip() for i in payload.rule_ids if i.strip()}
            wanted -= {"none", "null"}
            if not wanted:
                # Nothing specific named: the message is a clarifying question.
                return AssistantReply(payload.message)
            targets = [r for r in rules if r.id in wanted and r.status == "staged"]
            if not targets:
                logger.warning("RuleAssistant: unknown rule_ids {!r}", payload.rule_ids)
                return AssistantReply(f"{payload.message}\n\n{INVALID_CHANGE_NOTE}")
            proposal = Proposal(
                rule_id=targets[0].id,
                before="",
                after="",
                delete_rules=targets,
            )
            return AssistantReply(payload.message, proposal)
        return AssistantReply(payload.message)

    def reply(self, rule: StudioRule, request: str) -> AssistantReply:
        content = self._ask(build_prompt(rule, request), SYSTEM_PROMPT)
        if content is None:
            return AssistantReply(FALLBACK_TEXT)
        try:
            payload = _AssistantPayload.model_validate_json(
                extract_json_content(content)
            )
        except ValidationError:
            logger.warning("RuleAssistant: unparsable response: {!r}", content)
            return AssistantReply(UNPARSABLE_TEXT)

        remove_pos, _ = _pick(rule.positives, payload.remove_positive_indices)
        remove_neg, _ = _pick(rule.negatives, payload.remove_negative_indices)
        proposal = Proposal(
            rule_id=rule.id,
            before=rule.description,
            after=payload.description.strip() or rule.description,
            add_positives=_clean(payload.add_positive_examples),
            add_negatives=_clean(payload.add_negative_examples),
            remove_positives=remove_pos,
            remove_negatives=remove_neg,
        )
        if proposal.has_changes:
            return AssistantReply(payload.message, proposal)

        requested_change = bool(
            payload.description.strip()
            or payload.add_positive_examples
            or payload.add_negative_examples
            or payload.remove_positive_indices
            or payload.remove_negative_indices
        )
        if requested_change:
            logger.warning("RuleAssistant: proposal had no effective change")
            return AssistantReply(f"{payload.message}\n\n{INVALID_CHANGE_NOTE}")
        return AssistantReply(payload.message)
