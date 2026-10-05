import json
import re
from typing import Protocol

import numpy as np

from adhd_screener.schemas import RuleSchema
from adhd_screener.services.document_cleaner import normalize_fragment_text

JSON_MARKDOWN_RE = re.compile(r"^\s*```(?:json)?\s*(?P<json>.*?)\s*```\s*$", re.DOTALL)
_MISSING_OPENING_BRACE_RE = re.compile(r'^\s*"[^"]+"\s*:')
_JSON_DECODER = json.JSONDecoder()

_NUMBERED_CITATION_RE = re.compile(
    r"\[\s*\d+(?:\s*[-–—,;]\s*\d+)*\s*\]",
)
_BARE_NUMBERED_CITATION_TAIL_RE = re.compile(
    r"(?:[.!?]|\))\s*\d+(?:\s*[-–—,]\s*\d+)+\s*$",
)
_AUTHOR_YEAR_CITATION_RE = re.compile(
    r"\b[A-Z][A-Za-z'’-]+(?:\s+et\s+al\.?)?,?\s*"
    r"(?:\(\s*)?(?:19|20)\d{2}\b",
)
_CURRENT_STUDY_CUE_RE = re.compile(
    r"(?i)\b(?:"
    r"we\s+(?:found|observed|demonstrated|showed)|"
    r"our\s+(?:results?|findings?|study)|"
    r"(?:this|the\s+present)\s+study"
    r")\b",
)


class SupportsLLMAsk(Protocol):
    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str: ...


class SupportsEmbed(Protocol):
    def embed(self, text: str | list[str], query: bool = False) -> np.ndarray: ...


def extract_json_content(content: str) -> str:
    match = JSON_MARKDOWN_RE.match(content)
    text = match.group("json").strip() if match is not None else content.strip()
    if not text:
        return text

    try:
        json.loads(text)
        return text
    except json.JSONDecodeError:
        pass

    if not text.startswith(("{", "[")) and _MISSING_OPENING_BRACE_RE.match(text):
        candidate = "{" + text
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    for start, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            _payload, end = _JSON_DECODER.raw_decode(text, start)
        except json.JSONDecodeError:
            continue
        return text[start:end].strip()

    return text


def _normalize_fragment_match_text(text: str) -> str:
    normalized = normalize_fragment_text(text).casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized)
    return normalize_fragment_text(normalized)


def source_fragment_matches(source_fragment: str, chunk_text: str) -> bool:
    source = normalize_fragment_text(source_fragment)
    chunk = normalize_fragment_text(chunk_text)
    if source in chunk:
        return True

    source_for_matching = _normalize_fragment_match_text(source_fragment)
    chunk_for_matching = _normalize_fragment_match_text(chunk_text)
    return source_for_matching in chunk_for_matching


def is_literature_review_attribution(source_fragment: str) -> bool:
    text = normalize_fragment_text(source_fragment).strip()
    if not text:
        return False

    has_citation = bool(
        _NUMBERED_CITATION_RE.search(text)
        or _BARE_NUMBERED_CITATION_TAIL_RE.search(text)
        or _AUTHOR_YEAR_CITATION_RE.search(text)
    )
    if not has_citation:
        return False

    return _CURRENT_STUDY_CUE_RE.search(text) is None


def canonical_rule_name(name: str) -> str:
    return name.strip().casefold()


def merge_rules_by_canonical_name(rules: list[RuleSchema]) -> list[RuleSchema]:
    kept: dict[str, RuleSchema] = {}
    order: list[str] = []
    for rule in rules:
        key = canonical_rule_name(rule.name)
        if key in kept:
            continue
        kept[key] = rule
        order.append(key)
    return [kept[key] for key in order]


def build_rule_texts(rules: list[RuleSchema]) -> list[str]:
    return [
        f"{canonical_rule_name(rule.name)}: {rule.description.strip().casefold()}"
        for rule in rules
    ]
