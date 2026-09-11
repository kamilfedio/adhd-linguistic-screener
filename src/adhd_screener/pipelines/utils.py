import re
import unicodedata
from typing import Protocol

import numpy as np

from adhd_screener.schemas import RuleSchema

JSON_MARKDOWN_RE = re.compile(r"^\s*```(?:json)?\s*(?P<json>.*?)\s*```\s*$", re.DOTALL)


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
    if match is None:
        return content.strip()
    return match.group("json").strip()


def _normalize_fragment_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def _normalize_fragment_match_text(text: str) -> str:
    normalized = _normalize_fragment_text(text).casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized)
    return _normalize_fragment_text(normalized)


def source_fragment_matches(source_fragment: str, chunk_text: str) -> bool:
    source = _normalize_fragment_text(source_fragment)
    chunk = _normalize_fragment_text(chunk_text)
    if source in chunk:
        return True

    source_for_matching = _normalize_fragment_match_text(source_fragment)
    chunk_for_matching = _normalize_fragment_match_text(chunk_text)
    return source_for_matching in chunk_for_matching


def build_rule_texts(rules: list[RuleSchema]) -> list[str]:
    return [
        f"{rule.name.strip().casefold()}: {rule.description.strip().casefold()}"
        for rule in rules
    ]
