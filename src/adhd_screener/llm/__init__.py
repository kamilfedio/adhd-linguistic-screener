import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Protocol

PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"  # not the working dir
JSON_MARKDOWN_RE = re.compile(r"^\s*```(?:json)?\s*(?P<json>.*?)\s*```\s*$", re.DOTALL)
_MISSING_OPENING_BRACE_RE = re.compile(r'^\s*"[^"]+"\s*:')
_JSON_DECODER = json.JSONDecoder()


class CompletionError(Exception):
    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class LLM(Protocol):
    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str: ...


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text()


def prompt_hash(pattern: str, prompts_dir: Path | None = None) -> str:
    """sha256 over the names and contents of the prompt files matching `pattern`."""
    digest = hashlib.sha256()
    for path in sorted((prompts_dir or PROMPTS_DIR).glob(pattern)):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def extract_json_content(content: str) -> str:
    match = JSON_MARKDOWN_RE.match(content)
    text = match.group("json").strip() if match is not None else content.strip()
    if not text:
        return text

    try:
        json.loads(text)
        return text
    except ValueError:  # JSONDecodeError, or an integer of over 4300 digits
        pass

    if not text.startswith(("{", "[")) and _MISSING_OPENING_BRACE_RE.match(text):
        candidate = "{" + text
        try:
            json.loads(candidate)
            return candidate
        except ValueError:  # JSONDecodeError, or an integer of over 4300 digits
            pass

    for start, char in enumerate(text):
        if char not in "{[":
            continue
        try:
            _payload, end = _JSON_DECODER.raw_decode(text, start)
        except ValueError:  # JSONDecodeError, or an integer of over 4300 digits
            continue
        return text[start:end].strip()

    return text


def squash_with_index(text: str) -> tuple[str, list[int]]:
    """Casefolded letters and digits of `text` (NFC) and, for each, its position in
    the original `text`. A base letter and its combining marks are composed
    together, so NFD and NFC text squash alike."""
    chars: list[str] = []
    index: list[int] = []
    position = 0
    while position < len(text):
        end = position + 1
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        for c in unicodedata.normalize("NFC", text[position:end]).casefold():
            if c.isalnum():
                chars.append(c)
                index.append(position)
        position = end
    return "".join(chars), index


def quote_span(quote: str, text: str) -> tuple[int, int] | None:
    """Where `quote` sits in `text`, ignoring case, spacing and punctuation: the
    span from its first to its last letter or digit, or None."""
    needle, _ = squash_with_index(quote)
    if not needle:
        return None
    squashed, index = squash_with_index(text)
    at = squashed.find(needle)
    if at < 0:
        return None
    end = index[at + len(needle) - 1] + 1
    while end < len(text) and unicodedata.combining(text[end]):
        end += 1
    return index[at], end


def quote_position(quote: str, text: str) -> int | None:
    span = quote_span(quote, text)
    return None if span is None else span[0]


__all__ = [
    "LLM",
    "PROMPTS_DIR",
    "CompletionError",
    "extract_json_content",
    "load_prompt",
    "prompt_hash",
    "quote_position",
    "quote_span",
    "squash_with_index",
]
