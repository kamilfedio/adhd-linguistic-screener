import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from adhd_screener.schemas import Metric, Statement
from adhd_screener.services.document_cleaner import normalize_fragment_text

PROMPTS_DIR = Path("./prompts")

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
    r"our\s+(?:results?|findings?|study|data)|"
    r"(?:this|the\s+present|the\s+current)\s+study"
    r")\b",
)
_HEDGE_RE = re.compile(r"\b(suggests?|may|might|could|possibly|perhaps)\b", re.I)
_REVIEW_RE = re.compile(
    r"\b(systematic|scoping|integrative) review\b|\bmeta-analy[sz]is\b|\bPRISMA\b",
    re.I,
)
_HEADING_RE = re.compile(r"^#+\s*(.+)$", re.MULTILINE)
_ZONE_PATTERNS = [
    ("results", r"\b(results?|findings|wyniki)\b"),
    (
        "discussion",
        r"\b(discussion|conclusions?|summary|dyskusja|wnioski|podsumowanie)\b",
    ),
    (
        "methods",
        r"\b(methods?|materials|participants|procedure|sample|design|apparatus"
        r"|measures|statistical analysis|metody)\b",
    ),
    ("introduction", r"\b(introduction|background|wst[eę]p)\b"),
    ("abstract", r"\b(abstract|streszczenie)\b"),
]
_FINDINGS = {
    "total_symptoms": {
        "more": "Miara była dodatnio skorelowana z nasileniem objawów ADHD.",
        "less": "Miara była ujemnie skorelowana z nasileniem objawów ADHD.",
    },
    "clinical_group": {
        "more": "Wartość była wyższa w grupie z ADHD niż w grupie kontrolnej.",
        "less": "Wartość była niższa w grupie z ADHD niż w grupie kontrolnej.",
    },
}

Zones = list[tuple[int, str]]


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


class SupportsLoad(Protocol):
    def load(self, path: Path) -> str: ...


def load_prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.txt").read_text()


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


def norm_metric_name(name: str) -> str:
    """'Filled-Pauses' and 'filled_pause' become the same key."""
    words = name.casefold().replace("_", " ").replace("-", " ").split()
    return " ".join(word.removesuffix("s") for word in words)


def merge_glossary(
    glossary: dict[str, Metric], alias_to_id: dict[str, str], metrics: list[Metric]
) -> None:
    """Add metrics found in one chunk. Known names are mapped to the known id."""
    for metric in metrics:
        metric_id = alias_to_id.get(norm_metric_name(metric.id), metric.id)
        names = {norm_metric_name(n) for n in [metric.id, *metric.aliases]}
        names = {n for n in names if alias_to_id.get(n, metric_id) == metric_id}
        if metric_id in glossary:
            known = glossary[metric_id]
            known.aliases = sorted(set(known.aliases) | names)
        else:
            glossary[metric_id] = metric.model_copy(
                update={"id": metric_id, "aliases": sorted(names)}
            )
        for name in names:
            alias_to_id[name] = metric_id


def squash_with_index(text: str) -> tuple[str, list[int]]:
    chars: list[str] = []
    index: list[int] = []
    for position, char in enumerate(text):
        for c in char.casefold():
            if c.isalnum():
                chars.append(c)
                index.append(position)
    return "".join(chars), index


def quote_position(quote: str, text: str) -> int | None:
    needle, _ = squash_with_index(quote)
    if not needle:
        return None
    squashed, index = squash_with_index(text)
    at = squashed.find(needle)
    return index[at] if at >= 0 else None


def section_zones(text: str) -> Zones:
    zones: Zones = []
    for heading in _HEADING_RE.finditer(text):
        zone = next(
            (z for z, p in _ZONE_PATTERNS if re.search(p, heading.group(1), re.I)),
            None,
        )
        if zone is not None:
            zones.append((heading.start(), zone))
    return zones


def zone_at(zones: Zones, position: int) -> str:
    return next((z for p, z in reversed(zones) if p <= position), "front")


def is_review(text: str) -> bool:
    return bool(_REVIEW_RE.search(text[:2500]))


def is_hedged(quote: str) -> bool:
    return bool(_HEDGE_RE.search(quote))


def is_own_result(statement: Statement) -> bool:
    """Results and abstract count; front matter and discussion need an own-study cue."""
    if statement.zone in ("results", "abstract"):
        return True
    if statement.zone in ("front", "discussion"):
        return bool(_CURRENT_STUDY_CUE_RE.search(statement.quote))
    return False


def majority[T](values: Sequence[T]) -> T:
    """Most common value; a tie goes to the one seen first."""
    return max(dict.fromkeys(values), key=values.count)


def describe(metric: Metric, scope: str, direction: str) -> str:
    return f"Mierzono {metric.what_pl}. {_FINDINGS[scope][direction]}"
