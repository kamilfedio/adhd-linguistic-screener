import re
from dataclasses import dataclass
from enum import Enum


@dataclass(frozen=True)
class DocumentChunk:
    index: int
    text: str
    start_char: int
    end_char: int
    sentence_count: int
    section: str | None = None


class _LineKind(Enum):
    BLANK = "blank"
    SEPARATOR = "separator"
    HEADING = "heading"
    TABLE = "table"
    ITEM = "item"
    TEXT = "text"


@dataclass(frozen=True)
class _Line:
    kind: _LineKind
    start: int
    end: int
    content: str
    indented: bool


@dataclass(frozen=True)
class _TextUnit:
    text: str
    start: int
    end: int
    section: str | None


_ABBREVIATIONS = frozenset(
    {
        "a.m",
        "al",
        "ang",
        "approx",
        "art",
        "cf",
        "ch",
        "dr",
        "ds",
        "e.g",
        "e.u",
        "eq",
        "eqs",
        "et al",
        "etc",
        "fig",
        "figs",
        "godz",
        "i.e",
        "incl",
        "itd",
        "itp",
        "jr",
        "jw",
        "lek",
        "m.in",
        "mgr",
        "min",
        "mo",
        "mr",
        "mrs",
        "ms",
        "no",
        "nos",
        "np",
        "nt",
        "ok",
        "p",
        "p.m",
        "pkt",
        "pp",
        "prof",
        "pt",
        "r",
        "red",
        "ref",
        "refs",
        "rys",
        "sec",
        "sr",
        "st",
        "str",
        "suppl",
        "tab",
        "tj",
        "tyg",
        "tzn",
        "tzw",
        "u.k",
        "u.s",
        "ul",
        "vs",
        "wg",
        "wks",
        "ww",
        "wyd",
        "zob",
    }
)
_NON_TERMINAL_ABBREVIATIONS = frozenset(
    {
        "approx",
        "cf",
        "doc",
        "dr",
        "hab",
        "inż",
        "lek",
        "mgr",
        "mr",
        "mrs",
        "ms",
        "płk",
        "prof",
        "st",
        "św",
    }
)
_CLOSING_CHARS = frozenset({'"', "'", ")", "]", "}", "”", "’"})
_OPENING_CHARS = "([\"'„“"
_SENTENCE_PUNCTUATION = ".!?…"
_TOKEN_LOOKBACK_CHARS = 40

_HEADING_MAX_CHARS = 80
_WRAPPED_LINE_MIN_CHARS = 60
_LIST_BLOCK_MAX_CHARS = 600

_LIST_ITEM_PATTERN = re.compile(
    r"^\s*(?:[-*•–▪→]|\(?\d{1,2}[.)]|\(?[a-zA-Z][.)]"
    r"|\(?(?:i{1,3}|iv|vi{0,3}|ix|x)[.)])\s+"
)
_NUMBERED_HEADING_PATTERN = re.compile(r"^\d{1,2}(?:\.\d)*\.?\s+[A-ZĄĆĘŁŃÓŚŹŻ]")
_SEPARATOR_PATTERN = re.compile(r"^(?:[-*_=]\s*){3,}$")
_TERMINAL_PATTERN = re.compile(r"[.!?…][\"')\]”’]*$")
_INLINE_MARKER_PATTERN = re.compile(
    r"(?<![\w(])(\(?)(\d{1,2}|[a-zA-Z]|i{1,3}|iv|vi{0,3}|ix|x)([.)])(?=\s)"
)
_ENUMERATION_CONJUNCTION_PATTERN = re.compile(r"\b(?:and|or|i|oraz)$", re.IGNORECASE)
_ROMAN_VALUES = {
    "i": 1,
    "ii": 2,
    "iii": 3,
    "iv": 4,
    "v": 5,
    "vi": 6,
    "vii": 7,
    "viii": 8,
    "ix": 9,
    "x": 10,
}


class DocumentChunker:
    def __init__(self, max_chars: int = 8000, overlap_sentences: int = 3) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be greater than 0")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be greater than or equal to 0")

        self._max_chars = max_chars
        self._overlap_sentences = overlap_sentences

    def chunk(self, text: str) -> list[DocumentChunk]:
        units = self._split_units(text)
        chunks: list[DocumentChunk] = []
        current: list[_TextUnit] = []

        for unit in units:
            if current and unit.end - current[0].start > self._max_chars:
                chunks.append(make_chunk(len(chunks), text, current))
                current = (
                    current[-self._overlap_sentences :]
                    if self._overlap_sentences
                    else []
                )
                while current and unit.end - current[0].start > self._max_chars:
                    current = current[1:]

            current.append(unit)

        if current:
            chunks.append(make_chunk(len(chunks), text, current))

        return chunks

    def _split_sentences(self, text: str) -> list[tuple[str, int, int]]:
        return [(unit.text, unit.start, unit.end) for unit in self._split_units(text)]

    def _split_units(self, text: str) -> list[_TextUnit]:
        lines = classify_lines(text)
        units: list[_TextUnit] = []
        section: str | None = None

        index = 0
        while index < len(lines):
            line = lines[index]

            if line.kind in (_LineKind.BLANK, _LineKind.SEPARATOR):
                index += 1
                continue

            if line.kind is _LineKind.HEADING:
                section = line.content.lstrip("#").strip() or section
                units.append(make_unit(text, line.start, line.end, section))
                index += 1
                continue

            if line.kind is _LineKind.TABLE:
                units.append(make_unit(text, line.start, line.end, section))
                index += 1
                continue

            if line.kind is _LineKind.ITEM:
                index = self._emit_list_block(text, lines, index, None, section, units)
                continue

            last = index
            while (
                is_wrapped_line(lines[last].content)
                and last + 1 < len(lines)
                and lines[last + 1].kind is _LineKind.TEXT
            ):
                last += 1

            spans = self._split_paragraph(text, line.start, lines[last].end)
            intro_start: int | None = None
            if (
                spans
                and lines[last].content.endswith(":")
                and last + 1 < len(lines)
                and lines[last + 1].kind is _LineKind.ITEM
            ):
                intro_start = spans.pop()[0]

            units.extend(make_unit(text, start, end, section) for start, end in spans)

            if intro_start is None:
                index = last + 1
            else:
                index = self._emit_list_block(
                    text, lines, last + 1, intro_start, section, units
                )

        return units

    def _emit_list_block(
        self,
        text: str,
        lines: list[_Line],
        first_item: int,
        intro_start: int | None,
        section: str | None,
        units: list[_TextUnit],
    ) -> int:
        items: list[tuple[int, int]] = []
        index = first_item
        while index < len(lines):
            line = lines[index]
            if line.kind is _LineKind.ITEM:
                items.append((line.start, line.end))
            elif line.kind is _LineKind.TEXT and items and line.indented:
                items[-1] = (items[-1][0], line.end)
            else:
                break
            index += 1

        block_start = items[0][0] if intro_start is None else intro_start
        block_end = items[-1][1]

        if len(items) == 1 and intro_start is None:
            for start, end in self._split_paragraph(text, block_start, block_end):
                units.append(make_unit(text, start, end, section))
            return index

        if block_end - block_start <= _LIST_BLOCK_MAX_CHARS:
            units.append(make_unit(text, block_start, block_end, section))
            return index

        if intro_start is not None:
            units.append(make_unit(text, intro_start, items[0][0], section))
        for start, end in items:
            if end - start <= _LIST_BLOCK_MAX_CHARS:
                units.append(make_unit(text, start, end, section))
            else:
                for span_start, span_end in self._split_paragraph(text, start, end):
                    units.append(make_unit(text, span_start, span_end, section))
        return index

    def _split_paragraph(
        self, text: str, start: int, end: int
    ) -> list[tuple[int, int]]:
        spans: list[tuple[int, int]] = []
        sentence_start = next_non_whitespace(text, start, end)
        if sentence_start is None:
            return spans

        protected = find_protected_ranges(text, sentence_start, end)
        index = sentence_start
        while index < end:
            if (
                text[index] in _SENTENCE_PUNCTUATION
                and not any(low <= index < high for low, high in protected)
                and self._is_sentence_boundary(text, index, sentence_start, end)
            ):
                sentence_end = consume_sentence_end(text, index + 1, end)
                spans.append((sentence_start, sentence_end))

                next_start = next_non_whitespace(text, sentence_end, end)
                if next_start is None:
                    return spans

                sentence_start = next_start
                index = sentence_start
                continue

            index += 1

        spans.append((sentence_start, len(text[:end].rstrip())))
        return spans

    def _is_sentence_boundary(
        self,
        text: str,
        punctuation_index: int,
        start: int = 0,
        end: int | None = None,
    ) -> bool:
        end = len(text) if end is None else end
        next_index = consume_sentence_end(text, punctuation_index + 1, end)
        if next_index < end and not text[next_index].isspace():
            return False

        next_non_whitespace_ = next_non_whitespace(text, next_index, end)
        if next_non_whitespace_ is None:
            return True
        next_char = text[next_non_whitespace_]

        punctuation = text[punctuation_index]
        if punctuation == "…" or (
            punctuation_index >= 2
            and text[punctuation_index - 2 : punctuation_index + 1] == "..."
        ):
            return not next_char.islower()
        if punctuation != ".":
            return True

        window = text[
            max(start, punctuation_index - _TOKEN_LOOKBACK_CHARS) : punctuation_index
        ]
        match = re.search(r"(\S+)$", window)
        word = match.group(1).lstrip(_OPENING_CHARS) if match else ""
        lowered = word.lower()

        if lowered in _NON_TERMINAL_ABBREVIATIONS:
            return False
        if (
            len(word) <= 2
            and word.isdigit()
            and not text[start : punctuation_index - len(word)].strip()
        ):
            return False
        if lowered in _ABBREVIATIONS and word != "no":
            return next_char.isupper()

        return not re.fullmatch(r"[A-ZĄĆĘŁŃÓŚŹŻ]", word)


def classify_lines(text: str) -> list[_Line]:
    raw_lines: list[tuple[int, int, str]] = []
    position = 0
    for raw in text.split("\n"):
        raw_lines.append((position, position + len(raw), raw.strip()))
        position += len(raw) + 1

    def has_marker(index: int) -> bool:
        return 0 <= index < len(raw_lines) and bool(
            _LIST_ITEM_PATTERN.match(raw_lines[index][2])
        )

    lines: list[_Line] = []
    for index, (start, end, content) in enumerate(raw_lines):
        if not content:
            kind = _LineKind.BLANK
        elif _SEPARATOR_PATTERN.match(content):
            kind = _LineKind.SEPARATOR
        elif content.startswith("#") or is_numbered_heading(
            content, has_marker(index - 1) or has_marker(index + 1)
        ):
            kind = _LineKind.HEADING
        elif content.startswith("|"):
            kind = _LineKind.TABLE
        elif _LIST_ITEM_PATTERN.match(content):
            kind = _LineKind.ITEM
        else:
            kind = _LineKind.TEXT

        raw = text[start:end]
        indented = raw[:1].isspace()
        start += len(raw) - len(raw.lstrip())
        end = start + len(content)
        lines.append(_Line(kind, start, end, content, indented))

    return lines


def is_numbered_heading(content: str, next_to_list_item: bool) -> bool:
    return (
        not next_to_list_item
        and len(content) <= _HEADING_MAX_CHARS
        and bool(_NUMBERED_HEADING_PATTERN.match(content))
        and not re.search(r"[.!?:;,]$", content)
    )


def is_wrapped_line(content: str) -> bool:
    if content.endswith(":"):
        return False
    return (
        bool(_TERMINAL_PATTERN.search(content))
        or len(content) >= _WRAPPED_LINE_MIN_CHARS
    )


def find_protected_ranges(text: str, start: int, end: int) -> list[tuple[int, int]]:
    paragraph = text[start:end]
    ranges: list[tuple[int, int]] = []
    chains: list[tuple[str, str, int, int, int, int]] = []

    for match in _INLINE_MARKER_PATTERN.finditer(paragraph):
        before = paragraph[: match.start()].rstrip()
        if (
            before
            and before[-1] not in ":;,"
            and not _ENUMERATION_CONJUNCTION_PATTERN.search(before)
        ):
            continue

        opener, label, closer = match.groups()
        marker_start = start + match.start()
        marker_end = start + match.end()
        if closer == "." and (not before or before.endswith(":")):
            ranges.append((marker_end - 1, marker_end))

        style = f"{opener}{closer}"
        interpretations = marker_values(label)
        extended = False
        for chain_index in range(len(chains) - 1, -1, -1):
            kind, chain_style, last_value, first, _, count = chains[chain_index]
            if chain_style == style and (kind, last_value + 1) in interpretations:
                chains[chain_index] = (
                    kind,
                    style,
                    last_value + 1,
                    first,
                    marker_end,
                    count + 1,
                )
                extended = True
                break

        if not extended:
            for kind, value in interpretations:
                if value == 1:
                    chains.append((kind, style, value, marker_start, marker_end, 1))

    ranges.extend((first, last) for _, _, _, first, last, count in chains if count >= 2)
    return ranges


def marker_values(label: str) -> set[tuple[str, int]]:
    if label.isdigit():
        return {("number", int(label))}

    values: set[tuple[str, int]] = set()
    if len(label) == 1:
        kind = "upper" if label.isupper() else "lower"
        values.add((kind, ord(label.lower()) - ord("a") + 1))
    if label in _ROMAN_VALUES:
        values.add(("roman", _ROMAN_VALUES[label]))
    return values


def consume_sentence_end(text: str, index: int, end: int | None = None) -> int:
    end = len(text) if end is None else end
    while index < end and text[index] in _CLOSING_CHARS:
        index += 1
    return index


def next_non_whitespace(text: str, start: int, end: int | None = None) -> int | None:
    for index in range(start, len(text) if end is None else end):
        if not text[index].isspace():
            return index
    return None


def normalize_sentence(sentence: str) -> str:
    return re.sub(r"\s+", " ", sentence).strip()


def make_unit(text: str, start: int, end: int, section: str | None) -> _TextUnit:
    # Trim the span to its first and last non-whitespace character.
    end = start + len(text[start:end].rstrip())
    start = end - len(text[start:end].lstrip())
    return _TextUnit(normalize_sentence(text[start:end]), start, end, section)


def make_chunk(index: int, text: str, units: list[_TextUnit]) -> DocumentChunk:
    return DocumentChunk(
        index=index,
        text=text[units[0].start : units[-1].end],
        start_char=units[0].start,
        end_char=units[-1].end,
        sentence_count=len(units),
        section=units[0].section,
    )
