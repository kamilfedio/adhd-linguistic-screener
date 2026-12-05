import re
from dataclasses import dataclass

SENTENCE_END = re.compile(r'(?<=[.!?])\s+(?=[A-ZĄĆĘŁŃÓŚŹŻ"(\[])')
ABBREVIATION_END = re.compile(
    r"(?:^|[\s(\[])(?i:et al|e\.g|i\.e|fig|tab|dr|np|m\.in|itp|vs|ca|approx)\.$"
)


@dataclass(frozen=True)
class DocumentChunk:
    index: int
    text: str
    start_char: int


class DocumentChunker:
    """Packs whole sentences into chunks of at most `max_chars`; the last
    `overlap_sentences` sentences of a chunk open the next one."""

    def __init__(self, max_chars: int, overlap_sentences: int) -> None:
        self._max_chars = max_chars
        self._overlap = overlap_sentences

    def chunk(self, text: str) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        current: list[tuple[int, int]] = []
        for start, end in self._fit(text, self._sentences(text)):
            if current and end - current[0][0] > self._max_chars:
                chunks.append(self._make(len(chunks), text, current))
                current = current[-self._overlap :] if self._overlap else []
                while current and end - current[0][0] > self._max_chars:
                    current = current[1:]
            current.append((start, end))
        if current:
            chunks.append(self._make(len(chunks), text, current))
        return chunks

    def _fit(self, text: str, spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """Cut a span longer than the limit (a huge table, a sentence with no full
        stop) at its last line break or space, else hard."""
        fitted: list[tuple[int, int]] = []
        for start, end in spans:
            while end - start > self._max_chars:
                window = text[start : start + self._max_chars]
                cut = max(window.rfind("\n"), window.rfind(" "))
                if cut <= 0:
                    fitted.append((start, start + self._max_chars))
                    start += self._max_chars
                    continue
                fitted.append((start, start + cut))
                start += cut + 1
            if end > start:
                fitted.append((start, end))
        return fitted

    @staticmethod
    def _make(index: int, text: str, sentences: list[tuple[int, int]]) -> DocumentChunk:
        start, end = sentences[0][0], sentences[-1][1]
        return DocumentChunk(index, text[start:end], start)

    @staticmethod
    def _sentences(text: str) -> list[tuple[int, int]]:
        """Character ranges of the sentences; a heading stays with the line below it."""
        bounds = [(m.start(), m.end()) for m in SENTENCE_END.finditer(text)]
        bounds.append((len(text.rstrip()), len(text)))
        spans: list[tuple[int, int]] = []
        start = len(text) - len(text.lstrip())
        for end, resume in bounds:
            if end <= start:
                continue
            piece = text[start:end]
            heading_only = piece.lstrip().startswith("#") and "\n" not in piece.strip()
            if resume < len(text) and (heading_only or ABBREVIATION_END.search(piece)):
                continue
            spans.append((start, end))
            start = resume
        return spans
