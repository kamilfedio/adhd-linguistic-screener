import re
from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentChunk:
    index: int
    text: str
    start_char: int
    end_char: int
    sentence_count: int


class DocumentChunker:
    _ABBREVIATIONS = frozenset(
        {
            "al",
            "ang",
            "approx",
            "cf",
            "ch",
            "dr",
            "e.g",
            "eq",
            "eqs",
            "etc",
            "fig",
            "figs",
            "i.e",
            "incl",
            "itd",
            "itp",
            "lek",
            "m.in",
            "mgr",
            "mr",
            "mrs",
            "ms",
            "np",
            "no",
            "p",
            "pp",
            "prof",
            "ref",
            "refs",
            "sec",
            "tj",
            "tzw",
            "u.k",
            "u.s",
            "vs",
        }
    )
    _CLOSING_CHARS = frozenset({'"', "'", ")", "]", "}", "”", "’"})

    def __init__(self, max_chars: int = 8000, overlap_sentences: int = 3) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be greater than 0")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be greater than or equal to 0")

        self._max_chars = max_chars
        self._overlap_sentences = overlap_sentences

    def chunk(self, text: str) -> list[DocumentChunk]:
        sentences = self._split_sentences(text)
        chunks: list[DocumentChunk] = []
        current: list[tuple[str, int, int]] = []
        current_len = 0

        for sentence, start, end in sentences:
            sentence_len = len(sentence)
            separator_len = 1 if current else 0

            if current and current_len + separator_len + sentence_len > self._max_chars:
                chunks.append(self._make_chunk(len(chunks), current))

                current = (
                    current[-self._overlap_sentences :]
                    if self._overlap_sentences
                    else []
                )
                current_len = sum(len(item[0]) for item in current)
                if current:
                    current_len += len(current) - 1

            current.append((sentence, start, end))
            current_len += sentence_len + (1 if len(current) > 1 else 0)

        if current:
            chunks.append(self._make_chunk(len(chunks), current))

        return chunks

    def _split_sentences(self, text: str) -> list[tuple[str, int, int]]:
        spans: list[tuple[str, int, int]] = []
        sentence_start = self._next_non_whitespace(text, 0)

        if sentence_start is None:
            return spans

        index = sentence_start
        while index < len(text):
            if text[index] in ".!?" and self._is_sentence_boundary(text, index):
                end = self._consume_sentence_end(text, index + 1)
                sentence = text[sentence_start:end].strip()
                if sentence:
                    spans.append(
                        (self._normalize_sentence(sentence), sentence_start, end)
                    )

                next_start = self._next_non_whitespace(text, end)
                if next_start is None:
                    return spans

                sentence_start = next_start
                index = sentence_start
                continue

            index += 1

        sentence = text[sentence_start:].strip()
        if sentence:
            spans.append(
                (self._normalize_sentence(sentence), sentence_start, len(text))
            )

        return spans

    def _is_sentence_boundary(self, text: str, punctuation_index: int) -> bool:
        if self._is_decimal_number(text, punctuation_index):
            return False

        prefix = text[: punctuation_index + 1].rstrip().lower()
        if any(prefix.endswith(f"{abbr}.") for abbr in self._ABBREVIATIONS):
            return False

        if re.search(r"\b[A-ZĄĆĘŁŃÓŚŹŻ]\.$", text[: punctuation_index + 1]):
            return False

        next_index = self._consume_sentence_end(text, punctuation_index + 1)
        next_non_whitespace = self._next_non_whitespace(text, next_index)
        if next_non_whitespace is None:
            return True

        between = text[next_index:next_non_whitespace]
        if "\n" in between:
            return True

        next_char = text[next_non_whitespace]
        return next_char.isupper() or next_char.isdigit()

    def _consume_sentence_end(self, text: str, index: int) -> int:
        while index < len(text) and text[index] in self._CLOSING_CHARS:
            index += 1
        return index

    @staticmethod
    def _is_decimal_number(text: str, punctuation_index: int) -> bool:
        return (
            punctuation_index > 0
            and punctuation_index + 1 < len(text)
            and text[punctuation_index - 1].isdigit()
            and text[punctuation_index + 1].isdigit()
        )

    @staticmethod
    def _next_non_whitespace(text: str, start: int) -> int | None:
        for index in range(start, len(text)):
            if not text[index].isspace():
                return index
        return None

    @staticmethod
    def _normalize_sentence(sentence: str) -> str:
        return re.sub(r"\s+", " ", sentence).strip()

    @staticmethod
    def _make_chunk(
        index: int,
        sentences: list[tuple[str, int, int]],
    ) -> DocumentChunk:
        return DocumentChunk(
            index=index,
            text=" ".join(sentence for sentence, _, _ in sentences),
            start_char=sentences[0][1],
            end_char=sentences[-1][2],
            sentence_count=len(sentences),
        )
