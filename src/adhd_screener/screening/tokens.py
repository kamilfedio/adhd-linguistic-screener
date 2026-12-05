import re
from typing import NamedTuple

TOKENS_VERSION = "1"  # bump when tokenisation changes (part of the norm hash)
WORD_RE = re.compile(r"[a-ząćęłńóśźż]+")


class Token(NamedTuple):
    text: str
    start: int
    end: int


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def tokenize_offsets(text: str) -> list[Token]:
    if len(text.lower()) == len(text):
        return [
            Token(m.group(), m.start(), m.end()) for m in WORD_RE.finditer(text.lower())
        ]
    lowered: list[str] = []
    origin: list[int] = []
    for i, ch in enumerate(text):
        low = ch.lower()
        lowered.append(low)
        origin.extend([i] * len(low))
    return [
        Token(m.group(), origin[m.start()], origin[m.end() - 1] + 1)
        for m in WORD_RE.finditer("".join(lowered))
    ]
