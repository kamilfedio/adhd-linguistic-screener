import re
import threading
from functools import cache
from pathlib import Path
from typing import Any

MONTHS = (
    "stycznia|lutego|marca|kwietnia|maja|czerwca|lipca|sierpnia|września|"
    "października|listopada|grudnia"
)
WORD = r"[\w-]+"
HOUSE_NUMBER = r"\d+[a-zA-Z]?(?:/\d+)?"
REGEXES = [
    ("[KONTAKT]", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    # IBAN, grouped or not, with or without the PL prefix
    ("[NUMER]", re.compile(r"(?<!\w)(?:PL ?)?\d{2}(?: ?\d{4}){6}(?!\d)", re.I)),
    # identity card (3 letters + 6 digits), passport (2 + 7), NIP (10 digits)
    ("[NUMER]", re.compile(r"(?<![A-Za-z])(?:[A-Z]{3} ?\d{6}|[A-Z]{2} ?\d{7})(?!\d)")),
    ("[NUMER]", re.compile(r"(?<![\d-])(?:\d{3}-\d{3}-\d{2}-\d{2}|\d{10})(?![\d-])")),
    ("[NUMER]", re.compile(r"(?<!\d)\d{11}(?!\d)")),
    (
        "[KONTAKT]",
        re.compile(r"(?<![\w+])(?:\+48[ -]?)?\d{3}[ -]?\d{3}[ -]?\d{3}(?!\d)"),
    ),
    (
        "[DATA]",
        re.compile(
            rf"(?<!\d)(?:\d{{1,2}}[./-]\d{{1,2}}[./-]\d{{4}}|\d{{4}}-\d{{2}}-\d{{2}}|"
            rf"\d{{1,2}}\.\d{{1,2}}\.\d{{2}}|"
            rf"\d{{1,2}}\.? (?:{MONTHS})(?: \d{{4}})?)(?!\d)",
            re.IGNORECASE,
        ),
    ),
    ("[MIEJSCE]", re.compile(r"(?<!\d)\d{2}-\d{3}(?!\d)")),
    # a street after an abbreviation ("ul. lipowa 12"), whatever the letter case
    (
        "[MIEJSCE]",
        re.compile(
            rf"(?<![\w.])(?:ul|al|os|pl)\.\s*{WORD}(?:\s+{WORD}(?=\s+\d))?"
            rf"(?:\s+{HOUSE_NUMBER})?",
            re.I,
        ),
    ),
    # after a full word the number is required ("na ulicy ludzie" is not an address)
    (
        "[MIEJSCE]",
        re.compile(
            rf"(?<!\w)(?:ulicy|ulic[aąę]|alei|aleja|osiedlu|placu)\s+{WORD}"
            rf"(?:\s+{WORD}(?=\s+\d))?\s+{HOUSE_NUMBER}",
            re.I,
        ),
    ),
    # or an adjective with a house number after "na"/"przy" ("na lipowej 12")
    (
        "[MIEJSCE]",
        re.compile(rf"(?:(?<=\bna )|(?<=\bprzy ))[\w-]{{3,}}ej\s+{HOUSE_NUMBER}", re.I),
    ),
]
PLACEHOLDER = re.compile(r"\[(?:OSOBA|MIEJSCE|ORGANIZACJA|KONTAKT|NUMER|DATA)\]")
HOUSE = re.compile(r"\s*\d+[a-zA-Z]?(?:/\d+)?(?!\d)")


def _label(group: str) -> str | None:
    if group == "nam_liv_person":
        return "[OSOBA]"
    if group.startswith(("nam_loc", "nam_fac")) or group == "nam_num_house":
        return "[MIEJSCE]"
    if group.startswith("nam_org") and group != "nam_org_nation":
        return "[ORGANIZACJA]"
    if group in ("nam_num_phone", "nam_oth_www"):
        return "[KONTAKT]"
    return None


def _widen(text: str, start: int, end: int, place: bool) -> tuple[int, int]:
    while end > start and not text[end - 1].isalnum():
        end -= 1
    while start < end and text[start].isspace():
        start += 1
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and text[end].isalnum():
        end += 1
    if place and (m := HOUSE.match(text, end)):
        end = m.end()
    return start, end


def _replace(text: str, spans: list[tuple[int, int, str]]) -> str:
    found = [(m.start(), m.end(), k) for k, rx in REGEXES for m in rx.finditer(text)]
    kept = [m.span() for m in PLACEHOLDER.finditer(text)]
    merged: list[tuple[int, int, str]] = []
    widened = [
        (*_widen(text, s, e, label == "[MIEJSCE]"), label)
        for s, e, label in found + spans
    ]
    for s, e, label in sorted(widened, key=lambda span: span[0]):
        if any(a <= s and e <= b for a, b in kept):
            continue
        if merged and (
            s <= merged[-1][1]
            or (
                label == merged[-1][2]
                and re.fullmatch(r"[\s,-]*", text[merged[-1][1] : s])
            )
        ):
            merged[-1] = (merged[-1][0], max(merged[-1][1], e), merged[-1][2])
        else:
            merged.append((s, e, label))
    for s, e, label in reversed(merged):
        text = text[:s] + label + text[e:]
    return text


EXTRA_NAMES = "tomek zosia kasia basia ania asia ola ewka magda gosia justyna".split()
COMMON_WORDS = {"pola", "inna", "mila", "luba", "maja", "jagoda", "róża", "malina"}
LOWER_WORD = re.compile(r"[a-ząćęłńóśźż]{3,}")


@cache
def _name_forms() -> frozenset[str]:
    """Lower-case given names with their declension (Marek, Marka, Markiem, ...)."""
    names = Path(__file__).with_name("data").joinpath("first_names.txt").read_text()
    forms: set[str] = set()
    for name in [*names.split(), *EXTRA_NAMES]:
        if name in COMMON_WORDS:
            continue
        forms.add(name)
        if name.endswith("a"):  # Kasia, Agnieszka, Zosia
            stem = name[:-1]
            forms.update(stem + e for e in ("i", "y", "ę", "ą", "o", "ce"))
            if stem.endswith("i"):  # Kasi, Kasiu
                forms.update((stem, stem + "u"))
        elif name.endswith(("ek", "ec")):  # Marek, Marcin is not here, Kuba is
            stem = name[:-2] + name[-1]
            forms.update(stem + e for e in ("a", "owi", "iem", "u", "ie"))
            forms.update(name + e for e in ("a", "owi", "iem", "u"))
        elif name.endswith(("y", "i")):  # Jerzy, Antoni
            stem = name[:-1]
            forms.update(stem + e for e in ("ego", "emu", "im", "m"))
        else:
            forms.update(name + e for e in ("a", "owi", "em", "iem", "u", "ie"))
    return frozenset(forms)


def _truecase(text: str) -> str:
    """The same text with given names capitalised: NER takes the case as a cue."""
    forms = _name_forms()
    return LOWER_WORD.sub(
        lambda m: m.group().capitalize() if m.group() in forms else m.group(), text
    )


class RegexAnonymiser:
    name = "regex@2"

    def anonymise(self, text: str) -> str:
        return _replace(text, [])


class NerAnonymiser:
    def __init__(self, model_id: str = "clarin-pl/FastPDN") -> None:
        self.model_id = model_id
        self.name = f"ner:{model_id}+names@1+regex@2"
        self._ner: Any = None
        self._load = threading.Lock()

    def anonymise(self, text: str) -> str:
        with self._load:
            if self._ner is None:
                from transformers import pipeline

                self._ner = pipeline(
                    "token-classification",
                    model=self.model_id,
                    aggregation_strategy="first",
                )
        shadow = _truecase(text)  # same length, so the offsets carry over
        parts = list(re.finditer(r"\S.{0,999}(?=\s|$)", shadow, re.S))
        found: list[list[dict[str, Any]]] = (
            self._ner([m.group() for m in parts]) if parts else []
        )
        spans = [
            (m.start() + e["start"], m.start() + e["end"], _label(e["entity_group"]))
            for m, entities in zip(parts, found, strict=True)
            for e in entities
        ]
        return _replace(text, [(s, e, label) for s, e, label in spans if label])
