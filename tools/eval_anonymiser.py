import json
import random
import re
import sys
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from adhd_screener.app.bootstrap import ANONYMISERS
from adhd_screener.config import Config
from adhd_screener.conversation import Anonymiser

ROOT = Path(__file__).resolve().parents[1]
CHAT = ROOT / "data/datasets/synthetic_chat/texts.jsonl"
SEED = 20261109
WORD = re.compile(r"\w+")
PLACEHOLDER = re.compile(r"\[(?:OSOBA|MIEJSCE|ORGANIZACJA|KONTAKT|NUMER|DATA)\]")
NAMES = {
    "nom": ["Marek Nowak", "Agnieszka Wiśniewska", "Tomek", "Zosia Kozłowska"],
    "ins": ["Markiem Nowakiem", "Agnieszką Wiśniewską", "Tomkiem", "Zosią"],
    "gen": ["Marka Nowaka", "Agnieszki Wiśniewskiej", "Tomka", "Zosi Kozłowskiej"],
}
CITIES = ["Krakowie", "Poznaniu", "Gdańsku", "Lublinie", "Toruniu", "Rzeszowie"]
STREETS = ["Lipowej", "Kwiatowej", "Ogrodowej", "Słonecznej", "Brzozowej"]
STREETS_NOM = ["Lipowa", "Kwiatowa", "Ogrodowa", "Słoneczna", "Brzozowa"]
MONTHS = [
    "stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca",
    "lipca", "sierpnia", "września", "października", "listopada", "grudnia",
]  # fmt: skip


def _person(case: str) -> Callable[[random.Random], str]:
    def make(rng: random.Random) -> str:
        name = rng.choice(NAMES[case])
        return name.lower() if rng.random() < 0.15 else name

    return make


def _digits(rng: random.Random, n: int) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(n))


def _dob(rng: random.Random) -> str:
    day, month, year = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1970, 2010)
    return rng.choice(
        [f"{day:02d}.{month:02d}.{year}", f"{year}-{month:02d}-{day:02d}"]
    )


TEMPLATES: list[tuple[str, str, Callable[[random.Random], str]]] = [
    ("PERSON", "A potem {} zadzwonił, że nie przyjdzie.", _person("nom")),
    ("PERSON", "Wczoraj długo gadałam z {} o wszystkim.", _person("ins")),
    ("PERSON", "W weekend byłem u {}, bo miał urodziny.", _person("gen")),
    ("CITY", "Od dwóch lat mieszkam w {}.", lambda rng: rng.choice(CITIES)),
    (
        "STREET",
        "Mieszkamy teraz na {}, na trzecim piętrze.",
        lambda rng: f"{rng.choice(STREETS)} {rng.randint(1, 80)}",
    ),
    (
        "EMAIL",
        "Napisz do mnie na {}, szybciej odpisuję.",
        lambda rng: f"{rng.choice(['ola', 'marek'])}{_digits(rng, 2)}@example.pl",
    ),
    (
        "PHONE",
        "Mój numer to {}, dzwoń po szesnastej.",
        lambda rng: f"+48 {_digits(rng, 3)} {_digits(rng, 3)} {_digits(rng, 3)}",
    ),
    ("PESEL", "W rejestracji podałam PESEL {}.", lambda rng: _digits(rng, 11)),
    ("DATE", "Urodziłam się {}.", _dob),
]
# `--extended`: every one of these is added once per text (the default run, and
# its random sequence, is unchanged).
EXTRA_TEMPLATES: list[tuple[str, str, Callable[[random.Random], str]]] = [
    (
        "DATE_NOYEAR",
        "Spotkaliśmy się {}, pamiętam to dobrze.",
        lambda rng: f"{rng.randint(1, 28)} {rng.choice(MONTHS)}",
    ),
    (
        "STREET_LOWER",
        "Mieszkam teraz na {}, niedaleko przystanku.",
        lambda rng: rng.choice(
            [
                f"{rng.choice(STREETS).lower()} {rng.randint(1, 80)}",
                f"ul. {rng.choice(STREETS_NOM).lower()} {rng.randint(1, 80)}",
            ]
        ),
    ),
    (
        "IBAN",
        "Numer konta to {}, przelej tam.",
        lambda rng: (
            rng.choice(["PL", ""])
            + _digits(rng, 2)
            + "".join(f" {_digits(rng, 4)}" for _ in range(6))
        ),
    ),
    (
        "ID",
        "Dowód osobisty ma numer {}.",
        lambda rng: f"{rng.choice(['ABC', 'XYZ', 'DEF'])} {_digits(rng, 6)}",
    ),
    (
        "NIP",
        "Firma ma NIP {}.",
        lambda rng: rng.choice(
            [
                _digits(rng, 10),
                "-".join(_digits(rng, n) for n in (3, 3, 2, 2)),
            ]
        ),
    ),
    (
        "CITY_LOWER",
        "Studiowałam w {}, potem wróciłam.",
        lambda rng: rng.choice(CITIES).lower(),
    ),
    (
        "PERSON_LOWER",
        "Wczoraj pisałam z {} o wyjeździe.",
        lambda rng: rng.choice(NAMES["ins"]).lower(),
    ),
]


def inject(
    text: str, rng: random.Random, extended: bool = False
) -> tuple[str, list[tuple[str, str]]]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    pii: list[tuple[str, str]] = []
    chosen = rng.sample(TEMPLATES[:3], 2) + rng.sample(TEMPLATES[3:], 4)
    for kind, template, make in chosen + (EXTRA_TEMPLATES if extended else []):
        value = make(rng)
        pii.append((kind, value))
        sentences.insert(rng.randint(0, len(sentences)), template.format(value))
    return " ".join(sentences), pii


def placeholders_per_100_words(anonymiser: Anonymiser, text: str) -> tuple[int, int]:
    """(placeholders, words) of an anonymised text that holds no injected PII."""
    out = anonymiser.anonymise(text)
    return len(PLACEHOLDER.findall(out)), len(WORD.findall(text))


def residual(
    anonymiser: Anonymiser, text: str, pii: list[tuple[str, str]]
) -> list[tuple[str, bool]]:
    left = set(WORD.findall(anonymiser.anonymise(text)))
    out: list[tuple[str, bool]] = []
    for kind, value in pii:
        rest = set(WORD.findall(text.replace(value, " ")))
        tokens = {t for t in WORD.findall(value) if len(t) >= 3 and t not in rest}
        if tokens:
            out.append((kind, bool(tokens & left)))
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--anonymiser", choices=["ner", "regex"], default="ner")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "data/eval/anonymiser.json"
    )
    parser.add_argument("--extended", action="store_true")
    parser.add_argument(
        "--no-names", action="store_true", help="ablation: NER without names@1"
    )
    args = parser.parse_args()
    if args.no_names:
        from adhd_screener.infra import anonymiser as ner_module

        ner_module._truecase = lambda text: text  # pyright: ignore[reportPrivateUsage]
    if not CHAT.exists():
        sys.exit(f"missing {CHAT.relative_to(ROOT)} (local only); nothing to score")
    anonymiser = ANONYMISERS[args.anonymiser](Config())
    rng = random.Random(SEED)  # noqa: S311
    total, leaked = Counter[str](), Counter[str]()
    marked = words = 0
    for line in CHAT.read_text().splitlines():
        clean = json.loads(line)["text"]
        n, w = placeholders_per_100_words(anonymiser, clean)
        marked, words = marked + n, words + w
        injected, pii = inject(clean, rng, args.extended)
        for kind, leak in residual(anonymiser, injected, pii):
            total[kind] += 1
            leaked[kind] += leak
    result = {
        "anonymiser": anonymiser.name.replace("+names@1", "")
        if args.no_names
        else anonymiser.name,
        "seed": SEED,
        "extended": args.extended,
        "clean_placeholders_per_100_words": round(100 * marked / words, 2),
        "per_type": {k: [leaked[k], total[k]] for k in sorted(total)},
        "overall": [sum(leaked.values()), sum(total.values())],
        "residual_pct": round(100 * sum(leaked.values()) / sum(total.values()), 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")
    sys.stdout.write(json.dumps(result) + "\n")
