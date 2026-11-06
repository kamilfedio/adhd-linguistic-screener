"""Compute simple linguistic metrics for flashcard example pairs and write examples.jsonl.

Stdlib only. Usage:
    uv run python data/datasets/flashcard_examples/measure.py

Reads `pairs.toml` (texts + metadata), computes metrics for every text, checks that each
pair differs in the flashcard's direction, prints a summary and writes `examples.jsonl`.
All texts are plain written Polish (no speech notation; the script fails if any is found).
Records have "modality": "written", except unfilled_pauses pairs ("speech"), whose silent
pauses are given as an annotation (`present_pauses` / `absent_pauses`), not in the text.
See research_notes.md for the definitions.
"""

# ruff: noqa: E501, T201
from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

HERE = Path(__file__).parent

# Speech notation that must not appear in any text (fillers, pause marks, hesitation dots).
NOTATION_RE = re.compile(
    r"\b(y{2,}|e{2,}|m{2,}|mhm|yhm)\b|\(\.\)|\(\d+(?:,\d+)?\s*s\)|\.\.\.|…|\[[^\]]*\]",
    re.IGNORECASE,
)
# Written self-corrections ("w prawo, znaczy w lewo", "a nie, najpierw", "sorry", ...).
REPAIR_RE = re.compile(
    r"(,\s*znaczy\b|\ba nie,|\bsorry\b|\btfu\b|\bczekaj\b|\bpoprawka\b)", re.IGNORECASE
)
SPEECH_ONLY = {"unfilled_pauses"}
WORD_RE = re.compile(r"[a-ząćęłńóśźż]+")

FUNCTION_WORDS = set(
    """
    w we z ze na do od o po za przed pod nad przez przy u dla bez między ku obok koło około zamiast
    według oprócz wśród spod znad zza sprzed poza ponad
    i a ale albo lub czy ani oraz lecz więc bo że żeby aby gdy kiedy jak jeśli jeżeli choć chociaż
    gdyby skoro bo
    nie się tak no już jeszcze też także tylko nawet chyba może niech by bym byś właśnie jednak
    przecież sobie aż ze żeby niby jakby
    ja mnie mi mną ty ciebie cię tobie ci tobą on go jego niego jemu mu nim ona jej niej ją nią
    ono je oni one ich nich im nimi my nas nam nami wy was wam wami
    ten ta to te tego tej tym temu tę tą tych tymi taki taka takie takiego takiej takim takich
    takimi tamten tamta tamto mój moja moje mojego mojej moim moich mojemu moją moimi
    swój swoja swoje swojego swojej swoim swoich swoją nasz nasza nasze naszego naszej naszym
    naszych wasz jakiś jakaś jakieś jakiegoś jakiejś jakimś jakichś który która które którego
    której którym których którą co czego czemu czym kto kogo komu kim coś czegoś ktoś kogoś
    każdy każda każde wszystko wszyscy wszystkie wszystkich cały cała całe całej całą całym
    tam tu tutaj wtedy potem później teraz gdzie stąd stamtąd tędy dlatego zawsze nigdy znowu
    znów trochę bardzo
    jest są był była było byli były być będzie będą byłem byłam jestem jesteś jesteśmy
    """.split()
)

COHESIVE = set(
    """
    ja mnie mi mną ty ciebie cię tobie ci tobą on go jego niego jemu mu nim ona jej niej ją nią
    ono je oni one ich nich im nimi my nas nam nami wy was wam wami się sobie
    który która które którego której którym których którą co czego czemu czym kto kogo komu kim
    coś czegoś ktoś kogoś
    ten ta to te tego tej tym temu tę tą tych tymi taki taka takie takiego takiej takim takich
    takimi tamten tamta tamto mój moja moje mojego mojej moim moich mojemu moją moimi
    swój swoja swoje swojego swojej swoim swoich swoją nasz nasza nasze naszego naszej naszym
    naszych jakiś jakaś jakieś jakiegoś jakiejś jakimś jakichś każdy każda każde wszystko
    wszyscy wszystkie wszystkich cały cała całe całej całą całym
    tam tu tutaj wtedy potem później teraz już jeszcze też także znowu znów bardzo trochę tak
    dlatego zawsze nigdy stamtąd
    i a ale albo lub czy oraz lecz ani więc
    """.split()
)

# Coelho 2018 plot components (Frog, where are you?). Codes starting with D_ are extra details.
PLOT = {
    "P01": "pokój: chłopiec, pies, żaba w słoiku",
    "P02": "noc: żaba ucieka ze słoika",
    "P03": "rano: pusty słoik",
    "P04": "szukanie w pokoju (but)",
    "P05": "pies z głową w słoiku",
    "P06": "wołanie przez okno",
    "P07": "pies wypada przez okno",
    "P08": "słoik się tłucze",
    "P09": "chłopiec zły / bierze psa",
    "P10": "wołanie w lesie",
    "P11": "nora, gryzoń gryzie chłopca",
    "P12": "pies szczeka na ul",
    "P13": "ul spada",
    "P14": "dziupla w drzewie",
    "P15": "sowa wylatuje, chłopiec spada",
    "P16": "pszczoły gonią psa",
    "P17": "sowa goni chłopca",
    "P18": "kamień",
    "P19": "jeleń (gałęzie to rogi)",
    "P20": "jeleń zrzuca do wody",
    "P21": "słyszą odgłos, kłoda",
    "P22": "uciszenie psa",
    "P23": "rodzina żab, małe żabki",
    "P24": "zabiera żabkę, pożegnanie",
}

# measure -> (metric used for the check, direction of the ADHD-present text)
# measures that need longer texts (>= 100 words); all others need >= 60
LONG_MEASURES = {"MATTR", "L1", "TNW", "density_index", "LSC"}

TARGET = {
    "density_index": "plot_density",
    "L1": "l1_sga",
    "TNW": "words",
    "LSC": "lsc_sga",
    "words_produced": "words",
    "unfilled_pauses": "unfilled_pauses_per100",
    "repetitions": "repetitions_per100",
    "disfluencies": "disfluencies_per100",
    "wordcount": "words",
    "ALD": "ald",
    "MATTR": "mattr50",
    "textual_cohesion": "cohesion_count",
}

# Other flashcards of the same population (same article), with the ADHD direction.
# Used for the cross-feature leakage report: does a "present" text look like a
# control on another card?
SIBLINGS = {
    "coelho_et_al_2021": {"L1": "more", "TNW": "more", "LSC": "less"},
    "frontiers_2025": {
        "wordcount": "less",
        "ALD": "less",
        "MATTR": "less",
        "textual_cohesion": "less",
    },
}


def cross_matrix(
    article: str, measure: str, ms: dict[str, dict[str, float]]
) -> list[str]:
    """One line per sibling card: present vs absent value and whether it leaks."""
    lines = []
    for other, direction in SIBLINGS.get(article, {}).items():
        if other == measure:
            continue
        key = TARGET[other]
        a, b = ms["present"][key], ms["absent"][key]
        if a == b:
            tag = "neutral"
        elif (a > b) == (direction == "more"):
            tag = "same as ADHD"
        else:
            tag = "LEAK (present looks like control)"
        lines.append(f"       x {other:<17} {key:<16} {a!s:>8} {b!s:>8}  {tag}")
    return lines


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def count_repetitions(words: list[str]) -> int:
    """Immediate repeats of a word or a two-word string ("ten ten", "w lewo w lewo")."""
    n, i = 0, 1
    while i < len(words):
        if words[i] == words[i - 1]:
            n += 1
            i += 1
        elif i >= 3 and words[i - 3 : i - 1] == words[i - 1 : i + 1]:
            n += 1
            i += 2
        else:
            i += 1
    return n


def windows(seq: list[str], size: int = 30, step: int = 15) -> list[list[str]]:
    if len(seq) <= size:
        return [seq]
    out = [seq[i : i + size] for i in range(0, len(seq) - size + 1, step)]
    if (len(seq) - size) % step:
        out.append(seq[-size:])
    return out


def largest_scc(tokens: list[str]) -> int:
    graph: dict[str, set[str]] = {w: set() for w in tokens}
    for a, b in zip(tokens, tokens[1:], strict=False):
        graph[a].add(b)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    best = 0
    counter = 0

    def strong(v: str) -> None:
        nonlocal counter, best
        index[v] = low[v] = counter
        counter += 1
        stack.append(v)
        on_stack.add(v)
        for w in graph[v]:
            if w not in index:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in on_stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            size = 0
            while True:
                w = stack.pop()
                on_stack.discard(w)
                size += 1
                if w == v:
                    break
            best = max(best, size)

    for v in graph:
        if v not in index:
            strong(v)
    return best


def mattr(words: list[str], window: int = 50) -> float:
    if len(words) < window:
        return len(set(words)) / len(words)
    ratios = [
        len(set(words[i : i + window])) / window for i in range(len(words) - window + 1)
    ]
    return sum(ratios) / len(ratios)


def ald(words: list[str], seg: int = 50) -> float:
    segs = [words[i : i + seg] for i in range(0, len(words), seg)]
    if len(segs) > 1 and len(segs[-1]) < seg // 2:
        last = segs.pop()
        segs[-1] = segs[-1] + last
    vals = [sum(w not in FUNCTION_WORDS for w in s) / len(s) for s in segs]
    return sum(vals) / len(vals)


def plot_metrics(plot: list[str]) -> dict[str, float]:
    n_nodes = len(set(plot))
    edges = len(plot) - 1
    return {
        "plot_components": len(plot),
        "plot_distinct": n_nodes,
        "plot_returns": sum(1 for i, c in enumerate(plot) if c in plot[:i]),
        "plot_inefficiency": len(plot) - n_nodes,
        "plot_density": round(2 * edges / (n_nodes * (n_nodes - 1)), 4),
    }


def metrics(
    text: str, plot: list[str] | None = None, pauses: list[float] | None = None
) -> dict[str, float]:
    """`pauses` (seconds) is given only for speech records; written records get none."""
    words = tokenize(text)
    n = len(words)
    per100 = lambda x: round(100 * x / n, 2)  # noqa: E731
    content = [w for w in words if w not in FUNCTION_WORDS]
    wins = windows(content)
    unfilled = sum(1 for p in pauses if p >= 1.0) if pauses is not None else 0
    reps = count_repetitions(words)
    repairs = len(REPAIR_RE.findall(text))
    coh = sum(1 for w in words if w in COHESIVE)
    m: dict[str, float] = {
        "words": n,
        "repetitions": reps,
        "repetitions_per100": per100(reps),
        "repairs": repairs,
        "disfluencies_per100": per100(unfilled + reps + repairs),
        "immediate_repeats_raw": sum(
            1 for a, b in zip(words, words[1:], strict=False) if a == b
        ),
        "l1_sga": round(
            sum(sum(1 for a, b in zip(w, w[1:], strict=False) if a == b) for w in wins)
            / len(wins),
            2,
        ),
        "lsc_sga": round(sum(largest_scc(w) for w in wins) / len(wins), 2),
        "mattr50": round(mattr(words), 4),
        "ald": round(ald(words), 4),
        "cohesion_count": coh,
        "cohesion_per100": per100(coh),
    }
    if pauses is not None:
        m["unfilled_pauses"] = unfilled
        m["unfilled_pauses_per100"] = per100(unfilled)
    if plot:
        m.update(plot_metrics(plot))
    return m


SHOW = [
    "words",
    "l1_sga",
    "lsc_sga",
    "mattr50",
    "ald",
    "cohesion_per100",
    "repetitions_per100",
    "repairs",
    "disfluencies_per100",
]


def main() -> int:
    data = tomllib.loads((HERE / "pairs.toml").read_text(encoding="utf-8"))
    records: list[dict[str, object]] = []
    failures: list[str] = []
    for p in data["pair"]:
        key = TARGET[p["measure"]]
        ms = {}
        modality = "speech" if p["measure"] in SPEECH_ONLY else "written"
        if p.get("modality") != modality:
            failures.append(f"{p['measure']}-{p['pair']} modality")
        for label in ("present", "absent"):
            text = p[f"{label}_text"]
            plot = p.get(f"{label}_plot")
            pauses = None
            if modality == "speech":
                ann = p[f"{label}_pauses"]
                missing = [a for a, _ in ann if a not in text]
                if missing:
                    failures.append(
                        f"{p['measure']}-{p['pair']} pause anchors {missing}"
                    )
                pauses = [float(sec) for _, sec in ann]
            notation = NOTATION_RE.findall(text)
            if NOTATION_RE.search(text):
                failures.append(
                    f"{p['measure']}-{p['pair']}-{label} notation {notation}"
                )
            ms[label] = metrics(text, plot, pauses)
            rec = {
                "id": f"{p['measure']}-{p['pair']}-{label}",
                "article": p["article"],
                "measure": p["measure"],
                "direction": p["direction"],
                "population": p["population"],
                "task": p["task"],
                "pair": p["pair"],
                "label": label,
                "modality": modality,
                "text": " ".join(p[f"{label}_text"].split()),
                "rationale": p[f"{label}_rationale"],
                "metrics": ms[label],
            }
            if plot:
                rec["plot_sequence"] = plot
            if modality == "speech":
                rec["pause_annotation"] = p[f"{label}_pauses"]
            records.append(rec)
        a, b = ms["present"][key], ms["absent"][key]
        ok = a > b if p["direction"] == "more" else a < b
        min_words = 100 if p["measure"] in LONG_MEASURES else 60
        short = [lb for lb in ms if ms[lb]["words"] < min_words]
        if short:
            ok = False
            print(f"TOO SHORT (<{min_words} words): {p['measure']}-{p['pair']} {short}")
        tag = "OK " if ok else "FAIL"
        if not ok:
            failures.append(f"{p['measure']}-{p['pair']}")
        print(
            f"{tag} {p['measure']:<17} pair {p['pair']}  {key}: present={a} absent={b}"
        )
        for k in SHOW:
            print(
                f"       {k:<24} {ms['present'].get(k, '-')!s:>8} {ms['absent'].get(k, '-')!s:>8}"
            )
        for line in cross_matrix(p["article"], p["measure"], ms):
            print(line)
    out = HERE / "examples.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{len(records)} records -> {out}")
    if failures:
        print("FAILED:", ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
