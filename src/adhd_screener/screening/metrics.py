import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from typing import Literal

from adhd_screener.screening.spans import Result, Span
from adhd_screener.screening.tokens import tokenize, tokenize_offsets
from adhd_screener.screening.wordlists import COHESIVE, FUNCTION_WORDS

REPAIR_RE = re.compile(
    r"(,\s*znaczy\b|\ba nie,|\bsorry\b|\btfu\b|\bczekaj\b|\bpoprawka\b)", re.IGNORECASE
)

Direction = Literal["more", "less"]
NORM_MIN_WORDS, NORM_MAX_WORDS = 60, 300


def sga_ranges(n: int, size: int = 30, step: int = 15) -> list[tuple[int, int]]:
    if n <= size:
        return [(0, n)]
    out = [(i, i + size) for i in range(0, n - size + 1, step)]
    if (n - size) % step:
        out.append((n - size, n))
    return out


def segment_ranges(n: int, seg: int = 50) -> list[tuple[int, int]]:
    out = [(i, min(i + seg, n)) for i in range(0, n, seg)]
    if len(out) > 1 and out[-1][1] - out[-1][0] < seg // 2:
        last = out.pop()
        out[-1] = (out[-1][0], last[1])
    return out


def largest_scc(words: list[str]) -> int:
    graph: dict[str, set[str]] = {w: set() for w in words}
    for a, b in zip(words, words[1:], strict=False):
        graph[a].add(b)
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    best = 0

    def visit(v: str) -> None:
        nonlocal best
        index[v] = low[v] = len(index)
        stack.append(v)
        for w in graph[v]:
            if w not in index:
                visit(w)
                low[v] = min(low[v], low[w])
            elif w in stack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            size = 0
            while stack.pop() != v:
                size += 1
            best = max(best, size + 1)

    for v in graph:
        if v not in index:
            visit(v)
    return best


def repeat_ranges(words: list[str]) -> list[tuple[int, int]]:
    # Known limit: a run of k identical words ("ha ha ha") gives k-1 overlapping
    # ranges, so it counts k-1. The count is part of the PolEmo norm definition
    # (changing it needs a new `MetricSpec.version` and a rebuilt norm), so it
    # stays; the judge merges overlapping ranges into one candidate instead
    # (`judge.candidates.merge_runs`).
    out: list[tuple[int, int]] = []
    i = 1
    while i < len(words):
        if words[i] == words[i - 1]:
            out.append((i - 1, i))
            i += 1
        elif i >= 3 and words[i - 3 : i - 1] == words[i - 1 : i + 1]:
            out.append((i - 3, i))
            i += 2
        else:
            i += 1
    return out


def immediate_repeats(text: str) -> int:
    words = tokenize(text)
    return sum(a == b for a, b in zip(words, words[1:], strict=False))


def repetition_count(text: str) -> int:
    return len(repeat_ranges(tokenize(text)))


def disfluency_count(text: str) -> int:
    return repetition_count(text) + len(REPAIR_RE.findall(text))


def word_count(text: str) -> float:
    return len(tokenize(text))


def l1_sga(text: str) -> float:
    words = tokenize(text)
    wins = [words[a:b] for a, b in sga_ranges(len(words))]
    return sum(sum(a == b for a, b in zip(w, w[1:], strict=False)) for w in wins) / len(
        wins
    )


def lsc_sga(text: str) -> float:
    words = tokenize(text)
    wins = [words[a:b] for a, b in sga_ranges(len(words))]
    return sum(largest_scc(w) for w in wins) / len(wins)


def sliding_ranges(n: int, size: int) -> list[tuple[int, int]]:
    return [(i, i + size) for i in range(n - size + 1)] if n >= size else [(0, n)]


def type_token_ratio(words: list[str]) -> float:
    return len(set(words)) / len(words)


def mattr50(text: str, window: int = 50) -> float:
    words = tokenize(text)
    ratios = [
        type_token_ratio(words[a:b]) for a, b in sliding_ranges(len(words), window)
    ]
    return sum(ratios) / len(ratios)


def ald(text: str, seg: int = 50) -> float:
    words = tokenize(text)
    segs = [words[a:b] for a, b in segment_ranges(len(words), seg)]
    return sum(sum(w not in FUNCTION_WORDS for w in s) / len(s) for s in segs) / len(
        segs
    )


def cohesion_count(text: str) -> int:
    return sum(w in COHESIVE for w in tokenize(text))


def per100(count: Callable[[str], int]) -> Callable[[str], float]:
    return lambda text: 100 * count(text) / word_count(text)


def no_spans(text: str, direction: Direction = "more") -> list[Span]:
    return []


def l1_spans(text: str, direction: Direction = "more") -> list[Span]:
    toks = tokenize_offsets(text)
    return [
        Span(a.start, b.end, "repeat", "")
        for a, b in zip(toks, toks[1:], strict=False)
        if a.text == b.text
    ]


def repeat_spans(text: str, direction: Direction = "more") -> list[Span]:
    toks = tokenize_offsets(text)
    ranges = repeat_ranges([t.text for t in toks])
    return [Span(toks[a].start, toks[b].end, "repeat", "") for a, b in ranges]


def disfluency_spans(text: str, direction: Direction = "more") -> list[Span]:
    repairs = [Span(m.start(), m.end(), "repair", "") for m in REPAIR_RE.finditer(text)]
    return repeat_spans(text) + repairs


def extreme_window(
    text: str,
    ranges: Callable[[int], list[tuple[int, int]]],
    score: Callable[[list[str]], float],
    largest: bool = False,
) -> list[Span]:
    toks = tokenize_offsets(text)
    words = [t.text for t in toks]
    wins = ranges(len(words))
    scores = [score(words[a:b]) for a, b in wins]
    a, b = wins[scores.index(max(scores) if largest else min(scores))]
    return [Span(toks[a].start, toks[b - 1].end, "region", "")]


def mattr_region(text: str, direction: Direction) -> list[Span]:
    return extreme_window(
        text,
        lambda n: sliding_ranges(n, 50),
        type_token_ratio,
        direction == "more",
    )


def share_region(
    words: Collection[str], inside: bool
) -> Callable[[str, Direction], list[Span]]:
    def region(text: str, direction: Direction) -> list[Span]:
        return extreme_window(
            text,
            segment_ranges,
            lambda w: sum((x in words) == inside for x in w) / len(w),
            direction == "more",
        )

    return region


ald_region = share_region(FUNCTION_WORDS, inside=False)
cohesion_region = share_region(COHESIVE, inside=True)


def lsc_region(text: str, direction: Direction) -> list[Span]:
    return extreme_window(text, sga_ranges, largest_scc, direction == "more")


@dataclass(frozen=True)
class MetricSpec:
    name: str
    compute: Callable[[str], float]
    formula: str
    source: str
    min_words: int
    fidelity: str
    aliases: tuple[str, ...]
    phenomenon: str
    evidence: Callable[[str, Direction], list[Span]]
    context_only: bool = False
    judged: bool = False
    count: Callable[[str], int] | None = None
    note: str = ""
    version: str = "1"  # bump when `compute`, `count` or `min_words` change


Registry = Mapping[str, MetricSpec]

METRICS: dict[str, MetricSpec] = {
    "word_count": MetricSpec(
        "liczba słów",
        word_count,
        "N = liczba tokenów-słów",
        "Coelho 2021 (TNW), Engelhardt 2011, Frontiers 2025 (eq. 1)",
        1,
        "wierna",
        (
            "TNW",
            "total number of words",
            "word count",
            "wordcount",
            "words produced",
            "number of words",
            "total words produced",
            "productivity",
        ),
        phenomenon="length",
        evidence=no_spans,
        context_only=True,
        note="Wartość zależy od zadania i długości wypowiedzi.",
    ),
    "l1_sga": MetricSpec(
        "pętle jednego węzła (L1)",
        l1_sga,
        "średnia po oknach 30 słów (50% nakładki) liczby krawędzi słowo→to samo słowo",
        "Coelho 2021 (SpeechGraphs)",
        30,
        "przybliżenie",
        ("L1", "loops of one node", "single node loops"),
        phenomenon="repetition",
        evidence=l1_spans,
        count=immediate_repeats,
        note="SpeechGraphs nie jest odtworzony 1:1 (tokenizacja, liczenie pętli).",
    ),
    "lsc_sga": MetricSpec(
        "największa silnie spójna składowa (LSC)",
        lsc_sga,
        "średnia po oknach 30 słów rozmiaru największej SCC grafu słów",
        "Coelho 2021 (SpeechGraphs)",
        30,
        "przybliżenie",
        ("LSC", "largest strongly connected component"),
        phenomenon="lsc",
        evidence=lsc_region,
        note="Jak L1; LSC rośnie z liczbą powrotów do tych samych słów.",
    ),
    "mattr50": MetricSpec(
        "MATTR(50)",
        mattr50,
        "średnia TTR = V_i / 50 w przesuwnym oknie 50 tokenów",
        "Frontiers 2025 (eq. 2), Covington & McFall 2010",
        50,
        "wierna",
        ("MATTR", "moving average type token ratio", "lexical diversity"),
        phenomenon="mattr",
        evidence=mattr_region,
        note="Bez lematyzacji: polska fleksja zawyża liczbę typów.",
    ),
    "ald": MetricSpec(
        "średnia gęstość leksykalna (ALD)",
        ald,
        "średnia po segmentach (słowa treściowe / wszystkie słowa)",
        "Frontiers 2025 (eq. 3)",
        50,
        "przybliżenie",
        ("ALD", "average lexical density", "lexical density"),
        phenomenon="function_words",
        evidence=ald_region,
        context_only=True,
        note="Słowa treściowe z listy słów funkcyjnych zamiast tagera POS (udpipe).",
    ),
    "repetitions_per100": MetricSpec(
        "powtórzenia na 100 słów",
        per100(repetition_count),
        "100 × (bezpośrednie powtórzenia słowa lub 2 słów) / N",
        "Engelhardt 2011",
        1,
        "przybliżenie",
        ("repetitions", "word repetitions"),
        phenomenon="repetition",
        evidence=repeat_spans,
        judged=True,
        count=repetition_count,
        note="Kod nie wie, czy powtórzenie było niezamierzone.",
    ),
    "disfluencies_per100": MetricSpec(
        "dysfluencje na 100 słów",
        per100(disfluency_count),
        "100 × (powtórzenia + naprawy) / N",
        "Engelhardt 2011",
        1,
        "przybliżenie",
        ("disfluencies", "disfluency", "repairs", "self corrections"),
        phenomenon="repetition",
        evidence=disfluency_spans,
        judged=True,
        count=disfluency_count,
        note="W tekście pisanym brak pauz; naprawy z wyrażeń regularnych.",
    ),
    "cohesion_per100": MetricSpec(
        "środki spójności na 100 słów",
        per100(cohesion_count),
        "100 × (zaimki + przysłówki + określniki + spójniki współrzędne) / N",
        "Frontiers 2025 (eq. 4)",
        1,
        "przybliżenie",
        ("CS", "cohesion score", "textual cohesion", "cohesion"),
        phenomenon="function_words",
        evidence=cohesion_region,
        note="Frontiers liczy surową sumę z 3 narracji; tu na 100 słów.",
    ),
}


def evidence_spans(
    key: str, text: str, direction: Direction, *, registry: Registry = METRICS
) -> list[Span]:
    spans = registry[key].evidence(text, direction)
    return [replace(s, metric_key=key) for s in spans]


def evaluate(
    text: str, direction: Direction = "more", *, registry: Registry = METRICS
) -> dict[str, Result]:
    n = len(tokenize(text))
    out: dict[str, Result] = {}
    for key, spec in registry.items():
        if n < max(spec.min_words, 1):
            out[key] = Result(None)
        else:
            spans = evidence_spans(key, text, direction, registry=registry)
            out[key] = Result(spec.compute(text), spans)
    return out


def compute_all(text: str, *, registry: Registry = METRICS) -> dict[str, float | None]:
    return {key: r.value for key, r in evaluate(text, registry=registry).items()}
