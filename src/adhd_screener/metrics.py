"""Linguistic measures computed in code. Each function returns a raw value.

Functions know nothing about flashcards: `analysis.py` matches them to flashcards
by name (BM25) and compares the value with a norm.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

WORD_RE = re.compile(r"[a-ząćęłńóśźż]+")
# Written self-corrections ("w prawo, znaczy w lewo", "a nie, najpierw", "sorry").
REPAIR_RE = re.compile(
    r"(,\s*znaczy\b|\ba nie,|\bsorry\b|\btfu\b|\bczekaj\b|\bpoprawka\b)", re.IGNORECASE
)
# Approximation of POS tags with word lists (Frontiers 2025 used udpipe).
FUNCTION_WORDS = set(
    """
w we z ze na do od o po za przed pod nad przez przy u dla bez między ku obok koło około zamiast
według oprócz wśród spod znad zza sprzed poza ponad
i a ale albo lub czy ani oraz lecz więc bo że żeby aby gdy kiedy jak jeśli jeżeli choć chociaż
gdyby skoro nie się tak no już jeszcze też także tylko nawet chyba może niech by bym byś właśnie
jednak przecież sobie aż niby jakby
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
# Pronouns, adverbs, determiners and coordinating conjunctions (Frontiers 2025).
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

# Measures that have no function by nature. Matched by exact name in analysis.py.
SPEECH_ONLY = (
    "unfilled pauses",
    "silent pauses",
    "filled pauses",
    "pauses",
    "pause duration",
    "speech rate",
    "articulation rate",
)
NEEDS_ANNOTATION = ("density index", "plot density")


def tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def sga_windows(words: list[str], size: int = 30, step: int = 15) -> list[list[str]]:
    """Coelho 2021: moving windows of 30 words with 50% overlap."""
    if len(words) <= size:
        return [words]
    out = [words[i : i + size] for i in range(0, len(words) - size + 1, step)]
    if (len(words) - size) % step:
        out.append(words[-size:])
    return out


def largest_scc(words: list[str]) -> int:
    """Size of the largest strongly connected component of the word graph (Tarjan)."""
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


def repetitions(words: list[str]) -> int:
    """Immediate repeats of a word or a two-word string ("ten ten", "w lewo w lewo")."""
    n, i = 0, 1
    while i < len(words):
        if words[i] == words[i - 1]:
            n, i = n + 1, i + 1
        elif i >= 3 and words[i - 3 : i - 1] == words[i - 1 : i + 1]:
            n, i = n + 1, i + 2
        else:
            i += 1
    return n


def immediate_repeats(text: str) -> int:
    """Pairs of the same word in a row ("do do"), the raw count behind L1."""
    words = tokenize(text)
    return sum(a == b for a, b in zip(words, words[1:], strict=False))


def repetition_count(text: str) -> int:
    return repetitions(tokenize(text))


def disfluency_count(text: str) -> int:
    return repetitions(tokenize(text)) + len(REPAIR_RE.findall(text))


def word_count(text: str) -> float:
    return len(tokenize(text))


def l1_sga(text: str) -> float:
    wins = sga_windows(tokenize(text))
    return sum(sum(a == b for a, b in zip(w, w[1:], strict=False)) for w in wins) / len(
        wins
    )


def lsc_sga(text: str) -> float:
    wins = sga_windows(tokenize(text))
    return sum(largest_scc(w) for w in wins) / len(wins)


def mattr50(text: str, window: int = 50) -> float:
    words = tokenize(text)
    if len(words) < window:
        return len(set(words)) / len(words)
    ratios = [
        len(set(words[i : i + window])) / window for i in range(len(words) - window + 1)
    ]
    return sum(ratios) / len(ratios)


def ald(text: str, seg: int = 50) -> float:
    words = tokenize(text)
    segs = [words[i : i + seg] for i in range(0, len(words), seg)]
    if len(segs) > 1 and len(segs[-1]) < seg // 2:
        last = segs.pop()
        segs[-1] = segs[-1] + last
    return sum(sum(w not in FUNCTION_WORDS for w in s) / len(s) for s in segs) / len(
        segs
    )


def repetitions_per100(text: str) -> float:
    words = tokenize(text)
    return 100 * repetitions(words) / len(words)


def disfluencies_per100(text: str) -> float:
    """Written text has no pauses, so only repetitions and repairs are counted."""
    words = tokenize(text)
    return 100 * (repetitions(words) + len(REPAIR_RE.findall(text))) / len(words)


def cohesion_per100(text: str) -> float:
    words = tokenize(text)
    return 100 * sum(w in COHESIVE for w in words) / len(words)


@dataclass(frozen=True)
class MetricSpec:
    name: str
    compute: Callable[[str], float]
    formula: str
    source: str
    min_words: int
    fidelity: str  # "wierna" | "przybliżenie"
    aliases: tuple[str, ...]  # English names, used by BM25 to find flashcards
    judged: bool = False  # code counts candidates, the LLM judges them
    # Rare events (~5% of PolEmo texts have any) have all percentiles at 0, so the
    # band comes from a raw count instead: `analysis.REPEAT_MIN` or more is "more".
    count: Callable[[str], int] | None = None
    note: str = ""


METRICS = {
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
        note="Słowa treściowe z listy słów funkcyjnych zamiast tagera POS (udpipe).",
    ),
    "repetitions_per100": MetricSpec(
        "powtórzenia na 100 słów",
        repetitions_per100,
        "100 × (bezpośrednie powtórzenia słowa lub 2 słów) / N",
        "Engelhardt 2011",
        1,
        "przybliżenie",
        ("repetitions", "word repetitions"),
        judged=True,
        count=repetition_count,
        note="Kod nie wie, czy powtórzenie było niezamierzone.",
    ),
    "disfluencies_per100": MetricSpec(
        "dysfluencje na 100 słów",
        disfluencies_per100,
        "100 × (powtórzenia + naprawy) / N",
        "Engelhardt 2011",
        1,
        "przybliżenie",
        ("disfluencies", "disfluency", "repairs", "self corrections"),
        judged=True,
        count=disfluency_count,
        note="W tekście pisanym brak pauz; naprawy z wyrażeń regularnych.",
    ),
    "cohesion_per100": MetricSpec(
        "środki spójności na 100 słów",
        cohesion_per100,
        "100 × (zaimki + przysłówki + określniki + spójniki współrzędne) / N",
        "Frontiers 2025 (eq. 4)",
        1,
        "przybliżenie",
        ("CS", "cohesion score", "textual cohesion", "cohesion"),
        note="Frontiers liczy surową sumę z 3 narracji; tu na 100 słów.",
    ),
}


def compute_all(text: str) -> dict[str, float | None]:
    """Every registered measure; None when the text is shorter than `min_words`."""
    n = len(tokenize(text))
    return {
        key: spec.compute(text) if n >= max(spec.min_words, 1) else None
        for key, spec in METRICS.items()
    }
