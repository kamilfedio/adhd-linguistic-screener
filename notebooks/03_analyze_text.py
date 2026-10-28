import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    from adhd_screener.pipelines import FlashcardPipeline, ExtractionContext
    from adhd_screener.schemas import FlashcardSchema
    from adhd_screener.clients import LLMClient
    from pathlib import Path

    from adhd_screener.config import Config
    from adhd_screener.services import DocumentChunker, DocumentLoader

    return (
        Config,
        DocumentChunker,
        DocumentLoader,
        ExtractionContext,
        FlashcardPipeline,
        LLMClient,
        Path,
        mo,
        pd,
    )


@app.cell
def _(Path):
    path1 = Path("data/raw/coelho_et_al_2021.md")
    path2 = Path("data/raw/coelho_et_al_2018.md")
    path3 = Path("./data/raw/engelhardt_et_al_2011.md")
    path4 = Path("./data/raw/frontiers_2025.md")
    path5 = Path("./data/raw/hill_et_al_2025.md")
    return path1, path2, path3, path4, path5


@app.cell
def _(Config, DocumentChunker, DocumentLoader, FlashcardPipeline, LLMClient):
    config = Config()
    pipeline = FlashcardPipeline(
        llm=LLMClient(
            url=config.open_ai.url,
            api_key=config.open_ai.api_key.get_secret_value(),
            model=config.open_ai.model,
        ),
        loader=DocumentLoader(
            save_path=config.document_loader.save_path,
            save_raw_path=config.document_loader.raw_path,
        ),
        chunker=DocumentChunker(
            max_chars=config.document_chunker.chunk_size,
            overlap_sentences=config.document_chunker.chunk_overlap,
        ),
        disable_thinking=config.extract_rules_step.disable_thinking,
    )
    return config, pipeline


@app.cell
def _(ExtractionContext, Path, mo, pipeline):
    @mo.cache
    def run_pipeline(path_: Path) -> ExtractionContext:
        return pipeline.run(path_)

    return (run_pipeline,)


@app.cell
def _(mo, path1, path2, path3, path4, path5, pd, run_pipeline):
    flashcards = []

    for p in [path1, path2, path3, path4, path5]:
        _context = run_pipeline(p)
        _flashcards = _context.flashcards
        flashcards.extend(_flashcards)

    flashcards_df = pd.DataFrame(
        [
            {
                **card.model_dump(exclude={"quotes", "chunk_ids"}),
                "quotes": "\n\n".join(card.quotes),
                "chunk_ids": ", ".join(map(str, card.chunk_ids)),
            }
            for card in flashcards
        ]
    )
    mo.vstack(
        [
            mo.md(f"**Flashcards:** {len(flashcards_df)}"),
            mo.ui.table(
                flashcards_df,
                selection=None,
                page_size=20,
                wrapped_columns=[
                    "feature",
                    "measure",
                    "description",
                    "source_fragment",
                    "quotes",
                    "population",
                    "scope",
                ],
            ),
        ]
    )
    return (flashcards,)


@app.cell
def _(LLMClient, config):
    _llm = LLMClient(
            url=config.open_ai.url,
            api_key=config.open_ai.api_key.get_secret_value(),
            model=config.open_ai.model,
        )

    def ask_llm(
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        return _llm.ask(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            disable_thinking=disable_thinking,
        )

    return (ask_llm,)


@app.cell
def _():
    from glob import glob

    sentences = []
    for _path in glob("./data/Wypowiedzi/*.txt"):
        with open(_path) as file:
            sentences.append(file.readlines()[0])

    sentences
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Wczytane są wszystkie wypowiedzi. Na nich można przetestować działanie. Model dostaje wypowiedź oraz fiszki i dla każdej decyduje, czy cecha jest obecna. Następnie zweryfikujemy to.
    """)
    return


@app.cell
def _(flashcards):
    flashcards
    return


@app.cell
def _(mo, pd):
    examples_df = pd.read_json(
        "data/datasets/flashcard_examples/examples.jsonl", lines=True
    )
    mo.vstack(
        [
            mo.md(
                f"**Flashcard examples:** {len(examples_df)} texts, "
                f"{examples_df['measure'].nunique()} measures"
            ),
            mo.ui.table(
                examples_df[
                    [
                        "id",
                        "article",
                        "measure",
                        "direction",
                        "label",
                        "text",
                        "rationale",
                    ]
                ],
                selection=None,
                page_size=20,
                wrapped_columns=["text", "rationale"],
            ),
        ]
    )
    return (examples_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Pora napisać funkcję, która pozwoli na analizę
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Eksperyment 1: kategorie → fiszki (usunięty)

    Analiza dwuetapowa (model najpierw wybierał 0–3 kategorie, potem oceniał tylko ich fiszki) wypadła gorzej niż eksperyment 2: fiszka z pominiętej kategorii nie była w ogóle sprawdzana. Kategorie usunęliśmy z pipeline, fiszek i UI, więc ten eksperyment też.
    """)
    return


@app.cell
def _():
    FLASHCARD_SYSTEM_PROMPT = """You are a clinical linguist who checks a short written text against research findings about language in ADHD.

    INPUT
    - <context>: who wrote the text and in what situation. May be empty.
    - <flashcards>: research findings. Each has an id, a feature (the language phenomenon), a measure, a direction, a population and a description. Direction "more" means people with ADHD show a higher value of the measure than controls; "less" means a lower value.
    - <text>: an ordinary written text by one person.

    TASK
    For every flashcard, first search the text, then decide whether it shows the measure in the ADHD direction.
    1. Search: read the whole text and copy the fragment that is the strongest candidate for this flashcard's feature. Always give a candidate, even if it turns out to be weak.
    2. Decide:
       - "present": the candidate clearly departs from a typical writer of the same age and the same type of text, in the direction given on the flashcard.
       - "absent": the candidate is typical for this measure, or departs in the opposite direction.

    RULES
    - Use only the flashcard and the text. Do not apply outside criteria.
    - The candidate is copied verbatim from <text>, at most 20 words. "present" is allowed only if the candidate by itself shows the departure.
    - Reason contrastively: state what in the candidate supports "present" and what supports "absent", then decide.
    - Judge each flashcard on its own. If the flashcard population differs from the writer, still judge it and mention the difference in the reason.
    - Return exactly one entry for every flashcard id, and no other ids.

    OUTPUT
    Return only JSON, no markdown. Fill the fields of each entry in this order: id, evidence, reason, verdict.
    {"cards": [{"id": "<flashcard id>", "evidence": "<verbatim candidate fragment>", "reason": "<1-2 sentences in Polish: for present, for absent, decision>", "verdict": "present" | "absent"}]}
    """
    return (FLASHCARD_SYSTEM_PROMPT,)


@app.cell
def _(ask_llm, flashcards, json):
    import functools

    from adhd_screener.pipelines.utils import extract_json_content, quote_position

    flashcard_ids = {f"F{_i}": _card for _i, _card in enumerate(flashcards, start=1)}

    def ask_json(system_prompt: str, prompt: str) -> dict:
        return json.loads(
            extract_json_content(ask_llm(prompt, system_prompt, disable_thinking=False))
        )

    return ask_json, flashcard_ids, functools, quote_position


@app.cell
def _(mo):
    mo.md(r"""
    ## Eksperyment 2: fiszki w grupach po 6

    Wszystkie fiszki dzielimy na grupy po 6, rozkładając je naprzemiennie według kolejności miar. Każda grupa to jedno wywołanie z tym samym `FLASHCARD_SYSTEM_PROMPT`. Każda fiszka jest więc zawsze sprawdzona.
    """)
    return


@app.cell
def _(
    FLASHCARD_SYSTEM_PROMPT,
    ask_json,
    flashcard_ids,
    functools,
    json,
    quote_position,
):
    def judge_card_ids(text: str, ids: list[str], context: str = "") -> list[dict]:
        selected = {i: flashcard_ids[i] for i in ids}
        listing = json.dumps(
            [
                {
                    "id": i,
                    "feature": c.feature,
                    "measure": c.measure,
                    "direction": c.direction,
                    "population": c.population,
                    "description": c.description,
                }
                for i, c in selected.items()
            ],
            ensure_ascii=False,
            indent=1,
        )
        prompt = (
            f"<context>\n{context}\n</context>\n\n"
            f"<flashcards>\n{listing}\n</flashcards>\n\n"
            f"<text>\n{text}\n</text>"
        )
        cards = []
        for entry in ask_json(FLASHCARD_SYSTEM_PROMPT, prompt).get("cards", []):
            card = selected.get(entry.get("id"))
            if card is None:
                continue
            evidence = entry.get("evidence", "")
            evidence_ok = bool(evidence) and quote_position(evidence, text) is not None
            verdict = (
                "present"
                if entry.get("verdict") == "present" and evidence_ok
                else "absent"
            )
            cards.append(
                {
                    "id": entry["id"],
                    "measure": card.measure,
                    "verdict": verdict,
                    "llm_verdict": entry.get("verdict"),
                    "evidence_ok": evidence_ok,
                    "evidence": evidence,
                    "reason": entry.get("reason", ""),
                }
            )
        return cards

    def flashcard_groups(size: int = 6) -> list[list[str]]:
        ordered = sorted(flashcard_ids, key=lambda i: flashcard_ids[i].measure)
        count = -(-len(ordered) // size)
        return [ordered[g::count] for g in range(count)]

    @functools.cache
    def analyze_by_groups(text: str, context: str = "", size: int = 6) -> list[dict]:
        return [
            card
            for group in flashcard_groups(size)
            for card in judge_card_ids(text, group, context)
        ]

    return analyze_by_groups, flashcard_groups


@app.cell
def _(analyze_by_groups, examples_df, flashcard_groups, mo, pd):
    _pair = examples_df.query("measure == 'repetitions' and pair == 1")
    experiment2_df = pd.DataFrame(
        [
            {"example": _row.id, "label": _row.label, **_card}
            for _row in _pair.itertuples()
            for _card in analyze_by_groups(_row.text, f"{_row.population}; {_row.task}")
        ]
    )
    mo.vstack(
        [
            mo.md(f"**Grupy fiszek:** {flashcard_groups()}"),
            mo.ui.table(
                experiment2_df, selection=None, wrapped_columns=["reason", "evidence"]
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Benchmark eksperymentu 2

    Wszystkie 50 tekstów pisanych (25 par, 11 fiszek; pary z cichymi przerwami są pominięte, bo to mowa). Każdy tekst ocenia wszystkie 12 fiszek w 2 grupach po 6.

    - **trafienie (tekst z cechą)**: fiszka docelowa ma werdykt `present`;
    - **fałszywy alarm (tekst bez cechy)**: fiszka docelowa ma werdykt `present`;
    - **para trafiona**: tekst z cechą trafiony i tekst bez cechy bez alarmu;
    - **szum**: odsetek werdyktów `present` na pozostałych 11 fiszkach.
    """)
    return


@app.cell
def _(analyze_by_groups, examples_df, pd):
    from concurrent.futures import ThreadPoolExecutor

    TARGET_CARD = {
        "L1": "F1",
        "LSC": "F2",
        "TNW": "F3",
        "density_index": "F4",
        "words_produced": "F5",
        "unfilled_pauses": "F6",
        "repetitions": "F7",
        "disfluencies": "F8",
        "wordcount": "F9",
        "ALD": "F10",
        "MATTR": "F11",
        "textual_cohesion": "F12",
    }

    _written = examples_df.query("modality == 'written'")
    with ThreadPoolExecutor(8) as _pool:
        _results = list(
            _pool.map(
                lambda r: analyze_by_groups(r.text, f"{r.population}; {r.task}"),
                _written.itertuples(),
            )
        )

    benchmark_df = pd.DataFrame(
        [
            {
                "example": _row.id,
                "measure": _row.measure,
                "pair": _row.pair,
                "label": _row.label,
                "target": _card["id"] == TARGET_CARD[_row.measure],
                **_card,
            }
            for _row, _cards in zip(_written.itertuples(), _results)
            for _card in _cards
        ]
    )
    benchmark_df
    return TARGET_CARD, benchmark_df


@app.cell
def _(benchmark_df, mo, pd):
    _target = benchmark_df[benchmark_df.target].assign(
        flagged=lambda d: d.verdict == "present"
    )
    _target["correct"] = _target.flagged == (_target.label == "present")
    _noise = benchmark_df[~benchmark_df.target]

    benchmark_summary = pd.DataFrame(
        {
            "trafienia (z cechą)": _target[_target.label == "present"]
            .groupby("measure")
            .flagged.mean(),
            "fałszywe alarmy (bez cechy)": _target[_target.label == "absent"]
            .groupby("measure")
            .flagged.mean(),
            "pary trafione": _target.groupby(["measure", "pair"])
            .correct.all()
            .groupby("measure")
            .mean(),
            "szum na innych fiszkach": _noise.assign(p=_noise.verdict == "present")
            .groupby("measure")
            .p.mean(),
        }
    ).round(2)

    _pairs = _target.groupby(["measure", "pair"]).correct.all()
    mo.vstack(
        [
            mo.md(
                f"**Teksty:** {benchmark_df.example.nunique()} · "
                f"**trafienia:** {_target[_target.label == 'present'].flagged.mean():.0%} · "
                f"**fałszywe alarmy:** {_target[_target.label == 'absent'].flagged.mean():.0%} · "
                f"**pary trafione:** {_pairs.sum()}/{len(_pairs)} · "
                f"**szum:** {(_noise.verdict == 'present').mean():.0%} · "
                f"**odrzucone cytaty:** {((benchmark_df.llm_verdict == 'present') & ~benchmark_df.evidence_ok).sum()}"
            ),
            mo.ui.table(benchmark_summary.reset_index(), selection=None),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Krok 1: miary liczone w kodzie

    Benchmark pokazał, że gpt-4o-mini nie ocenia miar ilościowych (MATTR, ALD, L1, liczba słów).
    Każda fiszka dostaje więc dwie informacje:

    - **`requires_computation`**: czy wynik fiszki to liczba, którą trzeba policzyć (tak/nie);
    - **`metric_key`**: która funkcja z rejestru `METRICS` ją liczy, albo `None`, gdy z samego tekstu pisanego się nie da.

    `decision` mówi, kto rozstrzyga: `kod`, `kod + LLM` (kod liczy, LLM ocenia, czy to cecha, np. czy powtórzenie było niezamierzone) albo `brak danych`.
    Na razie przypisanie jest ręczne dla 12 fiszek; pipeline może je proponować później.
    Normy (korpus odniesienia, percentyle) to osobny krok — bez nich sama liczba nie mówi „więcej” ani „mniej”.
    """)
    return


@app.cell
def _():
    import re
    from collections.abc import Callable
    from dataclasses import dataclass

    WORD_RE = re.compile(r"[a-ząćęłńóśźż]+")
    # Written self-corrections ("w prawo, znaczy w lewo", "a nie, najpierw", "sorry").
    REPAIR_RE = re.compile(
        r"(,\s*znaczy\b|\ba nie,|\bsorry\b|\btfu\b|\bczekaj\b|\bpoprawka\b)",
        re.IGNORECASE,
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
    # Pronouns, adverbs, determiners and coordinating conjunctions (Frontiers 2025, cohesion score).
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

    def tokenize(text: str) -> list[str]:
        return WORD_RE.findall(text.lower())

    def sga_windows(
        words: list[str], size: int = 30, step: int = 15
    ) -> list[list[str]]:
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
        for a, b in zip(words, words[1:]):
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

    def word_count(text: str) -> float:
        return len(tokenize(text))

    def l1_sga(text: str) -> float:
        wins = sga_windows(tokenize(text))
        return sum(sum(a == b for a, b in zip(w, w[1:])) for w in wins) / len(wins)

    def lsc_sga(text: str) -> float:
        wins = sga_windows(tokenize(text))
        return sum(largest_scc(w) for w in wins) / len(wins)

    def mattr50(text: str, window: int = 50) -> float:
        words = tokenize(text)
        if len(words) < window:
            return len(set(words)) / len(words)
        ratios = [
            len(set(words[i : i + window])) / window
            for i in range(len(words) - window + 1)
        ]
        return sum(ratios) / len(ratios)

    def ald(text: str, seg: int = 50) -> float:
        words = tokenize(text)
        segs = [words[i : i + seg] for i in range(0, len(words), seg)]
        if len(segs) > 1 and len(segs[-1]) < seg // 2:
            _last = segs.pop()
            segs[-1] = segs[-1] + _last
        return sum(
            sum(w not in FUNCTION_WORDS for w in s) / len(s) for s in segs
        ) / len(segs)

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
        note: str = ""

    METRICS = {
        "word_count": MetricSpec(
            "liczba słów",
            word_count,
            "N = liczba tokenów-słów",
            "Coelho 2021 (TNW), Engelhardt 2011, Frontiers 2025 (eq. 1)",
            1,
            "wierna",
            "Wartość zależy od zadania i długości wypowiedzi; bez normy nie ma kierunku.",
        ),
        "l1_sga": MetricSpec(
            "pętle jednego węzła (L1)",
            l1_sga,
            "średnia po oknach 30 słów (50% nakładki) liczby krawędzi słowo→to samo słowo",
            "Coelho 2021 (SpeechGraphs)",
            30,
            "przybliżenie",
            "SpeechGraphs nie jest odtworzony 1:1 (tokenizacja, liczenie pętli).",
        ),
        "lsc_sga": MetricSpec(
            "największa silnie spójna składowa (LSC)",
            lsc_sga,
            "średnia po oknach 30 słów rozmiaru największej SCC grafu słów",
            "Coelho 2021 (SpeechGraphs)",
            30,
            "przybliżenie",
            "Jak L1; LSC rośnie z liczbą powrotów do tych samych słów.",
        ),
        "mattr50": MetricSpec(
            "MATTR(50)",
            mattr50,
            "średnia TTR = V_i / 50 w przesuwnym oknie 50 tokenów",
            "Frontiers 2025 (eq. 2), Covington & McFall 2010",
            50,
            "wierna",
            "Bez lematyzacji: polska fleksja zawyża liczbę typów.",
        ),
        "ald": MetricSpec(
            "średnia gęstość leksykalna (ALD)",
            ald,
            "średnia po segmentach (słowa treściowe / wszystkie słowa)",
            "Frontiers 2025 (eq. 3)",
            50,
            "przybliżenie",
            "Słowa treściowe z listy słów funkcyjnych zamiast tagera POS (udpipe).",
        ),
        "repetitions_per100": MetricSpec(
            "powtórzenia na 100 słów",
            repetitions_per100,
            "100 × (bezpośrednie powtórzenia słowa lub 2 słów) / N",
            "Engelhardt 2011",
            1,
            "przybliżenie",
            "Kod nie wie, czy powtórzenie było niezamierzone (Engelhardt liczył tylko takie).",
        ),
        "disfluencies_per100": MetricSpec(
            "dysfluencje na 100 słów",
            disfluencies_per100,
            "100 × (powtórzenia + naprawy) / N",
            "Engelhardt 2011",
            1,
            "przybliżenie",
            "W tekście pisanym brak pauz wypełnionych i cichych; naprawy z wyrażeń regularnych.",
        ),
        "cohesion_per100": MetricSpec(
            "środki spójności na 100 słów",
            cohesion_per100,
            "100 × (zaimki + przysłówki + określniki + spójniki współrzędne) / N",
            "Frontiers 2025 (eq. 4)",
            1,
            "przybliżenie",
            "Frontiers liczy surową sumę z 3 narracji; tu na 100 słów, bo długość tekstów się różni.",
        ),
    }
    return (METRICS,)


@app.cell
def _(METRICS, flashcard_ids, pd):
    CARD_METRICS = {
        "F1": (True, "l1_sga", "kod", ""),
        "F2": (True, "lsc_sga", "kod", ""),
        "F3": (True, "word_count", "kod", ""),
        "F4": (
            True,
            None,
            "brak danych",
            "Gęstość grafu jąder fabuły (Frog, where are you?): wymaga ręcznej anotacji fabuły i tego samego zadania.",
        ),
        "F5": (True, "word_count", "kod", ""),
        "F6": (
            True,
            None,
            "brak danych",
            "Przerwy > 1 s wymagają nagrania z czasami; tekst pisany ich nie ma.",
        ),
        "F7": (
            True,
            "repetitions_per100",
            "kod + LLM",
            "Kod liczy powtórzenia, LLM ocenia, czy były niezamierzone.",
        ),
        "F8": (
            True,
            "disfluencies_per100",
            "kod + LLM",
            "Z tekstu pisanego tylko powtórzenia i naprawy.",
        ),
        "F9": (True, "word_count", "kod", ""),
        "F10": (True, "ald", "kod", ""),
        "F11": (True, "mattr50", "kod", ""),
        "F12": (True, "cohesion_per100", "kod", ""),
    }

    card_metrics_df = pd.DataFrame(
        [
            {
                "id": _id,
                "measure": flashcard_ids[_id].measure,
                "direction": flashcard_ids[_id].direction,
                "population": flashcard_ids[_id].population,
                "requires_computation": "tak" if _needs else "nie",
                "metric_key": _key,
                "decision": _decision,
                "fidelity": METRICS[_key].fidelity if _key else "",
                "min_words": METRICS[_key].min_words if _key else None,
                "note": _note or (METRICS[_key].note if _key else ""),
            }
            for _id, (_needs, _key, _decision, _note) in CARD_METRICS.items()
        ]
    )
    card_metrics_df
    return (CARD_METRICS,)


@app.cell
def _(CARD_METRICS, METRICS, TARGET_CARD, examples_df, flashcard_ids, mo, pd):
    _written = examples_df[examples_df.modality == "written"]
    examples_metrics_df = _written[["id", "measure", "pair", "label"]].assign(
        **{
            _key: _written.text.map(_spec.compute).round(3)
            for _key, _spec in METRICS.items()
        }
    )

    _rows = []
    for (_measure, _pair), _g in examples_metrics_df.groupby(["measure", "pair"]):
        _card = TARGET_CARD[_measure]
        _key = CARD_METRICS[_card][1]
        if _key is None:
            continue
        _present = _g[_g.label == "present"][_key].iloc[0]
        _absent = _g[_g.label == "absent"][_key].iloc[0]
        _more = flashcard_ids[_card].direction == "more"
        _rows.append(
            {
                "measure": _measure,
                "pair": _pair,
                "card": _card,
                "metric_key": _key,
                "present": _present,
                "absent": _absent,
                "ok": bool(_present > _absent if _more else _present < _absent),
            }
        )
    metric_check_df = pd.DataFrame(_rows)

    mo.vstack(
        [
            mo.md(
                f"**Kod rozdziela {metric_check_df.ok.sum()}/{len(metric_check_df)} par** "
                "(LLM w benchmarku: 7/25). Uwaga: pary były budowane i sprawdzane tymi samymi "
                "miarami (`measure.py`), więc to test poprawności funkcji, a nie dowód skuteczności."
            ),
            metric_check_df,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
