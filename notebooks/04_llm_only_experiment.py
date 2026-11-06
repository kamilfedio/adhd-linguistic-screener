import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell
def _():
    import json

    import marimo as mo
    import pandas as pd
    from adhd_screener.clients import LLMClient
    from adhd_screener.config import Config
    from adhd_screener.pipelines import ExtractionContext, FlashcardPipeline
    from adhd_screener.services import DocumentChunker, DocumentLoader
    from pathlib import Path

    return (
        Config,
        DocumentChunker,
        DocumentLoader,
        ExtractionContext,
        FlashcardPipeline,
        LLMClient,
        Path,
        json,
        mo,
        pd,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Historyczny eksperyment: ocena fiszek samym LLM

    To **wynik historyczny, nie obecna metoda** (obecną pokazuje `03_analyze_text.py`). Model dostawał tekst i fiszki i sam decydował o obecności cechy. Benchmark: **36% trafień, 8% fałszywych alarmów**. gpt-4o-mini nie ocenia miar ilościowych (MATTR, ALD, L1, liczba słów), dlatego miary liczy teraz kod, a LLM ma ewentualnie oceniać tylko kandydatów (warstwa zaprojektowana, niezbudowana).

    Uwaga: `TARGET_CARD` (F1…F12) zależy od kolejności fiszek zwróconych przez pipeline, który jest niedeterministyczny, więc wynik 36% / 8% nie jest w pełni odtwarzalny. Komórki wołają model i ruszają po kliknięciu przycisku.
    """)
    return


@app.cell
def _(Path):
    path1 = Path("data/raw/coelho_et_al_2021.md")
    path2 = Path("data/raw/coelho_et_al_2018.md")
    path3 = Path("./data/raw/engelhardt_et_al_2011.md")
    path4 = Path("./data/raw/frontiers_2025.md")
    path5 = Path("./data/raw/hill_et_al_2025.md")
    return path1, path2, path3, path4, path5


@app.cell
def _(mo):
    run_llm = mo.ui.run_button(
        label="Uruchom pipeline i eksperymenty (wymaga LLM i .env)"
    )
    mo.vstack(
        [
            mo.md(
                "**Pipeline fiszek i eksperymenty LLM-only** wołają model, "
                "więc ruszają dopiero po kliknięciu."
            ),
            run_llm,
        ]
    )
    return (run_llm,)


@app.cell
def _(
    Config,
    DocumentChunker,
    DocumentLoader,
    FlashcardPipeline,
    LLMClient,
    mo,
    run_llm,
):
    mo.stop(not run_llm.value, mo.md("_Pipeline nie uruchomiony._"))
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
                **card.model_dump(exclude={"quotes"}),
                "quotes": "\n\n".join(card.quotes),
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
                    "quotes",
                    "population",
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
def _(pd):
    examples_df = pd.read_json(
        "data/datasets/flashcard_examples/examples.jsonl", lines=True
    )
    return (examples_df,)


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


if __name__ == "__main__":
    app.run()
