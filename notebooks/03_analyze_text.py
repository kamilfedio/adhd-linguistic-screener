import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell
def _():
    import csv
    import html

    import marimo as mo
    import pandas as pd
    from adhd_screener.analysis import analyze
    from adhd_screener.metrics import METRICS, NORM_MIN_WORDS
    from adhd_screener.norm import count_cutoff, load_norm, load_null, observed
    from adhd_screener.render import highlight_html, legend_html
    from adhd_screener.report import build_report
    from adhd_screener.schemas import FlashcardSchema
    from pathlib import Path

    return (
        FlashcardSchema,
        METRICS,
        NORM_MIN_WORDS,
        Path,
        analyze,
        build_report,
        count_cutoff,
        csv,
        highlight_html,
        html,
        legend_html,
        load_norm,
        load_null,
        mo,
        observed,
        pd,
    )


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
    ## Analiza tekstu: `analyze()` (obecna metoda)

    Miary liczy kod (`adhd_screener.metrics.METRICS`), a `analyze()` porównuje je z normą (proxy z recenzji PolEmo 2.0) jednym testem jednostronnym na fiszkę, w kierunku fiszki, na ogonie 2,5%. Fiszki łączą się z funkcjami po nazwie (`card_key`). Wynik to status każdej fiszki, odchylenia bez fiszki, kontekst (liczba słów, ALD) oraz *base rate*: jaki odsetek tekstów referencyjnych ma co najmniej tyle odchyleń.

    Notebook **nie używa LLM**. Fiszki pochodzą z zrecenzowanego zestawu `docs/flashcards_review.csv` (13 fiszek z 5 artykułów). Pipeline fiszek i historyczny eksperyment „sam LLM” są w `04_llm_only_experiment.py`.
    """)
    return


@app.cell
def _(FlashcardSchema, Path, csv):
    def _load_review_cards() -> list[FlashcardSchema]:
        cards = []
        for row in csv.DictReader(Path("docs/flashcards_review.csv").open()):
            metric_id = row["measure"].rsplit("(", 1)[-1].rstrip(") ")
            cards.append(
                FlashcardSchema(
                    feature=row["feature"],
                    measure=row["measure"],
                    direction=row["direction"],
                    population=row["population"],
                    description=row["description"],
                    quotes=[row["quotes"]],
                    metric_id=metric_id,
                )
            )
        return cards

    review_cards = _load_review_cards()
    return (review_cards,)


@app.cell
def _(Path, load_norm, load_null):
    norm = load_norm(Path("data/norms/polemo.json"))
    null = load_null(Path("data/norms/polemo_null.json"))
    return norm, null


@app.cell
def _(examples_df, mo):
    _labels = {
        f"{_r.id} ({_r.label})": _r.id
        for _r in examples_df.itertuples()
        if _r.modality == "written"
    }
    example_pick = mo.ui.dropdown(
        options=_labels,
        value="L1-1-present (present)" if "L1-1-present (present)" in _labels else next(iter(_labels)),
        label="Przykład (pisany)",
    )
    custom_text = mo.ui.text_area(
        label="Własny tekst (jeśli niepusty, zastępuje przykład)",
        rows=8,
        full_width=True,
    )
    population_pick = mo.ui.dropdown(
        options={"adult": "adult", "kids": "kids"},
        value="adult",
        label="Populacja fiszek",
    )
    mo.vstack([mo.hstack([example_pick, population_pick]), custom_text])
    return custom_text, example_pick, population_pick


@app.cell
def _(
    analyze,
    custom_text,
    example_pick,
    examples_df,
    norm,
    null,
    population_pick,
    review_cards,
):
    _row = examples_df[examples_df.id == example_pick.value].iloc[0]
    selected_text = custom_text.value.strip() or _row.text
    selected_info = (
        "własny tekst"
        if custom_text.value.strip()
        else f"{_row.id}: miara {_row.measure}, etykieta {_row.label}"
    )
    report = analyze(
        selected_text, review_cards, norm, null, population_pick.value
    )
    return report, selected_info, selected_text


@app.cell
def _(METRICS, NORM_MIN_WORDS, count_cutoff, html, norm, observed):
    STATUS_STYLE = {
        "deviation": (
            "odchylenie",
            "#c0392b",
            "wartość poza ogonem referencji w kierunku fiszki",
        ),
        "in_range": ("w normie", "#27ae60", "wartość w zakresie referencji"),
        "not_checked": ("niesprawdzona", "#7f8c8d", "powód w ostatniej kolumnie"),
    }
    REASON = {
        "context_only": "brak normy dla tego rejestru: tylko pokazana",
        "too_short": f"mniej niż {NORM_MIN_WORDS} słów: nic nie jest testowane",
        "untestable": "fiszka „mniej” na mierze liczonej: licznik nie spada poniżej 0",
        "speech_only": "miara dotyczy mowy, nie tekstu pisanego",
        "needs_annotation": "wymaga ręcznej adnotacji",
        "awaiting_llm": "brak funkcji w rejestrze; do oceny przez warstwę LLM",
    }
    DIRECTION_PL = {"more": "więcej", "less": "mniej"}

    def badge(status: str) -> str:
        # the batch stores the not_checked reason in place of the status
        label, color, why = STATUS_STYLE.get(
            status, (*STATUS_STYLE["not_checked"][:2], REASON.get(status, ""))
        )
        return (
            f'<span title="{why}" style="background:{color};color:#fff;'
            f"padding:2px 8px;border-radius:10px;font-size:0.85em;"
            f'white-space:nowrap">{label}</span>'
        )

    def fmt(x: float | None, digits: int = 2) -> str:
        return "—" if x is None else f"{x:.{digits}f}".rstrip("0").rstrip(".")

    def test_cell(item, text: str, n_words: int) -> str:
        """Observed value against the cutoff, as it is tested."""
        if item.metric_key is None or item.value is None:
            return "—"
        tail = norm.tails[item.metric_key]
        x = observed(item.metric_key, text, item.value)
        if METRICS[item.metric_key].context_only:
            return f"{fmt(x)} (bez progu)"
        if item.card.direction == "more":
            return f"{fmt(x)} &gt; {fmt(count_cutoff(tail, n_words, norm.alpha))}"
        return f"{fmt(x)} &lt; {fmt(tail.low)}"

    def status_table(rep, text: str) -> str:
        head = (
            "<tr>"
            + "".join(
                f"<th style='text-align:left;padding:4px 8px'>{h}</th>"
                for h in (
                    "Fiszka",
                    "Funkcja",
                    "Kier.",
                    "Pop.",
                    "Status",
                    "Wartość",
                    "Test: obserwowane vs próg",
                    "Percentyl",
                    "Powód",
                )
            )
            + "</tr>"
        )
        rows = []
        for it in rep.items:
            key = it.metric_key
            cells = [
                html.escape(it.card.measure),
                METRICS[key].name if key else "—",
                DIRECTION_PL[it.card.direction],
                html.escape(it.card.population),
                badge(it.status),
                fmt(it.value),
                test_cell(it, text, rep.n_words),
                "—" if it.percentile is None else f"P{it.percentile:.0f}",
                REASON.get(it.reason or "", STATUS_STYLE[it.status][2]),
            ]
            weight = "font-weight:600;" if it.status == "deviation" else ""
            rows.append(
                f"<tr style='{weight}border-top:1px solid rgba(128,128,128,.3)'>"
                + "".join(
                    f"<td style='padding:4px 8px;vertical-align:top'>{c}</td>"
                    for c in cells
                )
                + "</tr>"
            )
        return (
            "<table style='border-collapse:collapse;font-size:0.9em;width:100%'>"
            + head
            + "".join(rows)
            + "</table>"
        )

    return badge, fmt, status_table


@app.cell
def _(METRICS, fmt, mo, report, selected_info, selected_text, status_table):
    _context = ", ".join(
        f"{METRICS[c.metric_key].name} = {fmt(c.value)} (P{c.percentile:.0f})"
        for c in report.context
    )
    _unmatched = [
        f"- **{METRICS[u.metric_key].name}** ({u.phenomenon}, {u.direction}): "
        f"wartość {fmt(u.value)}, P{u.percentile:.0f}. Żadna aktywna fiszka nie "
        "nazywa tego kierunku, więc to nie jest wynik."
        for u in report.unmatched_deviations
    ]
    _short = (
        "\n\n> Tekst krótszy niż norma (60 słów): żadna miara nie jest testowana."
        if report.n_words < 60
        else "\n\n> Tekst poniżej 100 słów: ogon „mniej” LSC jest tu zawyżony (zob. ograniczenia)."
        if report.n_words < 100
        else ""
    )
    mo.vstack(
        [
            mo.md(
                f"**Tekst:** {selected_info} · **{report.n_words} słów**\n\n"
                f"**Podsumowanie:** {report.base_rate_note}\n\n"
                f"**Kontekst (nie liczony):** {_context or 'brak'}{_short}"
            ),
            mo.Html(status_table(report, selected_text)),
            mo.md(
                "**Odchylenia bez fiszki:**\n" + "\n".join(_unmatched)
                if _unmatched
                else "_Brak odchyleń w kierunku, którego nie nazywa żadna fiszka._"
            ),
        ]
    )
    return


@app.cell
def _(highlight_html, legend_html, mo, report, selected_text):
    mo.vstack(
        [
            mo.md(
                "**Tekst z zaznaczonymi odchyleniami.** Podświetlone są tylko ślady "
                "fiszek ze statusem *odchylenie*; najedź na zaznaczenie, żeby zobaczyć "
                "miarę. Okna to przybliżona atrybucja (najbardziej skrajne okno miary), "
                "nie przyczyna."
            ),
            mo.Html(legend_html()),
            mo.Html(highlight_html(selected_text, report.highlights))
            if report.highlights
            else mo.md(
                "_Brak odchyleń do zaznaczenia w tym tekście, więc nic nie jest "
                "podświetlone. Wybierz przykład `L1-1-present` albo "
                "`repetitions-1-present`._"
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Raport formalny

    `adhd_screener.report.build_report(text, cards, norm, null, population, source)` uruchamia `analyze()` na dowolnym tekście i zwraca gotowy dokument HTML dla klinicysty: podsumowanie z *base rate*, tekst z zaznaczonymi fragmentami, fiszki z odchyleniem (z cytatem źródłowym), tabelę pomiarów, kontekst i fiszki niesprawdzone oraz ograniczenia. Notebook tylko go wyświetla (eksperyment); dokument jest w `src/`.
    """)
    return


@app.cell
def _(
    build_report,
    mo,
    norm,
    null,
    population_pick,
    review_cards,
    selected_info,
    selected_text,
):
    report_page = build_report(
        selected_text,
        review_cards,
        norm,
        null,
        population_pick.value,
        source=selected_info,
    )
    mo.vstack(
        [
            mo.download(
                data=report_page.encode("utf-8"),
                filename="raport_analizy.html",
                mimetype="text/html",
                label="Pobierz raport (.html)",
            ),
            mo.iframe(report_page, height="900px"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Przykłady parami: czy `analyze()` odróżnia tekst z cechą od tekstu bez cechy?

    Dla każdej pary z `examples.jsonl` bierzemy fiszkę tej miary (po `metric_id`) i analizujemy osobno tekst z cechą (`present`) i bez (`absent`). Para jest **trafiona**, gdy `present` daje odchylenie, a `absent` nie. Pary, w których fiszka nie jest testowalna (kontekst, mowa, adnotacja), są pokazane, ale nie liczone.
    """)
    return


@app.cell
def _(analyze, badge, examples_df, mo, norm, null, pd, review_cards):
    _by_id = {c.metric_id.casefold(): c for c in review_cards}
    _rows = []
    for _r in examples_df.itertuples():
        _card = _by_id[_r.measure.casefold()]
        _item = analyze(_r.text, [_card], norm, null).items[0]
        _rows.append(
            {
                "measure": _r.measure,
                "pair": _r.pair,
                "label": _r.label,
                "status": _item.reason or _item.status,
                "percentile": _item.percentile,
            }
        )
    _long = pd.DataFrame(_rows)
    _wide = _long.pivot(
        index=["measure", "pair"], columns="label", values=["status", "percentile"]
    ).reset_index()
    _wide.columns = [f"{a}_{b}".strip("_") for a, b in _wide.columns]
    _wide = _wide.rename(
        columns={
            "status_present": "present",
            "status_absent": "absent",
            "percentile_present": "p_pct",
            "percentile_absent": "a_pct",
        }
    )
    _wide["testable"] = _wide.present.isin(["deviation", "in_range"])
    _wide["hit"] = _wide.testable & (_wide.present == "deviation") & (_wide.absent != "deviation")
    _wide["verdict"] = [
        "—" if not _t else ("trafiona" if _h else "chybiona")
        for _t, _h in zip(_wide.testable, _wide.hit, strict=True)
    ]
    pair_df = _wide
    _testable = pair_df[pair_df.testable]
    _tbl = (
        "<table style='border-collapse:collapse;font-size:0.9em'><tr>"
        + "".join(
            f"<th style='text-align:left;padding:4px 8px'>{h}</th>"
            for h in ("Miara", "Para", "Tekst z cechą", "Tekst bez cechy", "Wynik")
        )
        + "</tr>"
        + "".join(
            "<tr style='border-top:1px solid rgba(128,128,128,.3)'>"
            + "".join(
                f"<td style='padding:4px 8px'>{c}</td>"
                for c in (
                    _p.measure,
                    _p.pair,
                    badge(_p.present) + (f" P{_p.p_pct:.0f}" if _p.p_pct == _p.p_pct else ""),
                    badge(_p.absent) + (f" P{_p.a_pct:.0f}" if _p.a_pct == _p.a_pct else ""),
                    _p.verdict,
                )
            )
            + "</tr>"
            for _p in pair_df.sort_values(["testable", "measure", "pair"], ascending=[False, True, True]).itertuples()
        )
        + "</table>"
    )
    pair_summary = {
        "pairs": len(pair_df),
        "testable": len(_testable),
        "present_dev": int((_testable.present == "deviation").sum()),
        "absent_dev": int((_testable.absent == "deviation").sum()),
        "hits": int(_testable.hit.sum()),
    }
    mo.vstack(
        [
            mo.md(
                f"**Pary:** {pair_summary['pairs']} · testowalne: "
                f"{pair_summary['testable']} · tekst z cechą z odchyleniem: "
                f"**{pair_summary['present_dev']}/{pair_summary['testable']}** · "
                f"tekst bez cechy z odchyleniem: **{pair_summary['absent_dev']}/"
                f"{pair_summary['testable']}** · pary trafione: {pair_summary['hits']}"
            ),
            mo.Html(_tbl),
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Ograniczenia (uczciwie)

    - **Norma to proxy.** Pochodzi z recenzji PolEmo 2.0 (lekarze i hotele, 60–300 słów, n = 5868), a nie z grupy kontrolnej piszącej w czacie. *Base rate* jest więc odsetkiem *recenzji*; dla czatu jest nieznany (na typowych tekstach syntetycznych ALD, spójność i LSC wypadają poza pasmem znacznie częściej niż 2,5%).
    - **Fałszywe alarmy.** Przy zestawie 8 fiszek ok. **7,6%** zwykłych tekstów ma co najmniej jedno odchylenie (held-out PolEmo). Odchylenie to sygnał do przeglądu przez klinicystę, nie diagnoza.
    - **Ewaluacja jest kołowa.** Pary przykładowe powstały tymi samymi miarami (te same regexy i liczniki), więc trafienia L1, powtórzeń i dysfluencji nie dowodzą trafności. MATTR, LSC i spójność nie sięgają ogona, a liczba słów i ALD to tylko kontekst.
    - **Gatunek i długość (LSC „mniej”).** Na zwykłej prozie LSC „mniej” sam zgłosił odchylenie w 4 z 30 neutralnych tekstów po 109–152 słów (13%) i w 6 z 30 przy 66–79 słowach (20%), wobec 2,4% w normie PolEmo. Próba mała i jednego autora (`docs/verification_notebooks_2026-11-05.md`). Najsłabszy jest dolny kraniec zakresu 60–300 słów. To ten sam efekt gatunku co na czacie, nie błąd implementacji; wyniku LSC „mniej” krótkiego tekstu nie należy czytać jako sygnału bez normy ludzkiej.
    - **Fałszywe trafienia leksykalne.** „ha ha ha” liczy się jako powtórzenie, „znaczy” jako naprawa; to ma rozstrzygać warstwa LLM (jeszcze niezbudowana).
    - **To nie jest zwalidowane narzędzie do przesiewu ADHD.** Potrzebne są teksty ludzi (10–30 od wolontariuszy) i norma czatu.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Historyczny eksperyment, w którym fiszki ocenia sam LLM (36% trafień, 8% fałszywych alarmów), jest w `notebooks/04_llm_only_experiment.py`.
    """)
    return


if __name__ == "__main__":
    app.run()
