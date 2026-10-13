import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell
def _():
    import json
    import re
    import sys
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    from loguru import logger

    from adhd_screener.clients import EmbeddingsClient, LLMClient
    from adhd_screener.config import Config
    from adhd_screener.pipelines.utils import (
        canonical_rule_name,
        extract_json_content,
        is_literature_review_attribution,
    )
    from adhd_screener.services import DocumentChunker, DocumentLoader

    logger.remove()
    logger.add(sys.stderr, level="DEBUG")
    return (
        Config,
        DocumentChunker,
        DocumentLoader,
        LLMClient,
        Path,
        canonical_rule_name,
        extract_json_content,
        is_literature_review_attribution,
        json,
        mo,
        pd,
        re,
    )


@app.cell
def _(Config, DocumentLoader, LLMClient):
    config = Config()

    document_loader = DocumentLoader(
        save_path=config.document_loader.save_path,
        save_raw_path=config.document_loader.raw_path,
    )
    llm = LLMClient(
        url=config.open_ai.url,
        api_key=config.open_ai.api_key.get_secret_value(),
        model=config.open_ai.model,
        max_completion_tokens=8192,
    )
    return document_loader, llm


@app.cell
def ask_llm_cached(llm, mo):
    @mo.cache
    def ask_llm(
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        return llm.ask(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
            disable_thinking=disable_thinking,
        )

    return (ask_llm,)


@app.cell
def _(Path, mo):
    _raw = sorted(Path("data/cleaned").glob("*.md"))
    file_picker = mo.ui.dropdown(
        options={p.name: str(p) for p in _raw},
        value=_raw[0].name if _raw else None,
        label="Raw file",
    )

    mo.vstack([file_picker])
    return (file_picker,)


@app.cell
def _(Path, document_loader, file_picker):
    loaded_file = document_loader.load(Path(file_picker.value))
    return (loaded_file,)


@app.cell
def _(DocumentChunker, loaded_file, mo, pd):
    _chunker = DocumentChunker(max_chars=3000, overlap_sentences=3)

    chunked = _chunker.chunk(loaded_file)

    chunks_df = pd.DataFrame(
        {
            "index": c.index,
            "chars": len(c.text),
            "preview": c.text,
        }
        for c in chunked
    )
    mo.vstack([mo.md(f"**Chunks:** {len(chunked)}"), mo.ui.table(chunks_df)])
    return (chunked,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Mamy zdefiniowane chunki. W pierwszej kolejności powinniśmy okreslić co każdy chunk reprezentuje i wyciągnąć ogólną zasadę z każdego który coś ma. Możemy do tego użyć poprzedniego podejścia i promptu, ale prompt daje:
    - measure - co dokładnie mierzymy, np. liczba pętli w grafie
    - direction - więcej mniej
    - population - nastolatki, dorośli
    - description - opis podjętej decyzji
    _source_fragment_ dodajemy ręcznie w postaci czystego _chunka_, jego _id_ i _file_name_, z którego pochodzi.

    Następnie kolejny request będzie pytał o kategorię. Warto sprawdzić dwa podejścia:
    - JEV-like - model zwraca a,b,c.., bierzemy log-probs i sprawdzamy. Eksperymentalnie threshold
    - LLM - zwraca nazwę kategorii i tyle

    Później się pomyśli jeśli chodzi o głębokość i jak definiować o co chodzi.
    """)
    return


@app.cell
def metric_glossary(ask_llm, chunked, extract_json_content, json, mo, pd):
    _glossary_prompt = """
    You are a medical linguistics specialist. You read a fragment of a scientific paper about language/speech in ADHD.

    TASK: list every linguistic or speech measure that the fragment DEFINES or NAMES.
    You also get the list of measures already found in earlier fragments. If a measure is already known, reuse its `id` exactly
    and add only names it has in this fragment. Otherwise create a new entry. If there are no measures, return {"metrics": []}.

    ONE ENTRY PER VARIABLE:
    - Every separately counted or tested variable is its own measure. A subtype is never an alias of its category:
      "filled pauses", "unfilled pauses", "repetitions" and "repairs" are four measures, separate from "disfluencies".
    - aliases are ONLY other names of exactly the same variable: abbreviation, full name, spelling variants, a name like "loops of one node (L1)".
      A shared descriptive label that covers several measures ("short-range recurrences" for L1 and RE, "fluency") is NOT an alias.
    - A measure is a quantity the study computed or rated for each participant (a count, rate, score, graph attribute).
      NOT measures (skip): general abilities and constructs (narrative discourse, cohesion, connectedness, verbosity, language skills),
      labels for groups of measures ("speech graph attributes", "short-range recurrences"), statistical tests and analyses (MANOVA, correlation), data transforms, tasks (story retelling),
      theories and principles, questionnaires and symptom scales (ASRS, Conners, BDI, IQ), broad domains ("language production").
    - Do not invent names that are not in the fragment.

    FIELDS:
    - id: a short canonical id - the abbreviation if the paper uses one (e.g. "MLU"), otherwise a short English snake_case name.
    - aliases: all English names of this variable used in the fragment.
    - name_pl: Polish name of the measure.
    - what_pl: Polish, plain language, the object that follows "Mierzono ..." (accusative) - do NOT start with a verb ("liczono", "mierzono"): what is counted in the speech or text, in which unit,
      and how it is normalised (per word, per 100 words, per utterance, mean over 30-word windows...) if the paper says so.
      Explain technical constructs in words a clinician understands, e.g. for a word graph:
      "średnią liczbę bezpośrednich powtórzeń tego samego słowa (pętli jednego węzła w grafie słów), liczoną w oknach po 30 słów".
    - phenomenon_pl: Polish, the observable speech phenomenon in plain words, WITHOUT direction (no "więcej", "mniej", "obniżona"),
      e.g. "bezpośrednie powtarzanie tych samych słów", "przerwy ciche w mowie", "długość wypowiedzi".

    OUTPUT: raw valid JSON, no markdown:
    {"metrics": [{"id": ..., "aliases": [...], "name_pl": ..., "what_pl": ..., "phenomenon_pl": ...}]}
    """

    def norm_metric_name(name: str) -> str:
        _words = name.casefold().replace("_", " ").replace("-", " ").split()
        return " ".join(_w.removesuffix("s") for _w in _words)

    glossary: dict[str, dict] = {}
    alias_to_id: dict[str, str] = {}
    for _chunk in chunked:
        _known_list = "\n".join(
            f"- {_id}: {', '.join(_m['aliases'])}" for _id, _m in glossary.items()
        )
        _content = ask_llm(
            prompt=f"Known measures:\n{_known_list or '(none)'}\n\nFragment:\n'{_chunk.text}'",
            system_prompt=_glossary_prompt,
            temperature=0.0,
            max_completion_tokens=8192,
            disable_thinking=False,
        )
        for _m in json.loads(extract_json_content(_content))["metrics"]:
            _m["id"] = alias_to_id.get(norm_metric_name(_m["id"]), _m["id"])
            _names = {norm_metric_name(_n) for _n in [_m["id"], *_m["aliases"]]}
            _names = {_n for _n in _names if alias_to_id.get(_n, _m["id"]) == _m["id"]}
            if _m["id"] in glossary:
                glossary[_m["id"]]["aliases"] = sorted(
                    set(glossary[_m["id"]]["aliases"]) | _names
                )
            else:
                glossary[_m["id"]] = {**_m, "aliases": sorted(_names)}
            for _n in _names:
                alias_to_id[_n] = _m["id"]

    mo.vstack(
        [
            mo.md(f"**Glossary:** {len(glossary)} metrics"),
            mo.ui.table(pd.DataFrame(glossary.values())),
        ]
    )
    return (glossary,)


@app.cell
def label_statements(
    ask_llm,
    chunked,
    extract_json_content,
    glossary: dict[str, dict],
    json,
    loaded_file,
    mo,
    pd,
    re,
):
    _label_prompt = """
    You are a medical linguistics specialist. You read a fragment of a scientific paper about language/speech in ADHD.
    You also get the list of MEASURES of this paper (id: names).

    TASK: list EVERY sentence in the fragment that links a linguistic or speech measure to ADHD (symptoms, diagnosis or group), and label it.
    Include hypotheses, citations of prior work, definitions and null results too - they must be labelled, not skipped.
    Skip sentences that do not mention any linguistic/speech measure in relation to ADHD.
    Questionnaires and symptom scales (e.g. ASRS, Conners, BDI, STAI, IQ tests) are NOT linguistic measures - skip sentences about them.
    If there are none, return {"statements": []}.

    FIELDS (write `quote` first):
    - quote: ONE whole sentence copied character by character from the fragment. Keep citations, statistics and the sentence subject
      ("Their results showed that ..."). Never shorten, combine or rephrase sentences.
    - statement_type:
      - result: a finding of THIS study, stated as observed ("was correlated", "we found", "was higher in the ADHD group").
      - hypothesis: a prediction or aim ("we hypothesized", "we predicted", "we expected", "aimed to", "we examined whether").
      - speculation: interpretation or possibility ("may", "might", "could", "suggest", "one could expect", "it seems reasonable"),
        also when it starts with "our results" or "our findings" ("our results suggest that ..." is speculation).
      A result must report the direction of a specific measure. Summaries of the study's contribution or of broad problems
      ("ADHD symptoms are associated with narrative discourse problems") are not results of a measure - use metric_id "other".
      - prior_work: a finding of OTHER studies, also when stated with "showed"/"found": citations like [12] or (Smith, 2010),
        "previous studies", "Their results", "that study", "Author (year) found".
      - method_definition: what a measure is or which measures were computed ("Parameters were...", "X is a measure of...").
    - effect: increased (measure is higher with more ADHD symptoms / in the ADHD group), decreased (lower),
      no_significant_difference (no correlation / no difference / not significant / only marginal or a trend / p > .05).
      The effect is about the measure in `metric_id`: "lower connectedness (as indicated by higher L1)" -> L1 increased.
    - scope: total_symptoms (overall ADHD symptom severity in the whole sample), clinical_group (whole ADHD group vs controls),
      subscale_only (only a symptom subdomain such as inattention or hyperactivity-impulsivity, only one ADHD subtype such as ADHD-PI or ADHD-C,
      or another subgroup).
    - population: exactly "adult" or "kids".
    - metric_id: the id from MEASURES that the sentence reports; "other" if none fits.
    - metric_as_written: the name of the measure exactly as written in the sentence.
    If one sentence reports several measures, output one record per measure with the same quote. Never put two measures in one record.

    EXAMPLES (invented):
    "Mean length of utterance (MLU) was significantly lower in children with ADHD than in controls."
    -> {"quote": "...", "statement_type": "result", "effect": "decreased", "scope": "clinical_group", "population": "kids", "metric_id": "MLU", "metric_as_written": "Mean length of utterance (MLU)"}
    "We predicted that ADHD symptoms would be associated with more filled pauses."
    -> {"statement_type": "hypothesis", "effect": "increased", "scope": "total_symptoms", "metric_id": "filled_pause", ...}
    "Only inattention symptoms were positively correlated with speech rate."
    -> {"statement_type": "result", "effect": "increased", "scope": "subscale_only", "metric_id": "speech_rate", ...}
    "The ADHD-C group produced marginally more pauses than controls (p = .07)."
    -> {"statement_type": "result", "effect": "no_significant_difference", "scope": "subscale_only", "metric_id": "pause", ...}
    "No correlation was found between ADHD symptoms and lexical diversity."
    -> {"statement_type": "result", "effect": "no_significant_difference", "scope": "total_symptoms", "metric_id": "TTR", ...}
    "Their results showed that children with ADHD made more repairs."
    -> {"statement_type": "prior_work", "effect": "increased", "scope": "clinical_group", "metric_id": "repair", ...}
    "Adults with ADHD may produce more digressions in everyday conversation."
    -> {"statement_type": "speculation", "effect": "increased", "metric_id": "other", "metric_as_written": "digressions", ...}
    "Speech rate (SR) was computed as the number of syllables per second."
    -> {"statement_type": "method_definition", "effect": "no_significant_difference", "metric_id": "speech_rate", ...}

    OUTPUT: raw valid JSON, no markdown:
    {"statements": [{"quote": ..., "statement_type": ..., "effect": ..., "scope": ..., "population": ..., "metric_id": ..., "metric_as_written": ...}]}
    """

    def _squash_index(text: str) -> tuple[str, list[int]]:
        _chars: list[str] = []
        _index: list[int] = []
        for _i, _ch in enumerate(text):
            for _c in _ch.casefold():
                if _c.isalnum():
                    _chars.append(_c)
                    _index.append(_i)
        return "".join(_chars), _index

    _zone_patterns = [
        ("results", r"\b(results?|findings|wyniki)\b"),
        (
            "discussion",
            r"\b(discussion|conclusions?|summary|dyskusja|wnioski|podsumowanie)\b",
        ),
        (
            "methods",
            r"\b(methods?|materials|participants|procedure|sample|design|apparatus"
            r"|measures|statistical analysis|metody)\b",
        ),
        ("introduction", r"\b(introduction|background|wst[eę]p)\b"),
        ("abstract", r"\b(abstract|streszczenie)\b"),
    ]
    _zones: list[tuple[int, str]] = []
    for _h in re.finditer(r"^#+\s*(.+)$", loaded_file, re.MULTILINE):
        _zone = next(
            (
                _z
                for _z, _p in _zone_patterns
                if re.search(_p, _h.group(1), re.IGNORECASE)
            ),
            None,
        )
        if _zone is not None:
            _zones.append((_h.start(), _zone))

    def _zone_at(position: int) -> str:
        return next((_z for _p, _z in reversed(_zones) if _p <= position), "front")

    _measures = "\n".join(
        f"- {_id}: {', '.join(_m['aliases'])}" for _id, _m in glossary.items()
    )

    statements = []
    for _chunk in chunked:
        _content = ask_llm(
            prompt=f"MEASURES:\n{_measures}\n\nFragment:\n'{_chunk.text}'",
            system_prompt=_label_prompt,
            temperature=0.0,
            max_completion_tokens=8192,
            disable_thinking=False,
        )
        _text, _index = _squash_index(_chunk.text)
        for _s in json.loads(extract_json_content(_content))["statements"]:
            _at = _text.find(_squash_index(_s["quote"])[0])
            _position = _chunk.start_char + (_index[_at] if _at >= 0 else 0)
            statements.append(
                {
                    **_s,
                    "chunkIdx": _chunk.index,
                    "quote_ok": _at >= 0,
                    "zone": _zone_at(_position),
                }
            )

    mo.vstack(
        [
            mo.md(f"**Labelled statements:** {len(statements)}"),
            mo.ui.table(pd.DataFrame(statements)),
        ]
    )
    return (statements,)


@app.cell
def filter_statements(
    is_literature_review_attribution,
    loaded_file,
    mo,
    pd,
    re,
    statements,
):
    is_review = bool(
        re.search(
            r"\b(systematic|scoping|integrative) review\b|\bmeta-analy[sz]is\b|\bPRISMA\b",
            loaded_file[:2500],
            re.IGNORECASE,
        )
    )

    _hedge = re.compile(
        r"\b(suggests?|may|might|could|possibly|perhaps)\b", re.IGNORECASE
    )
    _own_study = re.compile(
        r"\b(we (found|observed|demonstrated|showed)|our (results?|findings?|study|data)"
        r"|(this|the present|the current) study)\b",
        re.IGNORECASE,
    )

    def _from_own_results(statement: dict) -> bool:
        if statement["zone"] in ("results", "abstract"):
            return True
        if statement["zone"] in ("front", "discussion"):
            return bool(_own_study.search(statement["quote"]))
        return False

    _pops = [
        "adult" if _s["population"].startswith("adult") else "kids"
        for _s in statements
        if _s["statement_type"] == "result"
    ]
    study_population = max(set(_pops), key=_pops.count, default=None)

    _seen: set[tuple[str, str]] = set()
    candidates = []
    for _s in statements:
        _key = (_s["metric_id"], " ".join(_s["quote"].casefold().split()))
        if _key in _seen:
            continue
        _seen.add(_key)
        if (
            not is_review
            and _s["statement_type"] == "result"
            and _s["effect"] != "no_significant_difference"
            and _s["scope"] != "subscale_only"
            and _s["quote_ok"]
            and _from_own_results(_s)
            and not is_literature_review_attribution(_s["quote"])
            and not _hedge.search(_s["quote"])
        ):
            candidates.append({**_s, "population": study_population})

    mo.vstack(
        [
            mo.md(
                f"**Candidates:** {len(candidates)} / {len(statements)}, "
                f"study population: {study_population}, review: {is_review}"
            ),
            mo.ui.table(pd.DataFrame(candidates)),
        ]
    )
    return (candidates,)


@app.cell
def resolve_metrics(candidates, chunked, glossary: dict[str, dict], mo, pd):
    _groups: dict[tuple[str, str], list[dict]] = {}
    _unresolved = []
    for _s in candidates:
        if _s["metric_id"] in glossary:
            _groups.setdefault((_s["metric_id"], _s["population"]), []).append(_s)
        else:
            _unresolved.append(_s)

    _chunk_text = {_c.index: _c.text for _c in chunked}
    _direction = {"increased": "more", "decreased": "less"}
    _finding = {
        "total_symptoms": {
            "more": "Miara była dodatnio skorelowana z nasileniem objawów ADHD.",
            "less": "Miara była ujemnie skorelowana z nasileniem objawów ADHD.",
        },
        "clinical_group": {
            "more": "Wartość była wyższa w grupie z ADHD niż w grupie kontrolnej.",
            "less": "Wartość była niższa w grupie z ADHD niż w grupie kontrolnej.",
        },
    }

    extracted = []
    for (_id, _population), _items in _groups.items():
        _effects = [_s["effect"] for _s in _items]
        _effect = max(dict.fromkeys(_effects), key=_effects.count)
        _attention_required = len(set(_effects)) > 1
        _items = [_s for _s in _items if _s["effect"] == _effect]
        _entry = glossary[_id]
        _dir = _direction[_effect]
        _scopes = [_s["scope"] for _s in _items]
        _scope = max(set(_scopes), key=_scopes.count)
        _best = _items[0]
        extracted.append(
            {
                "feature": _entry["phenomenon_pl"],
                "measure": f"{_entry['name_pl']} ({_id})",
                "direction": _dir,
                "population": _population,
                "scope": _scope,
                "attention_required": _attention_required,
                "description": f"Mierzono {_entry['what_pl']}. {_finding[_scope][_dir]}",
                "chunkIdx": _best["chunkIdx"],
                "chunk_ids": sorted({_s["chunkIdx"] for _s in _items}),
                "chunk_text": _chunk_text[_best["chunkIdx"]],
                "source_fragment": _best["quote"],
                "quotes": [_s["quote"] for _s in _items],
            }
        )

    mo.vstack(
        [
            mo.md(f"**Extracted:** {len(extracted)}"),
            mo.ui.table(pd.DataFrame(extracted)),
            mo.md(f"**Unresolved metrics:** {len(_unresolved)}"),
            mo.ui.table(pd.DataFrame(_unresolved)),
        ]
    )
    return (extracted,)


@app.cell
def deduplicate_rules(
    ask_llm,
    canonical_rule_name,
    extract_json_content,
    extracted,
    json,
    mo,
    pd,
):
    _duplicate_groups_prompt = """
    You are a specialist in computational psycholinguistics and speech analysis in patients with ADHD.
    You receive a JSON list of rules extracted from ONE scientific paper. Every rule has an `id`, a `measure` (the metric name, Polish) and a `description` (Polish: what is measured and the reported correlation). All rules in the list already share the same direction and population.
    Your task is to find groups of rules that describe THE SAME metric (duplicates), so that each metric is kept only once.

    ### 1. WHAT IS A DUPLICATE
    Rules are duplicates if they count or assess the SAME quantity, in the same unit, at the same level of analysis (word, sentence, pause, whole utterance...). Read the `description` to decide what is really measured.
    Wording does NOT matter:
    - synonyms, word order, translation variants, extra qualifiers ("całkowita", "w całej wypowiedzi");
    - "liczba X", "częstość X", "tendencja do X", "skłonność do X" for the same X;
    - the same abbreviation in parentheses (L1, LSC, TNW...) means the same metric.

    ### 2. WHAT IS NOT A DUPLICATE
    - A different quantity of the same thing: count vs. duration vs. length ("liczba przerw" vs. "długość przerw").
    - A subtype vs. the general category ("liczba powtórzeń" or "liczba niepełnych pauz" vs. "liczba dysfluencji"), and two different subtypes of one category ("liczba powtórzeń" vs. "liczba niepełnych pauz").
    - A count vs. its normalised version (e.g. per 100 words).
    - Different abbreviations in `measure`.
    - Rules that only share a broad topic ("płynność mowy", "produkcja językowa").

    ### 3. OUTPUT FORMAT
    Return raw, valid JSON. No markdown code blocks (```json).
    Write `explanation` FIRST (Polish): for every group say why its rules measure the same quantity, and name the close pairs you kept separate and why. Then list the groups.
    - Each group is a list of `id`s of rules that are the same metric (at least 2 ids).
    - Each `id` may appear in at most one group. Rules without a duplicate are not listed.
    - If there are no duplicates, return "groups": [].
    {"explanation": "...", "groups": [[<id>, <id>], ...]}

    ### 4. EXAMPLE
    Input:
    [
      {"id": 0, "measure": "liczba dysfluencji", "description": "Mierzono liczbę dysfluencji w wypowiedzi. Liczba dysfluencji była dodatnio skorelowana z nasileniem objawów ADHD."},
      {"id": 1, "measure": "liczba powtórzeń", "description": "Mierzono liczbę powtórzeń w wypowiedzi. Liczba powtórzeń była dodatnio skorelowana z nasileniem objawów ADHD."},
      {"id": 2, "measure": "liczba przerw w wypowiedzi", "description": "Mierzono liczbę przerw w wypowiedzi. Liczba przerw była dodatnio skorelowana z nasileniem objawów ADHD."},
      {"id": 3, "measure": "długość przerw w wypowiedzi", "description": "Mierzono długość przerw w wypowiedzi. Długość przerw była dodatnio skorelowana z nasileniem objawów ADHD."},
      {"id": 4, "measure": "tendencja do dysfluencji", "description": "Mierzono tendencję do dysfluencji w mowie. Tendencja do dysfluencji była dodatnio skorelowana z nasileniem objawów ADHD."}
    ]
    Output:
    {"explanation": "Reguły 0 i 4 mierzą tę samą wielkość (liczbę dysfluencji w wypowiedzi), różnią się tylko sformułowaniem. Reguła 1 (powtórzenia) to podtyp dysfluencji, więc zostaje osobno. Reguły 2 i 3 dotyczą przerw, ale 2 to liczba, a 3 to długość, więc to różne metryki.", "groups": [[0, 4]]}
    """

    _rows = extracted

    def _slim(row: dict) -> dict:
        return {
            k: row[k] for k in ("measure", "direction", "population", "description")
        }

    def _ask_duplicate_groups(
        rules: list[dict], tries: int = 3
    ) -> tuple[str, list[list[int]]]:
        _prompt = json.dumps(rules, ensure_ascii=False, indent=1)
        for _ in range(tries):
            _content = ask_llm(
                prompt=_prompt,
                system_prompt=_duplicate_groups_prompt,
                temperature=0.0,
                max_completion_tokens=2048,
                disable_thinking=False,
            )
            try:
                _payload = json.loads(extract_json_content(_content))
            except ValueError:
                continue
            if isinstance(_payload, dict) and isinstance(_payload.get("groups"), list):
                return str(_payload.get("explanation", "")), _payload["groups"]
        return "", []

    _kept: dict[tuple[str, str, str], int] = {}
    _merged: dict[int, list[int]] = {}
    for _i, _row in enumerate(_rows):
        _key = (
            canonical_rule_name(_row["measure"]),
            _row["direction"],
            _row["population"],
        )
        if _key in _kept:
            _merged[_kept[_key]].extend(_row["chunk_ids"])
            continue
        _kept[_key] = _i
        _merged[_i] = list(_row["chunk_ids"])
    _unique = sorted(_kept.values())

    _buckets: dict[tuple[str, str], list[int]] = {}
    for _i in _unique:
        _buckets.setdefault(
            (_rows[_i]["direction"], _rows[_i]["population"]), []
        ).append(_i)

    _banned: set[int] = set()
    _groups_log = []
    for (_direction, _population), _idxs in _buckets.items():
        if len(_idxs) < 2:
            continue
        _explanation, _groups = _ask_duplicate_groups(
            [
                {
                    "id": _n,
                    "measure": _rows[_i]["measure"],
                    "description": _rows[_i]["description"],
                }
                for _n, _i in enumerate(_idxs)
            ]
        )
        _used: set[int] = set()
        for _group in _groups:
            if not isinstance(_group, list):
                continue
            _members = [
                _n
                for _n in dict.fromkeys(_group)
                if isinstance(_n, int) and 0 <= _n < len(_idxs) and _n not in _used
            ]
            if len(_members) < 2:
                continue
            _used.update(_members)
            _keep = _idxs[min(_members)]
            _others = [_idxs[_n] for _n in sorted(_members) if _idxs[_n] != _keep]
            for _o in _others:
                _banned.add(_o)
                _merged[_keep].extend(_merged[_o])
            _groups_log.append(
                {
                    "direction": _direction,
                    "population": _population,
                    "keep": _rows[_keep]["measure"],
                    "merged": [_rows[_o]["measure"] for _o in _others],
                    "explanation": _explanation,
                }
            )

    deduplicated = [
        {
            **_slim(_rows[i]),
            "feature": _rows[i]["feature"],
            "attention_required": _rows[i]["attention_required"],
            "merged_chunks": sorted(set(_merged[i])),
        }
        for i in _unique
        if i not in _banned
    ]
    _dedup_df = pd.DataFrame(deduplicated)

    mo.vstack(
        [
            mo.md(
                f"**Deduplication:** {len(_rows)} → {len(_unique)} (name merge) "
                f"→ {len(_dedup_df)} (LLM grouping)"
            ),
            mo.ui.table(_dedup_df),
            mo.md("**Duplicate groups**"),
            mo.ui.table(pd.DataFrame(_groups_log)),
        ]
    )
    return (deduplicated,)


@app.cell
def _():
    categories = {
        "discourse_organization": "Organization and coherence of speech, including logical coherence, narrative structure, digressiveness, and staying on the main topic.",
        "language_production": "Amount and length of produced language, including utterance length, talkativeness, and number of sentences.",
        "syntactic_features": "Syntactic structure and complexity of speech, including degree of sentence complexity and use of multiclausal structures.",
        "lexical_features": "Properties of the vocabulary used, including lexical diversity and density, and the distribution of grammatical word categories.",
        "information_content": "Amount, relevance, and informativeness of the content conveyed, including reduced informativeness and information overload.",
        "fluency": "Fluency of language production, including pauses, hesitations, repetitions, interruptions, and other forms of disfluency.",
        "writing_quality": "Overall quality and clarity of written text, covering correctness, organization, and readability.",
    }
    categories
    return (categories,)


@app.cell
def _(ask_llm, categories, deduplicated, json, mo, pd):
    def _build_string(d: dict[str, str]) -> str:
        s = ""
        for idx, (k, v) in enumerate(d.items()):
            s += f"- {idx}: {k} - {v}\n"

        return s

    def _build_feature(d: dict[str, str]) -> str:
        return f"""
        measure: {d.get("measure")}
        direction: {d.get("direction")}
        population: {d.get("population")}
        description: {d.get("description")}
        """

    _system_prompt = """
    You are a medical linguistics specialist focusing on linguistic features in speech samples of patients with ADHD.
    Your task is to analyze the given feature and match it with the most fitting category from provided.

    The input will looks like:
    CATEGORIES:
    - 0: <category> - <description>
    - 1: <category> - <description>

    Feature description:
    * **description** - Polish, plain language, 1-2 sentences, about ONLY the metric in `measure`. NEVER mention any other metric, even if the same sentence of the fragment reports it. Use this template:
      "Mierzono [co jest liczone lub oceniane, w jakiej jednostce lub zakresie]. [Miara] była [dodatnio | ujemnie] skorelowana z nasileniem objawów ADHD."
      Do not invent group comparisons or interpretations that the fragment does not state.
    * **measure** - the metric name, derived from the description (e.g. number of topic changes)
    * **direction** - direction of the relationship with ADHD symptom severity (more | less | not-applicable): "more" = the value rises as symptoms rise (positive correlation / higher in the clinical group), "less" = the value falls as symptoms rise (negative correlation / lower in the clinical group).
    * **population** - teens, kids, adults (adult | kids)

    If you are not sure return:
    {"category": -1}

    Desired output.
    Return raw, valid JSON. No markdown code blocks (```json).
    {
        "category": <category_id(eg. X)>
    }

    """

    categorized = []

    for _row in deduplicated:
        _user_prompt = f"""
        Categories:
        {_build_string(categories)}

        Feature:
        {_build_feature(_row)}
        """

        _res = ask_llm(
            _user_prompt,
            _system_prompt,
            temperature=0,
            disable_thinking=False,
        )

        _json = json.loads(_res)
        _category_idx = _json.get("category", -1)
        if isinstance(_category_idx, int) and 0 <= _category_idx < len(categories):
            _category = list(categories.keys())[_category_idx]
            _category_description = list(categories.values())[_category_idx]
        else:
            _category = "other"
            _category_description = ""

        categorized.append(
            {
                "category": _category,
                "category_description": _category_description,
                **_row,
            }
        )

    _categorized_df = pd.DataFrame(categorized)

    mo.vstack(
        [
            mo.md(f"**Categorized data:** {len(_categorized_df)}"),
            mo.ui.table(_categorized_df),
        ]
    )
    return (categorized,)


@app.cell
def _(categorized, chunked, mo, pd):
    from typing import Literal

    from pydantic import BaseModel

    class FeatureNode(BaseModel):
        feature: str
        measure: str
        direction: Literal["more", "less", "not-applicable"]
        population: Literal["adult", "kids"]
        description: str
        source_fragments: list[str] = []

    class IndexNode(BaseModel):
        name: str
        description: str

        children: list[FeatureNode] = []

    root_categories = []
    _chunk_text = {_c.index: _c.text for _c in chunked}

    for _feature in categorized:
        _node = FeatureNode(
            feature=_feature["feature"],
            measure=_feature["measure"],
            direction=_feature["direction"],
            population=_feature["population"],
            description=_feature["description"],
            source_fragments=[_chunk_text[_idx] for _idx in _feature["merged_chunks"]],
        )
        _root = None
        for _r in root_categories:
            if _r.name == _feature["category"]:
                _root = _r
                break
        if not _root:
            _root = IndexNode(
                name=_feature["category"],
                description=_feature["category_description"],
            )
            root_categories.append(_root)

        _root.children.append(_node)

    _tree_df = pd.DataFrame(
        {
            "category": _cat.name,
            "feature": _f.feature,
            "measure": _f.measure,
            "direction": _f.direction,
            "population": _f.population,
            "description": _f.description,
            "sources": len(_f.source_fragments),
        }
        for _cat in root_categories
        for _f in _cat.children
    )

    mo.vstack(
        [
            mo.md(
                f"**Index:** {len(root_categories)} categories, {len(_tree_df)} rules"
            ),
            mo.ui.table(_tree_df, selection=None, page_size=20),
        ]
    )
    return


@app.cell
def _(extracted):
    extracted
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
