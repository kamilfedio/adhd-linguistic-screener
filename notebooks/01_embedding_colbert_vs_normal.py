# /// script
# dependencies = ["marimo"]
# requires-python = ">=3.12"
# ///

import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium", auto_download=["ipynb"])


@app.cell
def _():
    import marimo as mo
    import numpy as np

    return mo, np


@app.cell
def _():
    from adhd_screener.infra.embeddings import SentenceTransformerEmbedder
    from adhd_screener.config import Config

    config = Config()

    embeddings_client = SentenceTransformerEmbedder()
    return config, embeddings_client


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Przykładowe zdania

    Na przemiennie ("marker-pozytywny", "marker-negatywny")
    """)
    return


@app.cell
def _():
    EXAMPLE_SENTENCES = [
        (
            "Ja rano, rano wstałem i poszedłem, poszedłem do tej kuchni, do kuchni zrobić kawę, bo tam ten kubek, ten mój kubek stał na blacie.",
            "Rano wstałem i poszedłem prosto do kuchni, żeby zrobić sobie kawę w ulubionym kubku.",
        ),
        (
            "Wczoraj po południu postanowiłem podlać kwiaty na parapecie, więc wziąłem tę zieloną konewkę z łazienki, odkręciłem kran z zimną wodą, nalałem prawie do pełna, zakręciłem kran, podszedłem powoli do okna i wlałem po trochu do każdej z trzech doniczek, a potem odstawiłem konewkę na miejsce.",
            "Wczoraj po południu nalałem wody do konewki i podlałem kwiaty na parapecie.",
        ),
        (
            "Chciałem wczoraj powiesić obraz na ścianie, ale młotek leżał w piwnicy, a w piwnicy sąsiad trzyma stary rower, który ma zepsute przerzutki, więc w sumie to muszę wymienić łańcuch w swoim i tak to zostawiłem.",
            "Chciałem wczoraj powiesić obraz na ścianie, ale nie mogłem znaleźć młotka w piwnicy, więc odłożyłem to na weekend.",
        ),
    ]
    return (EXAMPLE_SENTENCES,)


@app.cell
def _(EXAMPLE_SENTENCES, embed_cached):
    vectors = [
        (embed_cached((l[0],))[0], embed_cached((l[1],))[0]) for l in EXAMPLE_SENTENCES
    ]
    len(vectors)
    return (vectors,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Sprawdźmy jak wygląda podobieństwo cosinusowe między dwoma wektorami, teoretycznie przeciwnych.

    Jeśli podobieństwo będzie duże oznacza to, że:
    - embedder zwraca po prostu podobne wektory
    - Tekst jest nie znormalizowany
    - Zdania semantycznie nie różnią się
    - To nie jest zadanie dla tradycyjnego embeddingu
    """)
    return


@app.cell
def _(vectors):
    for _v1, _v2 in vectors:
        pass
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Podobieństwo wektorowe jest bardzo duże i podobne między kolejnymi parami. Możliwe, że trzeba to przetestować na większej ilości przykładów.

    Warto sprawdzić teraz podobieństwa między wektorami pozytywnymi, zdania powinny być podobne, ale jednak różnią się:
    - pod względem ilości słów
    - zapętleń
    - wtrąceń
    """)
    return


@app.cell
def _(vectors):
    from itertools import combinations

    example_combinations = list(combinations([p[0] for p in vectors], 2))

    example_combinations
    return (example_combinations,)


@app.cell
def _(example_combinations):
    for _v1, _v2 in example_combinations:
        pass
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Każde z nich ogólnie jest podobna pod względem stylu pisania ale jest różna pod względem contentu.
    Dlatego podobieństwa są niskie, a z przeciwnymi są wysokie.
    W zasadzie to idealnie pasuje do semantycznej bliskości wektorów.

    Można albo spróbować wymyślić coś z tym, albo szukać innej metody.

    Warto pamiętać, że każdy z przykładów z tych par odpowiadaj danej cesze, idąc po kolei:
    - duża liczba pętli
    - duża gadatliwość
    - gubienie narracji

    Pora wygenerować podobne zdania, w sensie podobny syndrom ale inny styl. Po sprawdzeniu podobieństwa zobaczymy co dalej.
    """)
    return


@app.cell
def _(config):
    from adhd_screener.infra.llm import LLMClient

    client = LLMClient(
        url=config.open_ai.url,
        api_key=config.open_ai.api_key.get_secret_value(),
        model=config.open_ai.model,
    )
    return (client,)


@app.cell
def _(client, embeddings_client, mo, np):
    @mo.cache
    def embed_cached(texts: tuple[str, ...]) -> np.ndarray:
        return embeddings_client.embed(list(texts))

    @mo.cache
    def ask_cached(prompt: str, temperature: float, disable_thinking: bool) -> str:
        return client.ask(
            prompt, temperature=temperature, disable_thinking=disable_thinking
        )

    return ask_cached, embed_cached


@app.cell
def _(ask_cached, config):
    _prompt = """
    Jesteś teraz ekspertem od psychiatrii.
    Do twoich normalnych zadań należy przeglądanie rozmów oraz opisywanie ich.

    W twoim teamie analizowane są aktualnie różne zdania dotyczące takich cech ADHD jak:
    - duża ilość pętli w zdaniach
    - duża gadatliwość
    - gubienie narracji

    Twoim zadaniem jest przygotowanie zestawu 10 zdań które wpasowuje się w te cechy. To umożliwi zespołowi lepszą pracę.
    Zdania powinny brzmieć naturalnie, jak transkrypt rozmowy, ale nie zawierające elips (...), przerywników jak "yhm, ehem" ponieważ jest to typ zdań pisanych przez badanego.

    Badanie polega na luźnej konwersacji.

    Twoim outputem powinna być odpowiedź w formie JSON, ale bez ('''''' czy json), tylko czysty json w formie:
    {
        loops: [],
        verbosity: [],
        narration: []
    }
    """

    res = ask_cached(_prompt, 0.2, config.extract_rules_step.disable_thinking)
    res
    return (res,)


@app.cell
def _(res):
    import json

    sentences_json = json.loads(res)
    sentences_json
    return json, sentences_json


app._unparsable_cell(
    r"""
    similarities = {}
    for _idx, (_name, _sentences) in enumerate(sentences_json.items()):
        _sent_vectors = embeddings_client.embed(_sentences)
        _pair = np.stack(vectors[_idx])
        similarities[_name] = _pair @ _sent_vectors.T
        similarities[f"contrasive_dist"] = 1 -

    similarities
    """,
    name="_",
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Dystans kontrastowy

    Dla każdej pary (marker-pozytywny, marker-negatywny) liczymy:
    - **dystans cosinusowy** `1 - cos(pos, neg)` - jak daleko są od siebie przeciwne przykłady,
    - **oś kontrastu** `d = (pos - neg) / ||pos - neg||` - kierunek "cecha obecna → nieobecna",
    - **margines** `s · d` dla zdań wygenerowanych - dodatni oznacza bliżej wzorca pozytywnego.
    """)
    return


@app.cell
def _(np, sentences_json, vectors):
    def l2_normalize(m):
        return m / np.linalg.norm(m, axis=-1, keepdims=True)

    _names = list(sentences_json.keys())
    _unit = np.stack([np.stack(p) for p in vectors])
    _pos, _neg = _unit[:, 0], _unit[:, 1]

    pair_cosine_distance = dict(
        zip(_names, 1 - np.sum(_pos * _neg, axis=1), strict=False)
    )
    contrast_axes = dict(zip(_names, l2_normalize(_pos - _neg), strict=False))
    pair_cosine_distance
    return contrast_axes, l2_normalize


@app.cell
def _(contrast_axes, embed_cached, sentences_json):
    margins = {}
    for _name, _sentences in sentences_json.items():
        _s = embed_cached(tuple(_sentences))  # (3, 1024)
        margins[_name] = _s @ contrast_axes[_name]
    margins
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Margines krzyżowe

    Oś kontrastu z jednej kategorii (wiersze) zastosowana do zdań wygenerowanych dla innej kategorii (kolumny).
    Przekątna to wyniki z poprzedniej komórki. Jeśli oś faktycznie łapie cechę, a nie treść konkretnej pary,
    wartości powinny być dodatnie także poza przekątną.
    """)
    return


@app.cell
def _(contrast_axes, embed_cached, np, plotly_table, sentences_json):
    _names = list(sentences_json.keys())
    _generated = {n: embed_cached(tuple(sentences_json[n])) for n in _names}

    cross_margins = {
        (axis, sents): _generated[sents] @ contrast_axes[axis]
        for axis in _names
        for sents in _names
    }

    cross_margin_means = np.array(
        [[cross_margins[(axis, sents)].mean() for sents in _names] for axis in _names]
    )

    plotly_table(
        [f"oś: {n}" for n in _names],
        [f"zdania: {n}" for n in _names],
        [[f"{v:+.3f}" for v in row] for row in cross_margin_means],
        corner="oś \\ zdania",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Ewaluacja na dopasowanych parach

    1. LLM generuje wiele par (marker-pozytywny, marker-negatywny) o **tej samej treści**, różniących się tylko stylem.
    2. Oś kontrastu = średnia z `pos - neg` na zbiorze treningowym.
    3. Na zbiorze testowym sprawdzamy, czy `s · d` rozróżnia pozytywne od negatywnych (AUC, trafność w parze), z baseline'em opartym tylko na długości.
    """)
    return


@app.cell
def _(ask_cached, config, json):
    CATEGORY_DESCRIPTIONS = {
        "loops": "pętle: powtarzanie słów i fraz, zapętlanie się, wracanie do tego samego, ponowne zaczynanie zdania",
        "verbosity": "gadatliwość: nadmiar zbędnych szczegółów, rozwlekłość, opisywanie każdego kroku",
        "narration": "gubienie narracji: dygresje, urwany wątek, przeskakiwanie do niepowiązanych tematów",
    }
    PAIRS_PER_BATCH = 10
    LENGTH_RATIO_RANGE = (0.8, 1.25)

    _PAIR_PROMPT = """
    Jesteś ekspertem od psychiatrii i lingwistyki.
    Przygotuj {n} par zdań po polsku do badania cechy ADHD: {desc}.

    Każda para opisuje TĘ SAMĄ sytuację i ma tę samą treść:
    - "pos": zdanie wykazujące tę cechę,
    - "neg": zdanie neutralne, bez tej cechy, przekazujące tę samą informację.

    Wymagania:
    - zdania brzmią naturalnie, jak pisana odpowiedź w luźnej rozmowie, bez wielokropków i przerywników ("yhm", "ehem"),
    - każda para dotyczy innej sytuacji z życia codziennego; temat tej partii: {topic},
    - KLUCZOWE: "neg" i "pos" muszą mieć podobną długość (różnica nie większa niż 20% znaków). Nie skracaj "neg" do krótkiego streszczenia: zachowaj w nim te same szczegóły, ale w uporządkowanej, spójnej, zwięzłej formie bez powtórzeń, nadmiaru i dygresji.

    Odpowiedz czystym JSON (bez znaczników kodu): [{{"pos": "...", "neg": "..."}}, ...]
    """
    _TOPICS = [
        "dom i domowe obowiązki",
        "praca i szkoła",
        "zakupy, podróże i spotkania",
        "relacje z rodziną i znajomymi",
        "zdrowie, sport i wolny czas",
    ]

    generated_pairs_raw = {}
    generated_pair_topics_raw = {}  # cat -> temat każdej pary (równolegle do generated_pairs_raw)
    for _cat, _desc in CATEGORY_DESCRIPTIONS.items():
        generated_pairs_raw[_cat] = []
        generated_pair_topics_raw[_cat] = []
        for _topic in _TOPICS:
            _raw = ask_cached(
                _PAIR_PROMPT.format(n=PAIRS_PER_BATCH, desc=_desc, topic=_topic),
                0.7,
                config.extract_rules_step.disable_thinking,
            )
            _batch = [(p["pos"], p["neg"]) for p in json.loads(_raw)]
            generated_pairs_raw[_cat] += _batch
            generated_pair_topics_raw[_cat] += [_topic] * len(_batch)

    {k: len(v) for k, v in generated_pairs_raw.items()}
    return LENGTH_RATIO_RANGE, generated_pair_topics_raw, generated_pairs_raw


@app.cell
def _(
    LENGTH_RATIO_RANGE,
    ask_cached,
    config,
    generated_pair_topics_raw,
    generated_pairs_raw,
):
    _REWRITE_PROMPT = """Przepisz poniższy tekst na styl neutralny: spójny, uporządkowany, bez powtórzeń, dygresji i zbędnych dodatków, ale z tą samą treścią i tymi samymi szczegółami.
    WAŻNE: wynik ma mieć około {target} znaków (dopuszczalnie {lo}-{hi}).{feedback}

    Tekst:
    {pos}

    Odpowiedz samym przepisanym tekstem."""

    MAX_REWRITE_ATTEMPTS = 3

    def rewrite_neg_to_length(pos: str) -> str | None:
        target = len(pos)
        feedback = ""
        for _ in range(MAX_REWRITE_ATTEMPTS):
            out = ask_cached(
                _REWRITE_PROMPT.format(
                    target=target,
                    lo=int(target * 0.85),
                    hi=int(target * 1.18),
                    pos=pos,
                    feedback=feedback,
                ),
                0.3,
                config.extract_rules_step.disable_thinking,
            ).strip()
            ratio = len(out) / target
            if LENGTH_RATIO_RANGE[0] <= ratio <= LENGTH_RATIO_RANGE[1]:
                return out
            feedback = (
                f"\nPoprzednia próba miała {len(out)} znaków, a potrzeba ok. {target}: "
                + ("rozwiń o szczegóły z tekstu." if ratio < 1 else "skróć.")
            )
        return None

    generated_pairs = {}
    pair_topics = {}  # cat -> temat każdej zachowanej pary (równolegle do generated_pairs)
    for _cat, _pairs in generated_pairs_raw.items():
        _kept, _kept_topics = [], []
        for (_pos, _), _topic in zip(
            _pairs, generated_pair_topics_raw[_cat], strict=True
        ):
            _neg = rewrite_neg_to_length(_pos)
            if _neg is not None:
                _kept.append((_pos, _neg))
                _kept_topics.append(_topic)
        generated_pairs[_cat] = _kept
        pair_topics[_cat] = _kept_topics

    {
        k: f"{len(v)}/{len(generated_pairs_raw[k])} kept"
        for k, v in generated_pairs.items()
    }
    return generated_pairs, pair_topics


@app.cell
def _(embed_cached, generated_pairs, np, pair_topics):
    pair_embeddings = {}
    pair_log_lengths = {}
    pair_texts = {}  # surowe teksty (np.array), dla metod opartych na tekście (TF-IDF)
    for _cat, _pairs in generated_pairs.items():
        _pos_texts, _neg_texts = zip(*_pairs, strict=False)
        pair_embeddings[_cat] = (
            embed_cached(_pos_texts),
            embed_cached(_neg_texts),
        )
        assert len(pair_topics[_cat]) == len(_pos_texts), _cat
        pair_texts[_cat] = (np.array(_pos_texts), np.array(_neg_texts))
        pair_log_lengths[_cat] = (
            np.log([len(t) for t in _pos_texts]),
            np.log([len(t) for t in _neg_texts]),
        )

    {k: (v[0].shape, v[1].shape) for k, v in pair_embeddings.items()}
    return pair_embeddings, pair_log_lengths, pair_texts


@app.cell
def _(l2_normalize, np):
    from collections.abc import Callable, Sequence

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    ScoreFn = Callable[[np.ndarray], np.ndarray]
    FitFn = Callable[[np.ndarray, np.ndarray], ScoreFn]

    METRICS = ("pair_acc", "auc", "auc_resid", "len_auc")

    def auc_score(pos: np.ndarray, neg: np.ndarray) -> float:
        """P(score_pos > score_neg) over all pos/neg combinations (ties count half)"""
        diff = pos[:, None] - neg[None, :]
        return float(np.mean((diff > 0) + 0.5 * (diff == 0)))

    def residualize(scores, log_len, train_scores, train_log_len):
        """Remove the linear effect of log-length, fitted on the training split"""
        slope, intercept = np.polyfit(train_log_len, train_scores, 1)
        return scores - (slope * log_len + intercept)

    def fit_mean_axis(train_pos: np.ndarray, train_neg: np.ndarray) -> ScoreFn:
        """Contrast axis = normalized mean(pos - neg); score = projection onto it"""
        axis = l2_normalize(np.mean(train_pos - train_neg, axis=0))
        return lambda emb: emb @ axis

    def fit_logreg(C: float = 1.0) -> FitFn:
        """Factory: logistic regression on pooled samples (pos = 1, neg = 0).
        Score = decision function."""

        def fit(train_pos, train_neg):
            X = np.concatenate([train_pos, train_neg])
            y = np.r_[np.ones(len(train_pos)), np.zeros(len(train_neg))]
            model = LogisticRegression(C=C, max_iter=1000).fit(X, y)
            return model.decision_function

        return fit

    def fit_logreg_diff(C: float = 1.0) -> FitFn:
        """Factory: logistic regression on pair differences (pos - neg -> 1, neg - pos -> 0),
        no intercept. Differencing cancels content shared inside a pair (topic)."""

        def fit(train_pos, train_neg):
            d = train_pos - train_neg
            X = np.concatenate([d, -d])
            y = np.r_[np.ones(len(d)), np.zeros(len(d))]
            w = (
                LogisticRegression(C=C, fit_intercept=False, max_iter=1000)
                .fit(X, y)
                .coef_[0]
            )
            return lambda emb: emb @ w

        return fit

    def fit_tfidf(
        analyzer: str = "char_wb", ngram_range: tuple[int, int] = (2, 5), C: float = 1.0
    ) -> FitFn:
        """Factory: TF-IDF + logistic regression on raw texts. The vectorizer is fitted on
        the training texts only (inside fit), so nothing leaks from the test split."""

        def fit(train_pos, train_neg):
            vec = TfidfVectorizer(
                analyzer=analyzer, ngram_range=ngram_range, sublinear_tf=True
            )
            X = vec.fit_transform(np.concatenate([train_pos, train_neg]))
            y = np.r_[np.ones(len(train_pos)), np.zeros(len(train_neg))]
            model = LogisticRegression(C=C, max_iter=1000).fit(X, y)
            return lambda texts: model.decision_function(vec.transform(texts))

        return fit

    def tfidf_top_features(pos_texts, neg_texts, k: int = 12, **vectorizer_kwargs):
        """Inspection only (fit on ALL data): n-grams with the largest weights for pos / neg."""
        vec = TfidfVectorizer(
            **{
                "analyzer": "word",
                "ngram_range": (1, 2),
                "sublinear_tf": True,
                **vectorizer_kwargs,
            }
        )
        X = vec.fit_transform(np.concatenate([pos_texts, neg_texts]))
        y = np.r_[np.ones(len(pos_texts)), np.zeros(len(neg_texts))]
        w = LogisticRegression(max_iter=1000).fit(X, y).coef_[0]
        names = np.array(vec.get_feature_names_out())
        order = np.argsort(w)
        return list(names[order[::-1][:k]]), list(names[order[:k]])

    def _split_metrics(fit, train_cats, test_cat, embeddings, log_lengths, tr_idx, te):
        """Metrics for one split. tr_idx: cat -> train indices; te: test indices of test_cat."""
        train_pos = np.concatenate([embeddings[c][0][tr_idx[c]] for c in train_cats])
        train_neg = np.concatenate([embeddings[c][1][tr_idx[c]] for c in train_cats])
        score = fit(train_pos, train_neg)

        tr = tr_idx[test_cat]
        pos, neg = embeddings[test_cat]
        lp, ln = log_lengths[test_cat]
        sp, sn = score(pos[te]), score(neg[te])
        train_scores = np.concatenate([score(pos[tr]), score(neg[tr])])
        train_len = np.concatenate([lp[tr], ln[tr]])
        rp = residualize(sp, lp[te], train_scores, train_len)
        rn = residualize(sn, ln[te], train_scores, train_len)
        return {
            "pair_acc": float(np.mean(sp > sn)),
            "auc": auc_score(sp, sn),
            "auc_resid": auc_score(rp, rn),
            "len_auc": auc_score(lp[te], ln[te]),
        }

    def evaluate_method(
        fit: FitFn,
        train_cats: Sequence[str],
        test_cat: str,
        embeddings: dict,  # cat -> (pos (N, ...), neg (N, ...)); any array indexable by ints
        log_lengths: dict,  # cat -> (pos (N,), neg (N,))
        n_repeats: int = 200,
        train_frac: float = 0.5,
        seed: int = 0,
        split: str = "pair",  # "pair" (random pair-level splits) | "topic" (leave-one-topic-out)
        topics: dict | None = None,  # cat -> topic per pair; required for split="topic"
    ) -> dict[str, tuple[float, float]]:
        """Returns metric -> (mean, std).

        split="pair":  n_repeats random pair-level splits (std = across splits).
        split="topic": train on pairs whose topic != t, test on test_cat pairs with topic t,
                       for each topic t (deterministic; std = across topics, test sets are small).

        pair_acc  - share of test pairs where score(pos) > score(neg)
        auc       - pooled AUC of pos vs neg
        auc_resid - AUC after removing the linear log-length effect (fitted on train)
        len_auc   - AUC of log-length alone (baseline; ~0.5 means no length confound)
        """
        runs = []
        if split == "pair":
            rng = np.random.default_rng(seed)
            for _ in range(n_repeats):
                tr_idx, te = {}, None
                for cat in embeddings:
                    perm = rng.permutation(len(embeddings[cat][0]))
                    cut = int(len(perm) * train_frac)
                    tr_idx[cat] = perm[:cut]
                    if cat == test_cat:
                        te = perm[cut:]
                runs.append(
                    _split_metrics(
                        fit, train_cats, test_cat, embeddings, log_lengths, tr_idx, te
                    )
                )
        elif split == "topic":
            if topics is None:
                raise ValueError("split='topic' requires topics")
            topic_arr = {c: np.asarray(topics[c]) for c in embeddings}
            for t in sorted(set(topic_arr[test_cat])):
                te = np.where(topic_arr[test_cat] == t)[0]
                tr_idx = {c: np.where(topic_arr[c] != t)[0] for c in embeddings}
                runs.append(
                    _split_metrics(
                        fit, train_cats, test_cat, embeddings, log_lengths, tr_idx, te
                    )
                )
        else:
            raise ValueError(f"unknown split: {split!r}")
        return {
            m: (
                float(np.mean([r[m] for r in runs])),
                float(np.std([r[m] for r in runs])),
            )
            for m in METRICS
        }

    def grade_auc(value: float) -> str:
        """Verbal grade for a (length-controlled) AUC."""
        if value < 0.55:
            return "brak sygnału"
        if value < 0.65:
            return "słaby"
        if value < 0.75:
            return "umiarkowany"
        if value < 0.85:
            return "dobry"
        return "silny"

    GRADE_COLORS = ["#e5e5e5", "#fde9c8", "#fff3b0", "#d4ecc4", "#a9dba0"]

    def grade_color(value: float) -> str:
        """Background color matching grade_auc (same bands as the plots)."""
        return GRADE_COLORS[sum(value >= t for t in (0.55, 0.65, 0.75, 0.85))]

    def plotly_table(
        row_labels: Sequence[str],
        col_labels: Sequence[str],
        cells: Sequence[Sequence[str]],  # cells[row][col]
        fills: Sequence[Sequence[str]] | None = None,  # same shape as cells
        corner: str = "",
    ) -> go.Figure:
        """Plotly table: first column = row labels, then one column per col label."""
        n_rows = len(row_labels)
        columns = [[f"<b>{r}</b>" for r in row_labels]] + [
            [row[j] for row in cells] for j in range(len(col_labels))
        ]
        fill_columns = ["#f3f3f3"] + [
            [row[j] for row in fills] if fills else "white"
            for j in range(len(col_labels))
        ]
        fig = go.Figure(
            go.Table(
                header=dict(
                    values=[f"<b>{corner}</b>"] + [f"<b>{c}</b>" for c in col_labels],
                    fill_color="#2b5d9b",
                    font=dict(color="white", size=13),
                    align="center",
                    height=32,
                ),
                cells=dict(
                    values=columns,
                    fill_color=fill_columns,
                    font=dict(size=13),
                    align="center",
                    height=44,
                ),
            )
        )
        fig.update_layout(height=60 + 46 * n_rows, margin=dict(t=10, b=10, l=10, r=10))
        return fig

    def results_figure(
        results: dict,
        metric: str,
        methods: Sequence[str],
        test_cats: Sequence[str],
        graded: bool = False,
    ) -> go.Figure:
        """Plotly table: rows = methods, columns = test categories (mean ± std).

        graded=True also prints the verbal grade and colors cells by grade."""
        stats = [[results[(m, t)][metric] for t in test_cats] for m in methods]
        cells = [
            [
                f"{mean:.2f} ± {std:.2f}" + (f"<br>{grade_auc(mean)}" if graded else "")
                for mean, std in row
            ]
            for row in stats
        ]
        fills = (
            [[grade_color(mean) for mean, _ in row] for row in stats]
            if graded
            else None
        )
        return plotly_table(methods, test_cats, cells, fills, corner="metoda \\ test")

    return (
        GRADE_COLORS,
        evaluate_method,
        fit_logreg,
        fit_logreg_diff,
        fit_mean_axis,
        fit_tfidf,
        go,
        grade_auc,
        make_subplots,
        plotly_table,
        results_figure,
        tfidf_top_features,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Jak czytać wyniki (notatki)

    **Metryki** (zbiór testowy = losowa połowa par, 200 powtórzeń, średnia ± odch. std.):
    - `pair_acc` - w jakim odsetku par `score(pos) > score(neg)`. Najłatwiejsza, ale najbardziej podatna na zmienne zakłócające.
    - `auc` - prawdopodobieństwo, że losowy pozytyw dostanie wyższy wynik niż losowy negatyw. 0.5 = losowo.
    - `auc_resid` - AUC po odjęciu liniowego wpływu `log(długość)` (dopasowanego na zbiorze treningowym). **Główna metryka**, bo mówi, czy metoda widzi coś ponad długość tekstu.
    - `len_auc` - baseline: AUC samej długości. Jeśli jest blisko 1.0, pozostałe metryki nic nie dowodzą. Blisko 0.5 = dane są dobrze dopasowane długością.

    **Skala ocen dla `auc_resid`:** `< 0.55` brak sygnału · `0.55-0.65` słaby · `0.65-0.75` umiarkowany · `0.75-0.85` dobry · `> 0.85` silny.
    Przy ~15 parach testowych odchylenie std. wynosi 0.10-0.15, więc różnice rzędu 0.1 nie są istotne.

    **Jak dodać nową metodę:** wystarczy funkcja `fit(train_pos, train_neg) -> score_fn` (np. regresja logistyczna, inna oś) i wywołanie
    `evaluate_method(fit, train_cats, test_cat, pair_embeddings, pair_log_lengths)`.

    **Wnioski z pierwszego podejścia (pary niedopasowane długością, 30 par/kategorię):**
    - pozytywy były 2-8x dłuższe, `len_auc` = 0.92-1.00, więc `pair_acc` = 1.00 nic nie znaczyło,
    - po usunięciu długości zostawał słaby/umiarkowany sygnał tylko dla `loops` (0.67-0.70, także dla osi innych kategorii), `verbosity` i `narration` ~0.5,
    - hipoteza: oś łapie ogólne "powtarzalne/niechlujne" teksty (powtórzenia leksykalne), a nie konkretne cechy,
    - następny krok: pary dopasowane długością (±25%) i więcej par.
    """)
    return


@app.cell
def _(
    evaluate_method,
    fit_mean_axis,
    mo,
    pair_embeddings,
    pair_log_lengths,
    results_figure,
):
    _cats = list(pair_embeddings.keys())
    _methods = {
        **{f"axis:{c}": (fit_mean_axis, [c]) for c in _cats},
        "axis:pooled": (fit_mean_axis, _cats),
    }

    eval_results = {
        (name, test): evaluate_method(
            fit, train_cats, test, pair_embeddings, pair_log_lengths
        )
        for name, (fit, train_cats) in _methods.items()
        for test in _cats
    }

    _names = list(_methods)
    mo.vstack(
        [
            mo.md("### Pair accuracy"),
            results_figure(eval_results, "pair_acc", _names, _cats),
            mo.md("### AUC"),
            results_figure(eval_results, "auc", _names, _cats),
            mo.md("### AUC po usunięciu efektu długości (główna metryka)"),
            results_figure(eval_results, "auc_resid", _names, _cats, graded=True),
            mo.md("### Baseline: sama długość (AUC)"),
            results_figure(
                {("długość", t): eval_results[("axis:pooled", t)] for t in _cats},
                "len_auc",
                ["długość"],
                _cats,
            ),
        ]
    )
    return (eval_results,)


@app.cell(expand_output=True)
def _(eval_results, go, grade_auc, make_subplots, mo, pair_embeddings):
    _cats = list(pair_embeddings.keys())
    _methods = [f"axis:{c}" for c in _cats] + ["axis:pooled"]
    _GRADES = [
        (0.50, 0.55, "#e5e5e5", "brak"),
        (0.55, 0.65, "#fde9c8", "słaby"),
        (0.65, 0.75, "#fff3b0", "umiarkowany"),
        (0.75, 0.85, "#d4ecc4", "dobry"),
        (0.85, 1.00, "#a9dba0", "silny"),
    ]

    def _stat(method, cat, metric):
        return eval_results[(method, cat)][metric]

    _mean = [[_stat(m, c, "auc_resid")[0] for c in _cats] for m in _methods]
    _std = [[_stat(m, c, "auc_resid")[1] for c in _cats] for m in _methods]
    _text = [
        [
            f"<b>{_mean[i][j]:.2f}</b><br>±{_std[i][j]:.2f}<br>{grade_auc(_mean[i][j])}"
            for j in range(len(_cats))
        ]
        for i in range(len(_methods))
    ]
    _fig1 = go.Figure(
        go.Heatmap(
            z=_mean,
            x=_cats,
            y=_methods,
            text=_text,
            texttemplate="%{text}",
            zmin=0.5,
            zmax=1.0,
            colorscale="RdYlGn",
            colorbar=dict(title="AUC"),
            hovertemplate="oś: %{y}<br>test: %{x}<br>AUC: %{z:.3f}<extra></extra>",
        )
    )
    for _i, _m in enumerate(_methods):
        if _m.replace("axis:", "") in _cats:
            _j = _cats.index(_m.replace("axis:", ""))
            _fig1.add_shape(
                type="rect",
                x0=_j - 0.5,
                x1=_j + 0.5,
                y0=_i - 0.5,
                y1=_i + 0.5,
                line=dict(color="black", width=3),
            )
    _fig1.update_layout(
        title="AUC po usunięciu efektu długości (ramka = ta sama kategoria)",
        xaxis_title="kategoria testowa",
        yaxis_title="oś wyuczona na",
        yaxis=dict(autorange="reversed"),
        height=420,
        margin=dict(t=60),
    )

    _fig2 = make_subplots(
        rows=1,
        cols=len(_cats),
        shared_yaxes=True,
        subplot_titles=[f"test: {c}" for c in _cats],
    )
    for _k, _c in enumerate(_cats, start=1):
        for _lo, _hi, _col, _lab in _GRADES:
            _fig2.add_hrect(
                y0=_lo,
                y1=_hi,
                fillcolor=_col,
                opacity=0.6,
                line_width=0,
                layer="below",
                row=1,
                col=_k,
            )
        for _metric, _name, _color in [
            ("auc", "AUC (surowe)", "#9db4d3"),
            ("auc_resid", "AUC bez długości", "#2b5d9b"),
        ]:
            _vals = [_stat(m, _c, _metric) for m in _methods]
            _fig2.add_trace(
                go.Bar(
                    x=[m.replace("axis:", "") for m in _methods],
                    y=[v[0] for v in _vals],
                    error_y=dict(type="data", array=[v[1] for v in _vals]),
                    name=_name,
                    marker_color=_color,
                    legendgroup=_metric,
                    showlegend=(_k == 1),
                    hovertemplate="%{x}<br>" + _name + ": %{y:.3f}<extra></extra>",
                ),
                row=1,
                col=_k,
            )
        _fig2.add_hline(
            y=_stat("axis:pooled", _c, "len_auc")[0],
            line_dash="dash",
            line_color="crimson",
            row=1,
            col=_k,
        )
        _fig2.add_hline(y=0.5, line_color="black", line_width=1, row=1, col=_k)
    _fig2.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="baseline: sama długość",
            line=dict(color="crimson", dash="dash"),
        )
    )
    _fig2.update_yaxes(range=[0.45, 1.02], title_text="AUC", col=1)
    _fig2.update_layout(
        barmode="group",
        height=430,
        margin=dict(t=90),
        title="Surowe AUC vs AUC po usunięciu długości (tło = skala ocen, czarna linia = losowo)",
        legend=dict(orientation="h", y=-0.15),
    )

    mo.vstack([_fig1, _fig2])
    return


@app.cell
def _(
    evaluate_method,
    fit_logreg,
    fit_logreg_diff,
    fit_mean_axis,
    fit_tfidf,
    pair_embeddings,
    pair_log_lengths,
    pair_texts,
    pair_topics,
):
    _cats = list(pair_embeddings)
    _METHODS = {  # nazwa -> (fit, dane wejściowe)
        "axis": (fit_mean_axis, pair_embeddings),
        "logreg": (fit_logreg(), pair_embeddings),
        "logreg_diff": (fit_logreg_diff(), pair_embeddings),
        "tfidf": (fit_tfidf(), pair_texts),
    }
    cmp_rows = [f"{m}:{scope}" for m in _METHODS for scope in ("own", "pooled")]

    def _run(split):
        out = {}
        for _m, (_fit, _data) in _METHODS.items():
            for _t in _cats:
                for _scope, _train in (("own", [_t]), ("pooled", _cats)):
                    out[(f"{_m}:{_scope}", _t)] = evaluate_method(
                        _fit,
                        _train,
                        _t,
                        _data,
                        pair_log_lengths,
                        split=split,
                        topics=pair_topics,
                    )
        return out

    cmp_pair = _run("pair")  # 200 losowych podziałów par (std między podziałami)
    cmp_topic = _run("topic")  # leave-one-topic-out (std między 5 tematami)
    {
        m: {t: round(cmp_topic[(m, t)]["auc_resid"][0], 2) for t in _cats}
        for m in cmp_rows
    }
    return cmp_pair, cmp_rows, cmp_topic


@app.cell(expand_output=True)
def _(
    GRADE_COLORS,
    cmp_pair,
    cmp_rows,
    cmp_topic,
    go,
    make_subplots,
    mo,
    pair_embeddings,
    results_figure,
):
    _cats = list(pair_embeddings)
    _EDGES = [0.50, 0.55, 0.65, 0.75, 0.85, 1.00]  # granice skali ocen (jak grade_auc)

    _SPLIT_COLORS = {"pair": "#9db4d3", "topic": "#2b5d9b"}
    _fig = make_subplots(
        rows=1,
        cols=len(_cats),
        shared_yaxes=True,
        subplot_titles=[f"test: {c}" for c in _cats],
    )
    for _k, _c in enumerate(_cats, start=1):
        for _lo, _hi, _col in zip(_EDGES[:-1], _EDGES[1:], GRADE_COLORS, strict=False):
            _fig.add_hrect(
                y0=_lo,
                y1=_hi,
                fillcolor=_col,
                opacity=0.6,
                line_width=0,
                layer="below",
                row=1,
                col=_k,
            )
        for _split, _res, _name in [
            ("pair", cmp_pair, "podział par (200x)"),
            ("topic", cmp_topic, "podział po temacie (5 tematów)"),
        ]:
            _vals = [_res[(m, _c)]["auc_resid"] for m in cmp_rows]
            _fig.add_trace(
                go.Bar(
                    x=cmp_rows,
                    y=[v[0] for v in _vals],
                    error_y=dict(type="data", array=[v[1] for v in _vals]),
                    name=_name,
                    marker_color=_SPLIT_COLORS[_split],
                    legendgroup=_split,
                    showlegend=(_k == 1),
                    hovertemplate="%{x}<br>" + _name + ": %{y:.3f}<extra></extra>",
                ),
                row=1,
                col=_k,
            )
        _fig.add_hline(
            y=cmp_pair[("axis:own", _c)]["len_auc"][0],
            line_dash="dash",
            line_color="crimson",
            row=1,
            col=_k,
        )
        _fig.add_hline(y=0.5, line_color="black", line_width=1, row=1, col=_k)
    _fig.add_trace(
        go.Scatter(
            x=[None],
            y=[None],
            mode="lines",
            name="baseline: sama długość (podział par)",
            line=dict(color="crimson", dash="dash"),
        )
    )
    _fig.update_yaxes(range=[0.45, 1.03], title_text="AUC bez długości", col=1)
    _fig.update_xaxes(tickangle=-40)
    _fig.update_layout(
        barmode="group",
        height=480,
        margin=dict(t=90, b=10),
        title="Porównanie metod: podział par vs podział po temacie",
        legend=dict(orientation="h", y=-0.35),
    )

    mo.vstack(
        [
            mo.md("### Porównanie metod - `auc_resid` (podział par, 200 powtórzeń)"),
            results_figure(cmp_pair, "auc_resid", cmp_rows, _cats, graded=True),
            mo.md(
                "### Porównanie metod - `auc_resid` (leave-one-topic-out; ± to odchylenie między tematami, ~9-10 par na temat)"
            ),
            results_figure(cmp_topic, "auc_resid", cmp_rows, _cats, graded=True),
            _fig,
        ]
    )
    return


@app.cell
def _(
    evaluate_method,
    fit_logreg,
    fit_logreg_diff,
    fit_mean_axis,
    fit_tfidf,
    mo,
    np,
    pair_embeddings,
    pair_log_lengths,
    pair_texts,
    results_figure,
):
    _rng = np.random.default_rng(123)
    _cats = list(pair_embeddings)
    _flip = {c: _rng.random(len(pair_embeddings[c][0])) < 0.5 for c in _cats}

    def _swapped(data):
        """Losowo zamienia pos <-> neg wewnątrz par (etykiety stają się szumem)."""
        out = {}
        for c in _cats:
            pos, neg = data[c]
            m = _flip[c].reshape(-1, *([1] * (pos.ndim - 1)))
            out[c] = (np.where(m, neg, pos), np.where(m, pos, neg))
        return out

    _emb, _txt, _len = (
        _swapped(pair_embeddings),
        _swapped(pair_texts),
        _swapped(pair_log_lengths),
    )
    _CONTROL = {
        "axis:own": (fit_mean_axis, _emb),
        "logreg:own": (fit_logreg(), _emb),
        "logreg_diff:own": (fit_logreg_diff(), _emb),
        "tfidf:own": (fit_tfidf(), _txt),
    }
    control_results = {
        (name, t): evaluate_method(fit, [t], t, data, _len, n_repeats=50)
        for name, (fit, data) in _CONTROL.items()
        for t in _cats
    }

    mo.vstack(
        [
            mo.md(
                "### Kontrola: losowo zamienione etykiety pos/neg (oczekiwane `auc_resid` ~ 0.5)"
            ),
            results_figure(
                control_results, "auc_resid", list(_CONTROL), _cats, graded=True
            ),
        ]
    )
    return


@app.cell
def _(mo, np, pair_texts, tfidf_top_features):
    _pos = np.concatenate([pair_texts[c][0] for c in pair_texts])
    _neg = np.concatenate([pair_texts[c][1] for c in pair_texts])
    _top_pos, _top_neg = tfidf_top_features(_pos, _neg, k=15)
    mo.md(
        "### TF-IDF: co odróżnia teksty (słowa/bigramy, model na wszystkich danych - tylko podgląd)\n\n"
        f"**Najsilniej `pos` (cecha ADHD):** {', '.join(f'`{w}`' for w in _top_pos)}\n\n"
        f"**Najsilniej `neg` (neutralne):** {', '.join(f'`{w}`' for w in _top_neg)}"
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Wnioski z trzeciego podejścia: regresja logistyczna, podział po temacie, TF-IDF

    **Reguły odczytu (ustalone przed uruchomieniem):** spadek `auc_resid` przy podziale po temacie o >0.10 = wyciek tematu · TF-IDF w granicach 0.05 od najlepszej metody na embeddingach = embeddingi nic nie wnoszą ponad powierzchnię tekstu · `logreg_diff` lepsza od osi o >0.05 = oś jest nieoptymalna · różnice <0.06 mieszczą się w szumie.

    **Wyniki (`auc_resid`, loops / verbosity / narration, oś lub model trenowany na tej samej kategorii):**

    | metoda | podział par | podział po temacie |
    |---|---|---|
    | `axis` | 0.92 / 0.79 / 0.83 | 0.93 / 0.83 / 0.84 |
    | `logreg` | 0.93 / 0.81 / 0.84 | 0.94 / 0.86 / 0.85 |
    | `logreg_diff` | 0.92 / 0.79 / 0.83 | 0.94 / 0.82 / 0.84 |
    | `tfidf` (znaki 2-5) | 0.94 / 0.98 / 0.97 | 0.94 / 1.00 / 0.97 |

    **Co z tego wynika:**
    1. **Wyciek tematu nie jest problemem.** Przy podziale po temacie wyniki nie spadają (są nawet minimalnie wyższe, w granicach szumu; odchylenie między tematami to 0.04-0.11). Zastrzeżenie 3 z poprzedniej rundy nie potwierdziło się.
    2. **Oś kontrastu jest wystarczająca.** Regresja logistyczna (zwykła i na różnicach par) nie przebija osi o więcej niż 0.03.
    3. **TF-IDF wygrywa z embeddingami**, szczególnie dla `verbosity` i `narration` (0.97-1.00 vs 0.79-0.86). Embeddingi nie dają więc przewagi nad powierzchnią tekstu.
    4. **Co łapie TF-IDF:** `pos` = potoczne spójniki i wtrącenia (`bo`, `potem`, `więc`, `wiesz`, `ale`, `tak`), `neg` = język formalny (`ponieważ`, `aby`, `następnie`, `również`, `oraz`, `dlatego`). To rozróżnienie rejestru "potoczny vs formalny", czyli artefakt przepisywania przez LLM (zastrzeżenie 1), a nie dowód wykrywania cech ADHD.
    5. **Kontrola z losowo zamienionymi etykietami** daje `auc_resid` 0.46-0.55 dla wszystkich metod, więc nie ma wycieku w kodzie oceny (np. TF-IDF dopasowany poza zbiorem treningowym).

    **Wniosek:** dotychczasowe wyniki (0.79-0.92) pokazują, że da się odróżnić potoczny tekst od formalnego, a nie że embeddingi widzą styl ADHD. Żeby to rozstrzygnąć, potrzebne są `neg` generowane niezależnie (ten sam LLM, ta sama potoczna forma, bez cechy ADHD) lub realne transkrypty. Do tego czasu wynik osi kontrastu nie jest dowodem.

    **Zastrzeżenia:** testy tematów mają ~9-10 par, więc wyniki podziału po temacie są zaszumione; `len_auc` dla `verbosity` w tym podziale wynosi 0.84 (w podziale par 0.67), więc residualizacja liniowa może nie wystarczać; dane syntetyczne.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Wnioski z drugiego podejścia (pary dopasowane długością, 45-50 par/kategorię)

    **Dane:** `pos` z LLM, `neg` to neutralne przepisanie `pos` o długości ±25% (wszystkie pary przeszły filtr). `len_auc` spadło z 0.92-1.00 do 0.60-0.67, czyli długość nadal lekko pomaga, ale przestała dominować.

    **Ocena (`auc_resid`, oś trenowana na tej samej kategorii):**
    - `loops` - **0.92, silny**
    - `narration` - **0.83, dobry**
    - `verbosity` - **0.79, dobry**
    - oś zbiorcza (`axis:pooled`): 0.92 / 0.81 / 0.82, czyli praktycznie tak dobra jak osie specyficzne.

    **Transfer między kategoriami** (oś z innej kategorii) daje 0.69-0.79: umiarkowany do dobrego. Oś łapie więc w dużej mierze wspólny kierunek "tekst zaburzony vs uporządkowany", a nie tylko konkretną cechę. Najsłabiej przenosi się `loops -> verbosity/narration` (0.69-0.71).

    **Zmiana wniosku:** wcześniejsze "embeddingi nie mają tu sensu" było artefaktem niedopasowanych długości. Przy dopasowanej długości i mniejszym szumie (więcej par) oś kontrastu rozróżnia pary dobrze.

    **Zastrzeżenia (nie wolno ich pominąć):**
    1. `neg` jest LLM-owym *przepisaniem* `pos`, więc oś może wykrywać "tekst surowy vs wygładzony przez LLM", a nie ADHD. Potrzebny test na realnych transkryptach lub na `neg` generowanych niezależnie.
    2. Dane syntetyczne: LLM generuje "idealne" objawy, realna mowa jest subtelniejsza. Wyniki to górna granica.
    3. ~~Podział po parach może zawyżać wynik przez wyciek tematu.~~ Sprawdzone w trzecim podejściu (podział po temacie): wyniki nie spadają, to zastrzeżenie odpada. Zob. notatki niżej.
    4. Resztkowa długość jest usuwana tylko liniowo.
    5. Mała liczba par testowych (~22-25), odchylenie std. 0.03-0.06.
    """)
    return


@app.cell(hide_code=True, expand_output=True)
def _(cmp_pair, cmp_rows, cmp_topic, eval_results, mo, pair_embeddings):
    _cats = list(pair_embeddings)
    _N = {c: len(pair_embeddings[c][0]) for c in _cats}
    _header = (
        "| metoda | trening | "
        + " | ".join(_cats)
        + " |\n|---|---|"
        + "---|" * len(_cats)
        + "\n"
    )

    def _table(res, key="auc_resid"):
        _rows = []
        for _row in cmp_rows:
            _m, _scope = _row.split(":")
            _cells = []
            for _c in _cats:
                _mean, _std = res[(_row, _c)][key]
                _cells.append(f"{_mean:.2f} ± {_std:.2f}")
            _rows.append(
                f"| `{_m}` | {'ta sama kategoria' if _scope == 'own' else 'wszystkie kategorie'} | "
                + " | ".join(_cells)
                + " |"
            )
        return _header + "\n".join(_rows)

    def _len_row(res):
        return " | ".join(f"{res[('axis:own', c)]['len_auc'][0]:.2f}" for c in _cats)

    _cross = [
        eval_results[(f"axis:{a}", b)]["auc_resid"][0]
        for a in _cats
        for b in _cats
        if a != b
    ]
    _best_embed = {
        c: max(
            cmp_pair[(r, c)]["auc_resid"][0]
            for r in cmp_rows
            if not r.startswith("tfidf")
        )
        for c in _cats
    }
    _tfidf = {c: cmp_pair[("tfidf:own", c)]["auc_resid"][0] for c in _cats}

    mo.md(
        r"""
    # Raport końcowy: embeddingi a styl językowy ADHD

    **Status: wynik negatywny / niejednoznaczny.** Metody rozdzielają wygenerowane pary bardzo dobrze, ale rozdzielają **rejestr** (potoczny vs formalny), a nie styl ADHD.

    ## 1. Pytanie badawcze

    Czy gotowe embeddingi zdań (`SentenceTransformerEmbedder`, 1024 wymiary, znormalizowane L2) wychwytują językowy styl związany z ADHD w trzech kategoriach: `loops` (pętle, powtarzanie), `verbosity` (nadmiar szczegółów, dygresje), `narration` (narracja strumieniem świadomości)?

    ## 2. Dane

    - Pary (pos, neg) generowane przez LLM dla każdej kategorii, 5 tematów (dom, praca i szkoła, zakupy i podróże, relacje, zdrowie i wolny czas), po filtrowaniu zakresu: """
        + ", ".join(f"`{c}` {n}" for c, n in _N.items())
        + r""" par.
    - `neg` powstaje przez **przepisanie `pos` przez LLM** na styl neutralny. To główne źródło ograniczeń (sekcja 6).
    - Wywołania LLM i embeddingów są cache'owane (`mo.cache`), więc wyniki są powtarzalne.

    ## 3. Metody

    | metoda | co robi | cechy |
    |---|---|---|
    | `axis` | oś kontrastu `d = normalize(mean(pos − neg))`, wynik tekstu `s · d` | bez uczenia wag, w pełni jawna, jeden wektor |
    | `logreg` | regresja logistyczna na embeddingach (pos=1, neg=0) | uczy wagi dla 1024 wymiarów, może uczyć się tematu |
    | `logreg_diff` | regresja logistyczna na różnicach par (pos−neg → 1, neg−pos → 0, bez wyrazu wolnego) | różnicowanie par usuwa wspólną treść tematyczną |
    | `tfidf` | TF-IDF (`char_wb`, n-gramy znaków 2-5, `sublinear_tf`) + regresja logistyczna | bez semantyki, tylko powierzchnia tekstu; wektoryzator dopasowany wyłącznie na zbiorze treningowym |

    Dla każdej metody trening na **tej samej kategorii** (`own`) albo na **wszystkich kategoriach** (`pooled`).

    ## 4. Ocena

    - **`auc_resid`** (metryka główna): AUC po usunięciu liniowego wpływu `log(długość)` dopasowanego na zbiorze treningowym. Skala: <0.55 brak · 0.55-0.65 słaby · 0.65-0.75 umiarkowany · 0.75-0.85 dobry · >0.85 silny.
    - **`len_auc`**: AUC samej długości tekstu (linia bazowa; pokazuje, ile daje sama długość).
    - **Podział par**: 200 losowych podziałów 50/50 na poziomie par; ± to odchylenie między podziałami.
    - **Podział po temacie** (leave-one-topic-out): trening na 4 tematach, test na 5.; deterministyczny, ok. 9-10 par testowych na temat; ± to odchylenie między tematami (wysoki szum).
    - **Kontrola etykiet**: losowa zamiana pos/neg w parach powinna dać ≈0.5.

    ## 5. Wyniki

    ### 5.1 `auc_resid`, podział par (średnia ± odchylenie)

    """
        + _table(cmp_pair)
        + r"""

    ### 5.2 `auc_resid`, podział po temacie (średnia ± odchylenie między tematami)

    """
        + _table(cmp_topic)
        + r"""

    ### 5.3 Linia bazowa długości (`len_auc`)

    | podział | """
        + " | ".join(_cats)
        + r""" |
    |---|"""
        + "---|" * len(_cats)
        + r"""
    | pary | """
        + _len_row(cmp_pair)
        + r""" |
    | temat | """
        + _len_row(cmp_topic)
        + r""" |

    ### 5.4 Przenoszenie między kategoriami (`axis`)

    Oś z jednej kategorii oceniana na innej: `auc_resid` od """
        + f"{min(_cross):.2f} do {max(_cross):.2f}"
        + r""". Częściowe przenoszenie jest zgodne z hipotezą wspólnego sygnału rejestru.

    ### 5.5 Kontrola kontrolna

    Losowa zamiana etykiet w parach daje `auc_resid` ≈ 0.46-0.55 dla wszystkich metod, więc kod oceny nie ma wycieku (m.in. TF-IDF jest dopasowywany tylko na zbiorze treningowym).

    ## 6. Wnioski

    1. **Najlepszy embedding vs TF-IDF (podział par, trening na tej samej kategorii):** """
        + "; ".join(
            f"`{c}`: embedding {_best_embed[c]:.2f} vs TF-IDF {_tfidf[c]:.2f}"
            for c in _cats
        )
        + r""". Sama powierzchnia tekstu dorównuje embeddingom lub je przebija, więc embeddingi nic nie wnoszą.
    2. **Wyciek tematu nie występuje:** wyniki przy podziale po temacie nie spadają względem podziału par.
    3. **Oś kontrastu wystarcza:** regresja logistyczna (zwykła i na różnicach) poprawia wynik o najwyżej ok. 0.03, czyli w granicach szumu.
    4. **Co faktycznie wykrywają modele:** TF-IDF opiera się na `bo`, `potem`, `więc`, `wiesz`, `ale`, `tak` (klasa `pos`) oraz `ponieważ`, `aby`, `następnie`, `również`, `oraz`, `dlatego` (klasa `neg`), czyli na rejestrze potocznym vs formalnym.
    5. **Teza:** embeddingi semantyczne kodują znaczenie, a badane zjawisko jest stylistyczne i dyskursowe. W tej konfiguracji ich wynik jest artefaktem przepisywania przez LLM, a nie dowodem na wykrywanie stylu ADHD.

    ## 7. Ograniczenia

    - `neg` to przepisane `pos`, więc różni je także gładkość LLM-a, nie tylko cecha ADHD.
    - `pos` jest wyobrażeniem LLM-a o mowie ADHD, a nie danymi klinicznymi ani samodeklarowanymi.
    - Residualizacja jest liniowa; `len_auc` dla `verbosity` rośnie przy podziale po temacie, więc długość może nie być w pełni usunięta.
    - Małe próby (45-50 par na kategorię, ok. 9-10 par na temat): różnice poniżej ok. 0.06 nie są istotne.
    - Nie wykonano: czułość na `C` regresji, wariant słowny TF-IDF do oceny, raportowanie minimum po temacie.

    ## 8. Dalsze kroki

    1. Niezależne `neg` w tym samym rejestrze potocznym, bez cechy ADHD, albo realne transkrypty; TF-IDF jako linia bazowa do pokonania.
    2. Reprezentacje stylu zamiast semantyki (patrz `notes/embedding-alternatives-research.md`).
    3. Cechy ręczne: powtórzenia, różnorodność leksykalna, wtrącenia, kompresja, perplexity/surprisal.
    4. Walidacja przykładów w potoku ekstrakcji (`notes/example-pair-validation-research.md`).

    Pełna wersja tekstowa: `notes/embeddings-experiment-final-report.md`.
    """
    )
    return


if __name__ == "__main__":
    app.run()
