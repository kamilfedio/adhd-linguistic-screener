# ADHD Linguistic Screener

Praca inżynierska: proof of concept wspierania przesiewu ADHD na podstawie pisanego tekstu (czat).
**To nie jest narzędzie diagnostyczne.** Dane pacjentów są zawsze syntetyczne albo zanonimizowane.

demo: https://youtu.be/dZzwt8Htgkw

## O co w tym chodzi

1. Klinicysta wrzuca artykuły naukowe. Pipeline z LLM-em zamienia je na **fiszki**: jedna miara
   językowa, jeden kierunek zmiany (więcej/mniej), jedna populacja (dorośli/dzieci) i cytaty ze źródła.
   Np. „pętle L1: więcej, dorośli".
2. Klinicysta przegląda fiszki w konsoli (Streamlit), akceptuje je, odrzuca albo poprawia z pomocą asystenta.
   Zaakceptowane fiszki mają wersje, historię i są indeksowane (sqlite-vec), więc działa wyszukiwarka wiedzy.
3. Pacjent dostaje jednorazowy link i rozmawia z chatbotem, który na bieżąco anonimizuje to, co pisze
   (lokalny polski NER + regexy). Zamknięcie sesji wrzuca do kolejki analizę:
    - **rewizja 1**: miary liczone kodem, porównane z normą z PolEmo (ogony 2,5%),
    - **rewizja 2**: sędzia LLM potwierdza lub odrzuca kandydatów (powtórzenia, zaburzenia płynności),
      ocenia fiszki bez funkcji w kodzie i dopisuje notki z literatury.
4. Klinicysta czyta raport w konsoli. Pacjent nic nie widzi.

Zasada: LLM etykietuje i ocenia, a o odchyleniu decyduje kod. Embeddingi tylko wyszukują, nigdy nie decydują.

## Co jest w środku

- `src/adhd_screener/` — kod: `contracts`, `knowledge` (fiszki, retrieval), `screening` (miary, norma, raport),
  `judge`, `conversation` (chatbot), `infra` (SQLite, LLM, embeddingi), `app` (bootstrap, worker, przepływy),
  `api` (tylko strona pacjenta), `ui` (konsola Streamlit)
- `prompts/` — wszystkie prompty systemowe
- `tools/` — skrypty: seed, ewaluacje, budowanie normy
- `data/norms/` — plik normy PolEmo (reszta `data/` jest w gitignore)
- `deploy/` — docker compose (nginx, API, worker, ollama), jeszcze nigdy nie uruchomiony

## Jak uruchomić

Potrzebujesz Pythona 3.12 i [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env     # i uzupełnij
```

### Konfiguracja (`.env`)

- `OPEN_AI__URL`, `OPEN_AI__API_KEY`, `OPEN_AI__MODEL` — dowolny serwer zgodny z OpenAI
- `STORAGE__DB_PATH` — plik SQLite (domyślnie `data/app.db`)
- `API__CLINICIAN_PASSWORD` — hasło do konsoli, hash w formacie `salt_hex$scrypt_hex`:

    ```bash
    uv run python -c "import os, getpass; from adhd_screener.app.passwords import hash_password; print(hash_password(getpass.getpass(), os.urandom(16)))"
    ```

    Puste hasło = nikt się nie zaloguje.

- `API__SESSION_SECRET` — klucz do ciasteczka pacjenta (puste = losowy przy każdym starcie)

### Najszybciej: demo na sztucznych danych

```bash
uv run python tools/seed_demo.py --db /tmp/demo.db   # 13 fiszek, dokumenty, 7 sesji, raporty
STORAGE__DB_PATH=/tmp/demo.db uv run streamlit run src/adhd_screener/ui/app.py
```

Seed używa skryptowego LLM-a (nie kosztuje tokenów), ale ładuje model embeddingów PolDense, więc
pierwszy raz chwilę potrwa. Zawsze podawaj tymczasową ścieżkę, nie nadpisuj `data/app.db`.

### Konsola klinicysty

```bash
uv run streamlit run src/adhd_screener/ui/app.py
```

Zaloguj się hasłem z `.env`. Zakładki: Studio fiszek (ekstrakcja z artykułu), Analizy, Nowy link pacjenta, Wiedza.
Po zmianie CSS w `ui/styles.py` zrestartuj Streamlita, sam się nie przeładuje.

### Strona pacjenta i worker

```bash
uv run uvicorn --factory adhd_screener.api:create_app --no-access-log
```

## Testy i jakość

```bash
uv run pytest                 # RUN_SLOW_TESTS=1
uv run ruff check . && uv run ruff format .
uv run basedpyright
uv run lint-imports
```

Testy nie wołają prawdziwego LLM-a, embeddera ani NER-a i nie dotykają `data/app.db`.
