# Wdrożenie demo (`deploy/`)

nginx → `api` (FastAPI: tylko strona i trasy pacjenta), `worker` (kolejka zadań), `ollama` (modele lokalnie, NR1). Baza: jeden plik SQLite (D4) na wspólnym wolumenie `db`. Obraz `adhd-screener:demo` jest jeden dla `api` i `worker`.

## Decyzja: osobny `worker`

`uvicorn --factory adhd_screener.api:create_app` zawsze uruchamia wątek workera (`create_app(worker=True)`, brak przełącznika w env). Żeby nie mieć dwóch workerów, `api` startuje z `deploy/serve_api.py` (`create_app(worker=False)`), a zadania wykonuje serwis `worker` (`python -m adhd_screener.app.worker`). Jedna kolejka, jeden proces zadań; dzierżawa zadania nie ma właściciela (zob. CLAUDE.md), więc nie skaluj `worker` powyżej 1.

## Start

```bash
cp .env.example deploy/.env      # ustaw sekret (niżej); plik jest w .gitignore
docker compose -f deploy/docker-compose.yml build
# (opcjonalnie) dane demo PRZED startem workera, zob. "Dane demo"
docker compose -f deploy/docker-compose.yml up -d
```

`API__SESSION_SECRET` jest w `.env.example` pusty. `docker compose` kończy się błędem (`set API__SESSION_SECRET`), dopóki nie jest ustawiony, więc demo nie wystartuje z publicznym kluczem cookie. `OPEN_AI__MODEL` ma w `.env.example` wartość `gemma4` (tag, który pobrałeś do Ollamy).

```bash
openssl rand -hex 32            # wartość API__SESSION_SECRET
```

Hasło klinicysty (`API__CLINICIAN_PASSWORD`) czyta tylko konsola Streamlit, która nie jest częścią tego compose'a.

Sekretów nie ma w plikach repozytorium ani w obrazie (`.dockerignore` pomija `.env`). Compose nie używa `env_file`: do kontenerów trafia tylko jawna lista `environment:` (wartości z `deploy/.env` przez interpolację `${...}`), więc np. `OPENAI_API_KEY` z deweloperskiego `.env` nigdy tam nie dociera. `API__COOKIE_SECURE` (domyślnie `false`) ustaw na `true`, gdy nginx obsługuje HTTPS.

Healthchecki: `api` (`/openapi.json`), `nginx` (`/healthz`, odpowiada sam nginx). Worker nie ma healthchecka; jest jeden, a zadanie przerwane jego awarią wraca do kolejki przy jego starcie. nginx rozwiązuje adres `api` przy każdym żądaniu (`resolver 127.0.0.11`), więc odtworzony kontener `api` nie zostawia nieaktualnego IP. Obraz `ollama` jest przypięty do tagu: sprawdź, czy ten tag obsługuje Twój model.

## Model w Ollamie

```bash
docker compose -f deploy/docker-compose.yml exec ollama ollama pull <tag gemma4>
# deploy/.env: OPEN_AI__MODEL=<ten sam tag>
docker compose -f deploy/docker-compose.yml up -d api worker
```

Port Ollamy nie jest publikowany; `api` i `worker` łączą się z `http://ollama:11434/v1`. Przejście z gpt-4o-mini na gemma4 wymaga najpierw ponownej ewaluacji ekstrakcji (CLAUDE.md). Modele HF (PolDense, FastPDN) pobierają się przy pierwszym użyciu do wolumenu `hf` (potrzebny internet przy pierwszym uruchomieniu).

## Dane demo

Kolejność: najpierw seed, potem `up`. Worker (i `api`) migrują `/data/app.db` i odpytują kolejkę zaraz po starcie.

```bash
docker compose -f deploy/docker-compose.yml run --rm --no-deps api python tools/seed_demo.py --db /data/app.db
docker compose -f deploy/docker-compose.yml up -d
```

Seed zapisuje do pustej bazy (także takiej, którą worker już utworzył, ale bez danych); baza z danymi jest odrzucana (`FileExistsError`). `--force` kasuje pliki bazy, więc używaj go tylko przy zatrzymanych `api` i `worker` (`docker compose ... stop api worker`).

Seed wymaga plików wejściowych, których `.dockerignore` nie kopiuje (`data/` poza `data/norms`); jeśli `tools/seed_demo.py` ich potrzebuje, zamontuj je jako wolumen.

## Sprawdzenie

```bash
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8080/p   # 200: strona czatu pacjenta
```

API nie ma tras klinicysty. Linki pacjenta (`/p#t=<token>`) tworzy konsola Streamlit (zakładka „Nowy link pacjenta”), która nie jest częścią tego compose'a: w tym wdrożeniu nikt nie może utworzyć linku, dopóki konsola nie działa na tej samej bazie.

## nginx

- Proxy: `/p` i `/api/patient/`; każda inna ścieżka dostaje 404.
- Log dostępu bez query i ciał (`$uri`); dla `/p` i `/api/patient/` wyłączony. Fragment URL z tokenem i tak nie trafia na serwer.
- Nagłówki: `Referrer-Policy: no-referrer`, `X-Content-Type-Options`, `X-Frame-Options`, `Cache-Control: no-store`.
- Limit ciała żądania: 1 MB.
- Port hosta: `HTTP_PORT` (domyślnie 8080).

## HTTPS (opcjonalnie)

Wstaw `fullchain.pem` i `privkey.pem` do `deploy/certs/`, odkomentuj w `docker-compose.yml` port `443:443` i wolumen `./certs`, w `nginx.conf` odkomentuj blok `listen 443 ssl` (skopiuj do niego nagłówki i lokacje, dodaj `Strict-Transport-Security`) i zamień serwer na porcie 80 na przekierowanie. Bez HTTPS demo nadaje się tylko do sieci zaufanej / `localhost`.

## Nie zweryfikowano

Plik został napisany bez działającego Dockera: obraz nie był budowany, a `docker compose config` i `nginx -t` nie były uruchamiane. Test `tests/unit/test_deploy_files.py` sprawdza strukturę YAML, a `docker compose config` (działa bez demona; test pomija się tylko bez CLI Dockera z pluginem compose) walidację pliku.
