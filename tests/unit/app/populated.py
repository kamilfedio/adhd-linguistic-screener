"""A populated tmp-SQLite `Services` for the clinician panel tests.

Cards, sessions, reports, jobs and examples all live in `<tmp>/app.db`, so the
panel numbers can be checked against plain SQL. No real LLM, no PolDense.
"""

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from adhd_screener.app import cards as flows
from adhd_screener.app.analysis import run_analysis
from adhd_screener.app.bootstrap import Services, build
from adhd_screener.config import AdaptersConfig, Config, StorageConfig
from adhd_screener.contracts import Document, Example, ExampleLabel
from tests.fakes import HashEmbedder, ScriptedLLM
from tests.unit.screening.cards import contract_card
from tests.unit.screening.test_analysis import filler

PATIENT_TEXT = "<b>sekretny</b> ![x](http://evil.example/p.png)"
REPEATS = "ja ja chcę chcę powiedzieć powiedzieć że że to to jest jest ważne ważne"


@dataclass(frozen=True)
class Populated:
    services: Services
    db_path: Path
    active: str  # open, not expired
    stuck: str  # open and past its expiry, with turns
    waiting: str  # closed, report without a judge pass, judge job queued
    judged: str  # closed, newest revision judged, judge job still queued
    judge_failed: str  # closed, report without a judge pass, judge job failed


def build_services(tmp_path: Path) -> Services:
    config = Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        adapters=AdaptersConfig(ingestor="plain_text"),
        storage=StorageConfig(db_path=tmp_path / "app.db"),
    )
    return build(config, llm=ScriptedLLM(), embedder=HashEmbedder())


def _session(services: Services, code: str, days: float, text: str = REPEATS) -> str:
    expires = datetime.now(UTC) + timedelta(days=days)
    sid = services.sessions.create(code, "adult", expires)[0].id
    services.sessions.add_turn(sid, "assistant", "Dzień dobry.")
    services.sessions.add_turn(sid, "patient", f"{filler(70)} {text} {PATIENT_TEXT}")
    return sid


def _analysed(services: Services, code: str) -> str:
    sid = _session(services, code, 3)
    services.sessions.close(sid)
    run_analysis(services, sid)
    return sid


def _judge_job_id(services: Services, sid: str) -> str:
    return next(
        j.id
        for j in services.jobs.list()
        if j.kind == "judge" and j.payload["session_id"] == sid
    )


def populate(tmp_path: Path) -> Populated:
    services = build_services(tmp_path)
    accepted = contract_card("repetitions", "more")
    services.cards.add(accepted.model_copy(update={"status": "accepted"}), actor="t")
    flows.approve_edit(services, accepted.id, description="nowy opis", actor="t")
    for name in ("p1", "p2"):
        services.cards.add(contract_card(name, "less", card_id=name), actor="t")
    doc = Document(id="d1", title="Artykuł testowy", source="a.md", text="")
    services.cards.save_extraction(
        doc, [contract_card("ald", "less", card_id="from-doc")], actor="t"
    )

    active = _session(services, "A-1", 7)
    stuck = _session(services, "B-2", -1)
    waiting = _analysed(services, "C-3")
    judged = _analysed(services, "D-4")
    base = services.reports.get(judged, 1)
    done = base.provenance.model_copy(update={"judge_pass": "fake:abc"})
    services.reports.add(judged, base.model_copy(update={"provenance": done}))
    failed = _analysed(services, "E-5")
    services.jobs.fail(_judge_job_id(services, failed), "KeyError")
    services.jobs.fail(services.jobs.enqueue("extract", {"path": "x.md"}).id, "OSError")

    pairs: tuple[tuple[ExampleLabel, str], ...] = (
        ("present", REPEATS),
        ("absent", "zwykły tekst"),
    )
    for label, text in pairs:
        services.examples.add(
            Example(
                id=f"ex-{label}",
                card_id=accepted.id,
                card_version=2,
                metric_key="repetitions",
                text=text,
                label=label,
            )
        )
    return Populated(
        services, tmp_path / "app.db", active, stuck, waiting, judged, failed
    )


def sql(db_path: Path, query: str, *args: object) -> int:
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(query, args).fetchone()[0]
    finally:
        conn.close()


WAITING_SQL = """
SELECT count(DISTINCT json_extract(j.payload, '$.session_id')) FROM jobs j
WHERE j.kind = 'judge' AND j.status IN ('queued', 'running')
AND EXISTS (SELECT 1 FROM reports r
            WHERE r.session_id = json_extract(j.payload, '$.session_id'))
AND (SELECT json_extract(r.body, '$.provenance.judge_pass') FROM reports r
     WHERE r.session_id = json_extract(j.payload, '$.session_id')
     ORDER BY r.revision DESC LIMIT 1) IS NULL
"""


def sql_numbers(db_path: Path) -> dict[str, int]:
    """The panel numbers by their labels, from plain SQL."""
    now = datetime.now(UTC).isoformat()
    return {
        "Linki utworzone": sql(db_path, "SELECT count(*) FROM patient_sessions"),
        "Linki aktywne": sql(
            db_path,
            "SELECT count(*) FROM patient_sessions "
            "WHERE status = 'open' AND expires_at > ?",
            now,
        ),
        "Linki wygasłe": sql(
            db_path,
            "SELECT count(*) FROM patient_sessions "
            "WHERE status = 'open' AND expires_at <= ?",
            now,
        ),
        "Sesje otwarte": sql(
            db_path, "SELECT count(*) FROM patient_sessions WHERE status = 'open'"
        ),
        "Sesje zamknięte": sql(
            db_path, "SELECT count(*) FROM patient_sessions WHERE status = 'closed'"
        ),
        "Raporty czekające na judge": sql(db_path, WAITING_SQL),
        "Fiszki do przeglądu": sql(
            db_path, "SELECT count(*) FROM cards WHERE status = 'proposed'"
        ),
        "Nieudane zadania": sql(
            db_path, "SELECT count(*) FROM jobs WHERE status = 'failed'"
        ),
    }
