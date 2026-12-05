import hashlib
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from loguru import logger

from adhd_screener.api import create_app, patient
from adhd_screener.app import bootstrap, demo
from adhd_screener.app.bootstrap import Services
from adhd_screener.contracts import PatientSession
from adhd_screener.infra.sqlite import Database
from tests.extraction_script import INTERVIEW_REPLY, scripted_llm
from tests.fakes import FakeAnonymiser, ScriptedLLM, make_services
from tests.unit.api.conftest import link, open_link

pytestmark = pytest.mark.unit

NAME = "Zbigniew Sentinelski"


def _stored(services: Services) -> bytes:
    db = Path(services.config.storage.db_path)
    return b"".join(p.read_bytes() for p in db.parent.glob(f"{db.name}*"))


def test_the_session_has_no_other_patient_fields() -> None:
    rows = Database(":memory:").conn.execute("PRAGMA table_info(patient_sessions)")
    assert [r[1] for r in rows] == [
        "id",
        "code",
        "population",
        "note",
        "token_hash",
        "expires_at",
        "status",
        "consented",
        "created_at",
    ]
    assert list(PatientSession.model_fields) == [
        "id",
        "code",
        "population",
        "note",
        "expires_at",
        "status",
        "consented",
        "created_at",
    ]


def test_unknown_expired_and_closed_links_get_410(
    services: Services, client: TestClient
) -> None:
    patient = TestClient(client.app)
    _, expired = services.sessions.create(
        "P0", "adult", datetime.now(UTC) - timedelta(days=1)
    )
    for token in ("nope", expired):
        assert (
            patient.post("/api/patient/session", json={"token": token}).status_code
            == 410
        )
    token = link(services)
    open_link(client, token).post("/api/patient/close")
    assert (
        patient.post("/api/patient/session", json={"token": token}).status_code == 410
    )


def test_a_patient_chats_after_consent_and_not_after_close(
    services: Services, client: TestClient
) -> None:
    patient = open_link(client, link(services))
    assert "<script>" in patient.get("/p").text
    assert patient.post("/api/patient/messages", json={"text": "a"}).status_code == 409
    greeting = patient.post("/api/patient/consent").json()["reply"]
    assert patient.post("/api/patient/consent").json()["reply"] == greeting
    reply = patient.post("/api/patient/messages", json={"text": "Dzień dobry."})
    assert reply.json() == {"reply": INTERVIEW_REPLY}
    sid = services.sessions.list()[0].id
    assert [t.text for t in services.sessions.transcript(sid).turns][0] == greeting
    assert len(services.sessions.transcript(sid).turns) == 3
    assert patient.post("/api/patient/close").status_code == 200
    assert patient.post("/api/patient/messages", json={"text": "a"}).status_code == 410
    (job,) = services.jobs.list()
    assert (job.kind, job.payload) == (
        "analyse",
        {"session_id": services.sessions.list()[0].id},
    )


def test_only_the_token_hash_is_stored(
    services: Services, client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    token = link(services)
    open_link(client, token)
    assert token.encode() not in _stored(services)
    assert hashlib.sha256(token.encode()).hexdigest().encode() in _stored(services)
    assert token not in caplog.text


def test_the_sentinel_name_is_stored_and_logged_nowhere(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    logs: list[str] = []
    handler = logger.add(logs.append, level="DEBUG")
    monkeypatch.setitem(
        bootstrap.ANONYMISERS, "ner", lambda config: FakeAnonymiser([NAME])
    )
    services = make_services(scripted_llm())
    client = TestClient(create_app(services, worker=False))
    patient = open_link(client, link(services))
    patient.post("/api/patient/consent")
    for text in (f"Nazywam się {NAME}.", f"{NAME} ma problem z koncentracją."):
        assert (
            patient.post("/api/patient/messages", json={"text": text}).status_code
            == 200
        )
    invalid = patient.post("/api/patient/messages", json={"txt": NAME})
    patient.post("/api/patient/close")
    logger.remove(handler)

    assert (invalid.status_code, NAME in invalid.text) == (422, False)
    assert NAME.encode() not in _stored(services)
    assert b"[OSOBA]" in _stored(services)
    assert NAME not in caplog.text + "".join(logs)
    assert not [j for j in services.jobs.list() if NAME in str(j.payload)]
    llm = services.llm
    assert isinstance(llm, ScriptedLLM)
    assert not [c for c in llm.calls if NAME in str(c["prompt"])]
    assert services.sessions.transcript(services.sessions.list()[0].id).turns


def test_the_api_serves_only_the_patient_side(services: Services) -> None:
    app = create_app(services, worker=False)
    assert set(app.openapi()["paths"]) == {
        "/api/patient/session",
        "/api/patient/consent",
        "/api/patient/messages",
        "/api/patient/close",
    }
    no_cookie = TestClient(app).post("/api/patient/consent")
    assert no_cookie.status_code == 401


def test_the_greeting_is_the_same_in_the_api_and_the_demo() -> None:
    assert patient.GREETING == demo.GREETING
