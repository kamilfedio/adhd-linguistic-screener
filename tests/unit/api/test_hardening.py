import base64
import json
import re
from pathlib import Path

import itsdangerous
import pytest
from fastapi.testclient import TestClient

from adhd_screener.api import create_app
from adhd_screener.api.patient import PAGE
from adhd_screener.app.bootstrap import Services
from tests.fakes import make_services
from tests.unit.api.conftest import link, open_link

pytestmark = pytest.mark.unit


@pytest.fixture
def patient(services: Services, client: TestClient) -> TestClient:
    patient = open_link(client, link(services))
    patient.post("/api/patient/consent")
    return patient


def _turns(services: Services) -> list[str]:
    sid = services.sessions.list()[0].id
    return [t.text for t in services.sessions.transcript(sid).turns]


@pytest.mark.parametrize(
    "text", ["", "   \n ", "a" * 4001], ids=["empty", "blank", "too_long"]
)
def test_a_bad_patient_message_is_422(patient: TestClient, text: str) -> None:
    response = patient.post("/api/patient/messages", json={"text": text})
    assert (response.status_code, response.json()) == (
        422,
        {"detail": "invalid request"},
    )


def test_a_patient_message_is_stripped_and_limited_after_strip(
    services: Services, patient: TestClient
) -> None:
    text = "  " + "a" * 4000 + " \n"
    assert patient.post("/api/patient/messages", json={"text": text}).status_code == 200
    assert _turns(services)[1] == "a" * 4000


def test_a_patient_with_an_erased_session_gets_410(
    services: Services, patient: TestClient
) -> None:
    services.sessions.erase(services.sessions.list()[0].id)
    assert patient.post("/api/patient/consent").status_code == 410
    assert patient.post("/api/patient/messages", json={"text": "a"}).status_code == 410


def test_chat_page_treats_404_like_410() -> None:
    assert "404: EXPIRED" in PAGE.read_text(encoding="utf-8")


def test_the_session_cookie_is_secure_only_when_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def cookie(secure: str | None) -> str:
        if secure is not None:
            monkeypatch.setenv("API__COOKIE_SECURE", secure)
        services = make_services()
        client = TestClient(create_app(services, worker=False))
        token = link(services, f"C-{secure}")
        response = client.post("/api/patient/session", json={"token": token})
        return response.headers["set-cookie"]

    assert "secure" not in cookie(None).lower()
    assert "secure" in cookie("true").lower()


def test_an_unedited_env_example_does_not_give_a_forgeable_patient_cookie(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = Path(__file__).resolve().parents[3]
    match = re.search(
        r"^API__SESSION_SECRET=(.*)$", (root / ".env.example").read_text(), re.M
    )
    assert match
    secret = match.group(1).strip("'\"")
    monkeypatch.setenv("API__SESSION_SECRET", secret)
    services = make_services()
    link(services)
    client = TestClient(create_app(services, worker=False))
    session = {"role": "patient", "session_id": services.sessions.list()[0].id}
    payload = base64.b64encode(json.dumps(session).encode())
    cookie = itsdangerous.TimestampSigner(secret).sign(payload).decode()
    client.cookies.set("session", cookie)
    assert client.post("/api/patient/consent").status_code == 401
