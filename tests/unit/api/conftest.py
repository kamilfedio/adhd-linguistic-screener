import pytest
from fastapi.testclient import TestClient

from adhd_screener.api import create_app
from adhd_screener.app.bootstrap import Services
from adhd_screener.app.panel import create_link
from tests.extraction_script import scripted_llm
from tests.fakes import make_services


@pytest.fixture
def services() -> Services:
    return make_services(scripted_llm())


@pytest.fixture
def client(services: Services) -> TestClient:
    return TestClient(create_app(services, worker=False))


def link(services: Services, code: str = "P1") -> str:
    """The clinician creates a link (Streamlit calls the same flow); its token."""
    _, url = create_link(services, code, "adult", 1)
    return url.removeprefix("/p#t=")


def open_link(client: TestClient, token: str) -> TestClient:
    """A patient's browser that exchanged the link token for the session cookie."""
    patient = TestClient(client.app)
    assert (
        patient.post("/api/patient/session", json={"token": token}).status_code == 200
    )
    return patient
