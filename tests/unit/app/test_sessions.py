from datetime import UTC, datetime, timedelta

import pytest

from adhd_screener.app.analysis import run_analysis
from adhd_screener.app.bootstrap import Services
from adhd_screener.app.sessions import close_session
from adhd_screener.app.worker import run_once
from tests.fakes import make_services

pytestmark = pytest.mark.unit


@pytest.fixture
def services() -> Services:
    return make_services()


def _session(services: Services) -> str:
    expires = datetime.now(UTC) + timedelta(days=1)
    sid = services.sessions.create("P7", "adult", expires)[0].id
    services.sessions.add_turn(sid, "patient", "Rano piję kawę i idę do pracy.")
    return sid


def _analyse_jobs(services: Services) -> list[str]:
    return [j.status for j in services.jobs.list() if j.kind == "analyse"]


def test_closing_twice_enqueues_one_analyse_job(services: Services) -> None:
    sid = _session(services)
    first = close_session(services, sid)
    assert first is not None
    assert close_session(services, sid) is None
    assert _analyse_jobs(services) == ["queued"]


def test_a_running_analyse_job_is_not_duplicated(services: Services) -> None:
    sid = _session(services)
    close_session(services, sid)
    assert services.jobs.claim() is not None
    assert close_session(services, sid) is None
    assert _analyse_jobs(services) == ["running"]


def test_a_session_with_a_report_is_not_analysed_again(services: Services) -> None:
    sid = _session(services)
    run_analysis(services, sid)
    assert close_session(services, sid) is None
    assert _analyse_jobs(services) == []


def test_a_failed_analyse_job_can_be_replaced(services: Services) -> None:
    sid = _session(services)
    job = close_session(services, sid)
    assert job is not None
    services.jobs.fail(job.id, "Boom")
    assert close_session(services, sid) is not None
    assert _analyse_jobs(services) == ["failed", "queued"]


def test_other_sessions_are_independent(services: Services) -> None:
    a, b = _session(services), _session(services)
    assert close_session(services, a) is not None
    assert close_session(services, b) is not None
    while run_once(services):
        pass
    assert _analyse_jobs(services) == ["done", "done"]
