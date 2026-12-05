from dataclasses import fields
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from adhd_screener.app.analysis import run_analysis
from adhd_screener.app.panel import (
    DuplicateCodeError,
    WorkflowNumbers,
    accept_example,
    create_link,
    is_stuck,
    reject_example,
    reports_waiting_for_judge,
    workflow_numbers,
)
from tests.unit.app.populated import populate, sql, sql_numbers

pytestmark = pytest.mark.unit

LABELS = {
    "links_created": "Linki utworzone",
    "links_active": "Linki aktywne",
    "links_expired": "Linki wygasłe",
    "sessions_open": "Sesje otwarte",
    "sessions_closed": "Sesje zamknięte",
    "reports_waiting_for_judge": "Raporty czekające na judge",
    "cards_to_review": "Fiszki do przeglądu",
    "jobs_failed": "Nieudane zadania",
}


def test_the_numbers_equal_direct_sql_counts(tmp_path: Path) -> None:
    data = populate(tmp_path)
    numbers = workflow_numbers(data.services)
    got = {LABELS[f.name]: getattr(numbers, f.name) for f in fields(numbers)}
    assert got == sql_numbers(data.db_path)
    assert got["Linki utworzone"] == 5
    assert got["Linki aktywne"] == 1  # the three closed ones are not active
    assert got["Linki wygasłe"] == 1


def test_the_numbers_have_no_analysis_result_fields() -> None:
    assert {f.name for f in fields(WorkflowNumbers)} == set(LABELS)


def test_a_closed_session_is_neither_active_nor_expired(tmp_path: Path) -> None:
    data = populate(tmp_path)
    numbers = workflow_numbers(data.services)
    assert numbers.links_created == (
        numbers.links_active + numbers.links_expired + numbers.sessions_closed
    )


def test_only_a_queued_judge_job_on_an_unjudged_report_is_waiting(
    tmp_path: Path,
) -> None:
    data = populate(tmp_path)
    services = data.services
    assert reports_waiting_for_judge(services) == 1  # `waiting` only
    waiting_job = next(
        j
        for j in services.jobs.list("queued")
        if j.kind == "judge" and j.payload["session_id"] == data.waiting
    )
    services.jobs.done(waiting_job.id)
    assert reports_waiting_for_judge(services) == 0
    run_analysis(services, data.judged)  # a new unjudged revision and a new job
    assert reports_waiting_for_judge(services) == 1
    assert sql(data.db_path, "SELECT count(*) FROM jobs WHERE status = 'failed'") == 2


def test_an_erased_session_is_not_waiting(tmp_path: Path) -> None:
    data = populate(tmp_path)
    data.services.sessions.erase(data.waiting)
    assert reports_waiting_for_judge(data.services) == 0


def test_the_time_decides_active_and_expired(tmp_path: Path) -> None:
    data = populate(tmp_path)
    later = datetime.now(UTC) + timedelta(days=30)
    numbers = workflow_numbers(data.services, now=later)
    assert (numbers.links_active, numbers.links_expired) == (0, 2)
    assert is_stuck(data.services.sessions.get(data.stuck))
    assert not is_stuck(data.services.sessions.get(data.active))
    assert is_stuck(data.services.sessions.get(data.active), later)


def test_a_link_is_created_with_its_expiry_and_token(tmp_path: Path) -> None:
    services = populate(tmp_path).services
    now = datetime(2026, 11, 9, tzinfo=UTC)
    session, url = create_link(services, "Z-9", "kids", 7, "uwaga", now=now)
    assert session.expires_at == now + timedelta(days=7)
    assert url.startswith("/p#t=")
    assert services.sessions.by_token(url.removeprefix("/p#t=")) == session
    assert (session.code, session.population, session.note) == ("Z-9", "kids", "uwaga")


def test_accepting_and_rejecting_an_example_keeps_the_index_in_step(
    tmp_path: Path,
) -> None:
    services = populate(tmp_path).services
    assert accept_example(services, "ex-present").status == "accepted"
    assert reject_example(services, "ex-present").status == "rejected"
    assert reject_example(services, "ex-absent").status == "rejected"
    assert [e.status for e in services.examples.list()] == ["rejected", "rejected"]


@pytest.mark.parametrize("days", [0, 91])
def test_create_link_refuses_a_validity_out_of_range_and_stores_nothing(
    tmp_path: Path, days: int
) -> None:
    services = populate(tmp_path).services
    before = len(services.sessions.list())
    with pytest.raises(ValueError, match="days must be"):
        create_link(services, "BAD-DAYS", "adult", days)
    assert len(services.sessions.list()) == before


def test_a_duplicate_code_is_refused(tmp_path: Path) -> None:
    services = populate(tmp_path).services
    create_link(services, "DUP-1", "adult", 7)
    with pytest.raises(DuplicateCodeError):
        create_link(services, "DUP-1", "adult", 7)
    assert [s.code for s in services.sessions.list()].count("DUP-1") == 1
