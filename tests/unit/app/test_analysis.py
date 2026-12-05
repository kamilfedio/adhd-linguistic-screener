from datetime import UTC, datetime, timedelta

import pytest

from adhd_screener.app import cards as flows
from adhd_screener.app.analysis import run_analysis, run_judge
from adhd_screener.app.bootstrap import Services
from adhd_screener.app.sessions import close_session
from adhd_screener.app.worker import run_once
from tests.fakes import contract_card, make_services

pytestmark = pytest.mark.unit


@pytest.fixture
def services() -> Services:
    services = make_services()
    services.cards.add(contract_card("a"), actor="seed")
    flows.accept_card(services, "a", actor="dr")
    return services


def _session(services: Services) -> str:
    expires = datetime.now(UTC) + timedelta(days=1)
    sid = services.sessions.create("P7", "adult", expires)[0].id
    services.sessions.add_turn(sid, "patient", "Rano piję kawę i idę do pracy.")
    return sid


def _versions(services: Services, sid: str, revision: int) -> list[tuple[str, int]]:
    report = services.reports.get(sid, revision)
    assert [(c.id, c.version) for c in report.card_snapshots] == [
        (i.card_id, i.card_version) for i in report.items
    ]
    return [(i.card_id, i.card_version) for i in report.items]


def test_a_card_edit_leaves_the_old_revision_unchanged(services: Services) -> None:
    sid = _session(services)
    assert run_analysis(services, sid) == 1
    flows.approve_edit(services, "a", description="nowy opis", actor="dr")
    assert run_analysis(services, sid) == 2
    assert _versions(services, sid, 1) == [("a", 1)]
    assert services.reports.get(sid, 1).card_snapshots[0].description == "opis a"
    assert _versions(services, sid, 2) == [("a", 2)]
    assert services.reports.list(sid) == [1, 2]
    assert services.reports.get(sid, 2).provenance.anonymiser == "regex@2"
    assert services.reports.get(sid, 1).source == "P7"


def test_erasing_a_session_leaves_no_row(services: Services) -> None:
    sid, other = _session(services), _session(services)
    for s in (sid, other):
        close_session(services, s)
    while run_once(services):
        pass
    services.sessions.erase(sid)
    conn = services.sessions._db.conn  # pyright: ignore[reportPrivateUsage]
    for table, column in [
        ("patient_sessions", "id"),
        ("turns", "session_id"),
        ("reports", "session_id"),
        ("jobs", "json_extract(payload, '$.session_id')"),
    ]:
        counts = [
            conn.execute(
                f"SELECT count(*) FROM {table} WHERE {column} = ?",  # noqa: S608
                (s,),
            ).fetchone()[0]
            for s in (sid, other)
        ]
        # jobs: analyse + judge; reports: revision 1 and the judge's revision 2
        # (a one-sentence text is below the window minimum, so no LLM call)
        want = [0, 2] if table in ("jobs", "reports") else [0, 1]
        assert counts == want


def test_a_repeated_judge_job_adds_nothing(services: Services) -> None:
    sid = _session(services)
    close_session(services, sid)
    while run_once(services):
        pass
    assert services.reports.list(sid) == [1, 2]
    # a job for revision 1 or for the judged revision 2 returns the judged one
    assert run_judge(services, sid, 1) == 2
    assert run_judge(services, sid, 2) == 2
    assert services.reports.list(sid) == [1, 2]
