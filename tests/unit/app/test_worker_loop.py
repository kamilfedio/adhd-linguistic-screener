import sqlite3

import pytest

from adhd_screener.app import worker
from adhd_screener.app.bootstrap import Services
from adhd_screener.infra.sqlite import Database
from adhd_screener.infra.sqlite_jobs import MAX_ATTEMPTS, SqliteJobQueue
from tests.fakes import make_services

pytestmark = pytest.mark.unit


@pytest.fixture
def services() -> Services:
    return make_services()


class StopLoopError(Exception):
    pass


def test_a_job_cut_off_by_a_crash_runs_again_when_the_worker_starts(
    services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = services.jobs.enqueue("analyse", {"session_id": "s"})
    assert services.jobs.claim() is not None  # the worker died while running it

    def stop(_: Services) -> bool:
        raise StopLoopError

    monkeypatch.setattr(worker, "run_once", stop)
    with pytest.raises(StopLoopError):
        worker.run_forever(services)
    assert services.jobs.get(job.id).status == "queued"


def test_a_poison_job_is_failed_not_run(services: Services) -> None:
    job = services.jobs.enqueue("analyse", {"session_id": "missing"})
    for _ in range(MAX_ATTEMPTS):
        assert services.jobs.claim() is not None
        services.jobs.requeue_running()
    assert not worker.run_once(services)
    failed = services.jobs.get(job.id)
    assert (failed.status, failed.error) == ("failed", "TooManyAttempts")


def test_the_loop_survives_a_locked_database(
    services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def flaky(_: Services) -> bool:
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        raise StopLoopError

    monkeypatch.setattr(worker, "run_once", flaky)
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    with pytest.raises(StopLoopError):
        worker.run_forever(services)
    assert len(calls) == 2


def test_done_is_retried_after_a_locked_database(
    services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = services.jobs.enqueue("analyse", {"session_id": "missing"})
    monkeypatch.setitem(worker.HANDLERS, "analyse", lambda *_: None)
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    done = services.jobs.done
    calls = []

    def flaky(job_id: str) -> None:
        calls.append(1)
        if len(calls) == 1:
            raise sqlite3.OperationalError("database is locked")
        done(job_id)

    monkeypatch.setattr(services.jobs, "done", flaky)
    assert worker.run_once(services)
    assert len(calls) == 2
    assert services.jobs.get(job.id).status == "done"


def test_a_job_erased_while_running_does_not_stop_the_worker() -> None:
    jobs = SqliteJobQueue(Database(":memory:"))
    job = jobs.enqueue("analyse", {"session_id": "s"})
    assert jobs.claim() is not None
    jobs._db.conn.execute("DELETE FROM jobs")  # pyright: ignore[reportPrivateUsage]
    jobs.fail(job.id, "KeyError")
    jobs.done(job.id)
