import sqlite3
import time
from collections.abc import Callable

from loguru import logger

from adhd_screener.app.analysis import run_analysis, run_judge
from adhd_screener.app.bootstrap import Services, build
from adhd_screener.app.examples import generate_examples
from adhd_screener.contracts import Job

SETTLE_TRIES = 5

HANDLERS: dict[str, Callable[[Services, Job], object]] = {
    "analyse": lambda services, job: run_analysis(
        services, str(job.payload["session_id"])
    ),
    "judge": lambda services, job: run_judge(
        services,
        str(job.payload["session_id"]),
        int(job.payload["revision"]),
    ),
    "examples": lambda services, job: generate_examples(
        services, str(job.payload["card_id"])
    ),
}


def _settle(settle: Callable[..., None], *args: str) -> None:
    """done/fail on a locked database: retry briefly, else the job stays running
    until the worker restarts."""
    for attempt in range(SETTLE_TRIES):
        try:
            return settle(*args)
        except sqlite3.OperationalError as e:
            logger.warning("worker: {} (try {})", e, attempt + 1)
            time.sleep(1)


def run_once(services: Services) -> bool:
    job = services.jobs.claim()
    if job is None:
        return False
    try:
        HANDLERS[job.kind](services, job)
    except Exception as e:
        _settle(services.jobs.fail, job.id, type(e).__name__)
    else:
        _settle(services.jobs.done, job.id)
    return True


def run_forever(services: Services, poll_s: float = 1.0) -> None:
    services.jobs.requeue_running()
    while True:
        try:
            idle = not run_once(services)
        except sqlite3.OperationalError as e:
            logger.warning("worker: {}", e)
            idle = True
        if idle:
            time.sleep(poll_s)


if __name__ == "__main__":
    run_forever(build())
