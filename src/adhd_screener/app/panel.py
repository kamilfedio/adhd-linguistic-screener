from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from adhd_screener.app.bootstrap import Services
from adhd_screener.contracts import Example, PatientSession, Population
from adhd_screener.screening.metrics import METRICS

MAX_DAYS = 90


@dataclass(frozen=True)
class WorkflowNumbers:
    links_created: int
    links_active: int
    links_expired: int
    sessions_open: int
    sessions_closed: int
    reports_waiting_for_judge: int
    cards_to_review: int
    jobs_failed: int


def _is_expired(session: PatientSession, now: datetime) -> bool:
    return session.status == "open" and session.expires_at <= now


def reports_waiting_for_judge(services: Services) -> int:
    pending = services.jobs.list("queued") + services.jobs.list("running")
    waiting = {str(job.payload["session_id"]) for job in pending if job.kind == "judge"}
    count = 0
    for session_id in waiting:
        revisions = services.reports.list(session_id)
        if revisions:
            latest = services.reports.get(session_id, revisions[-1])
            count += latest.provenance.judge_pass is None
    return count


def workflow_numbers(
    services: Services, now: datetime | None = None
) -> WorkflowNumbers:
    now = now or datetime.now(UTC)
    sessions = services.sessions.list()
    expired = sum(_is_expired(s, now) for s in sessions)
    closed = sum(s.status == "closed" for s in sessions)
    return WorkflowNumbers(
        links_created=len(sessions),
        links_active=len(sessions) - closed - expired,
        links_expired=expired,
        sessions_open=len(sessions) - closed,
        sessions_closed=closed,
        reports_waiting_for_judge=reports_waiting_for_judge(services),
        cards_to_review=len(services.cards.list("proposed")),
        jobs_failed=len(services.jobs.list("failed")),
    )


def is_stuck(session: PatientSession, now: datetime | None = None) -> bool:
    """An open session past its expiry: the patient cannot close it any more."""
    return _is_expired(session, now or datetime.now(UTC))


class DuplicateCodeError(ValueError):
    pass


def create_link(
    services: Services,
    code: str,
    population: Population,
    days: int,
    note: str = "",
    now: datetime | None = None,
) -> tuple[PatientSession, str]:
    if not 1 <= days <= MAX_DAYS:
        raise ValueError(f"days must be 1..{MAX_DAYS}")
    if any(s.code == code for s in services.sessions.list()):
        raise DuplicateCodeError(f"code {code!r} already has a link")
    expires_at = (now or datetime.now(UTC)) + timedelta(days=days)
    session, token = services.sessions.create(code, population, expires_at, note)
    return session, f"/p#t={token}"


def accept_example(services: Services, example_id: str) -> Example:
    """Accept an example and index it for the judge (like the accept route)."""
    example = services.examples.set_status(example_id, "accepted")
    services.example_index.index(example)
    return example


def reject_example(services: Services, example_id: str) -> Example:
    """Reject an example; an accepted one also leaves the index."""
    previous = services.examples.get(example_id)
    example = services.examples.set_status(example_id, "rejected")
    if previous.status == "accepted":
        services.example_index.forget([example_id])
    return example


def measure_name(key: str) -> str:
    """The Polish name of a measure of the registry; an unknown key as it is."""
    return METRICS[key].name if key in METRICS else key


def judge_label(judge_pass: str) -> str:
    """`judge:hash` shortened for display: the judge name and 8 chars of the hash."""
    name, _, digest = judge_pass.partition(":")
    return f"{name}:{digest[:8]}" if digest else name
