from __future__ import annotations

import json
import uuid
from collections.abc import Mapping, Sequence

from adhd_screener.contracts import Job, JobStatus

from .sqlite import Database, transaction

COLUMNS = "id, kind, status, payload, attempts, error"
MAX_ATTEMPTS = 3  # a job claimed this many times is poison: failed, not run again


def _job(row: Sequence[object]) -> Job:
    return Job.model_validate(
        dict(zip(COLUMNS.split(", "), row, strict=True))
        | {"payload": json.loads(str(row[3]))}
    )


class SqliteJobQueue:
    def __init__(self, database: Database) -> None:
        self._db = database

    def enqueue(self, kind: str, payload: Mapping[str, str | int]) -> Job:
        job_id = uuid.uuid4().hex
        with transaction(self._db.conn) as conn:
            conn.execute(
                "INSERT INTO jobs (id, kind, payload) VALUES (?, ?, ?)",
                (job_id, kind, json.dumps(payload)),
            )
        return self.get(job_id)

    def claim(self) -> Job | None:
        with transaction(self._db.conn) as conn:
            conn.execute(
                "UPDATE jobs SET status = 'failed', error = 'TooManyAttempts' "
                "WHERE status = 'queued' AND attempts >= ?",
                (MAX_ATTEMPTS,),
            )
            rows = conn.execute(
                "UPDATE jobs SET status = 'running', attempts = attempts + 1 "  # noqa: S608
                "WHERE seq = (SELECT seq FROM jobs WHERE status = 'queued' "
                f"ORDER BY seq LIMIT 1) RETURNING {COLUMNS}"
            ).fetchall()
        return _job(rows[0]) if rows else None

    def _set(self, job_id: str, status: JobStatus, error: str | None = None) -> None:
        with transaction(self._db.conn) as conn:
            conn.execute(
                "UPDATE jobs SET status = ?, error = ? WHERE id = ?",
                (status, error, job_id),
            )

    def done(self, job_id: str) -> None:
        self._set(job_id, "done")

    def fail(self, job_id: str, error: str) -> None:
        self._set(job_id, "failed", error)

    def requeue_running(self) -> None:
        """One worker is assumed: a job still `running` at its start was cut off."""
        with transaction(self._db.conn) as conn:
            conn.execute("UPDATE jobs SET status = 'queued' WHERE status = 'running'")

    def get(self, job_id: str) -> Job:
        conn = self._db.conn
        with conn.lock:
            row = conn.execute(
                f"SELECT {COLUMNS} FROM jobs WHERE id = ?",  # noqa: S608
                (job_id,),
            ).fetchone()
        if row is None:
            raise KeyError(job_id)
        return _job(row)

    def list(self, status: JobStatus | None = None) -> list[Job]:
        conn = self._db.conn
        with conn.lock:
            rows = conn.execute(
                f"SELECT {COLUMNS} FROM jobs WHERE ? IS NULL OR status = ? "  # noqa: S608
                "ORDER BY seq",
                (status, status),
            ).fetchall()
        return [_job(r) for r in rows]
