import hashlib
import secrets
import uuid
from datetime import UTC, datetime
from typing import Literal

from adhd_screener.contracts import PatientSession, Population, Transcript, Turn

from .sqlite import Database, transaction

COLUMNS = "id, code, population, note, expires_at, status, consented, created_at"


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class SqliteSessions:
    def __init__(self, database: Database) -> None:
        self._db = database

    def _write(self, sql: str, *args: object) -> None:
        with transaction(self._db.conn) as conn:
            conn.execute(sql, args)

    def _find(self, column: str, value: str | None) -> list[PatientSession]:
        conn = self._db.conn
        with conn.lock:
            rows = conn.execute(
                f"SELECT {COLUMNS} FROM patient_sessions "  # noqa: S608
                f"WHERE ? IS NULL OR {column} = ? ORDER BY created_at",
                (value, value),
            ).fetchall()
        return [
            PatientSession.model_validate(
                dict(zip(COLUMNS.split(", "), r, strict=True))
            )
            for r in rows
        ]

    def create(
        self, code: str, population: Population, expires_at: datetime, note: str = ""
    ) -> tuple[PatientSession, str]:
        session_id, token = uuid.uuid4().hex, secrets.token_urlsafe(32)
        self._write(
            "INSERT INTO patient_sessions VALUES (?, ?, ?, ?, ?, ?, 'open', 0, ?)",
            session_id,
            code,
            population,
            note,
            _hash(token),
            expires_at.isoformat(),
            datetime.now(UTC).isoformat(),
        )
        return self.get(session_id), token

    def by_token(self, token: str) -> PatientSession | None:
        return next(iter(self._find("token_hash", _hash(token))), None)

    def get(self, session_id: str) -> PatientSession:
        sessions = self._find("id", session_id)
        if not sessions:
            raise KeyError(session_id)
        return sessions[0]

    def list(self) -> list[PatientSession]:
        return self._find("id", None)

    def consent(self, session_id: str) -> None:
        self._write(
            "UPDATE patient_sessions SET consented = 1 WHERE id = ?", session_id
        )

    def add_turn(
        self, session_id: str, role: Literal["patient", "assistant"], text: str
    ) -> None:
        self._write(
            "INSERT INTO turns SELECT ?, count(*), ?, ? FROM turns "
            "WHERE session_id = ? HAVING (SELECT status FROM patient_sessions "
            "WHERE id = ?) = 'open'",
            session_id,
            role,
            text,
            session_id,
            session_id,
        )

    def transcript(self, session_id: str) -> Transcript:
        conn = self._db.conn
        with conn.lock:
            rows = conn.execute(
                "SELECT idx, role, text FROM turns WHERE session_id = ? ORDER BY idx",
                (session_id,),
            ).fetchall()
        turns = tuple(Turn(index=i, role=role, text=text) for i, role, text in rows)
        return Transcript(id=session_id, session_id=session_id, turns=turns)

    def replace_turn(self, session_id: str, index: int, text: str) -> None:
        self._write(
            "UPDATE turns SET text = ? WHERE session_id = ? AND idx = ?",
            text,
            session_id,
            index,
        )

    def close(self, session_id: str) -> None:
        self._write(
            "UPDATE patient_sessions SET status = 'closed', token_hash = NULL "
            "WHERE id = ?",
            session_id,
        )

    def erase(self, session_id: str) -> None:
        with transaction(self._db.conn) as conn:
            conn.execute(
                "DELETE FROM jobs WHERE json_extract(payload, '$.session_id') = ?",
                (session_id,),
            )
            conn.execute("DELETE FROM patient_sessions WHERE id = ?", (session_id,))
        with self._db.conn.lock:
            self._db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
