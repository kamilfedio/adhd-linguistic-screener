from adhd_screener.contracts import AnalysisReport

from .sqlite import Database, transaction


class SqliteReports:
    def __init__(self, database: Database) -> None:
        self._db = database

    def add(self, session_id: str, report: AnalysisReport) -> int:
        with transaction(self._db.conn) as conn:
            (revision,) = conn.execute(
                "INSERT INTO reports (session_id, revision, body) "
                "SELECT ?, coalesce(max(revision), 0) + 1, ? FROM reports "
                "WHERE session_id = ? RETURNING revision",
                (session_id, report.model_dump_json(), session_id),
            ).fetchone()
        return revision

    def get(self, session_id: str, revision: int) -> AnalysisReport:
        conn = self._db.conn
        with conn.lock:
            row = conn.execute(
                "SELECT body FROM reports WHERE session_id = ? AND revision = ?",
                (session_id, revision),
            ).fetchone()
        if row is None:
            raise KeyError(revision)
        return AnalysisReport.model_validate_json(row[0])

    def list(self, session_id: str) -> list[int]:
        conn = self._db.conn
        with conn.lock:
            rows = conn.execute(
                "SELECT revision FROM reports WHERE session_id = ? ORDER BY revision",
                (session_id,),
            ).fetchall()
        return [r[0] for r in rows]
