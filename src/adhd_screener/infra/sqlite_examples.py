from adhd_screener.contracts import Example

from .sqlite import Database, transaction

COLUMNS = "id, card_id, card_version, metric_key, text, label, status"


class SqliteExamples:
    def __init__(self, database: Database) -> None:
        self._db = database

    def _rows(self, sql: str, *args: object) -> list[Example]:
        conn = self._db.conn
        with conn.lock:
            rows = conn.execute(f"SELECT {COLUMNS} FROM examples {sql}", args)  # noqa: S608
            return [
                Example.model_validate(dict(zip(COLUMNS.split(", "), r, strict=True)))
                for r in rows.fetchall()
            ]

    def add(self, example: Example) -> None:
        with transaction(self._db.conn) as conn:
            conn.execute(
                "INSERT OR IGNORE INTO examples "  # noqa: S608
                f"({COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?)",
                tuple(example.model_dump()[c] for c in COLUMNS.split(", ")),
            )

    def get(self, example_id: str) -> Example:
        found = self._rows("WHERE id = ?", example_id)
        if not found:
            raise KeyError(example_id)
        return found[0]

    def set_status(self, example_id: str, status: str) -> Example:
        with transaction(self._db.conn) as conn:
            conn.execute(
                "UPDATE examples SET status = ? WHERE id = ?", (status, example_id)
            )
        return self.get(example_id)

    def list(self, status: str | None = None) -> list[Example]:
        return self._rows(
            "WHERE ? IS NULL OR status = ? ORDER BY rowid", status, status
        )
