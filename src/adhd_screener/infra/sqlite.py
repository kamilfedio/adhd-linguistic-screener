import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import sqlite_vec

SCHEMA: list[tuple[str, ...]] = [
    (
        """CREATE TABLE documents (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            title TEXT NOT NULL,
            source TEXT NOT NULL,
            status TEXT NOT NULL,
            added_at TEXT NOT NULL
        )""",
        """CREATE TABLE cards (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE card_versions (
            card_id TEXT NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
            version INTEGER NOT NULL,
            feature TEXT NOT NULL,
            measure TEXT NOT NULL,
            direction TEXT NOT NULL,
            population TEXT NOT NULL,
            description TEXT NOT NULL,
            metric_id TEXT NOT NULL,
            provenance TEXT NOT NULL,
            PRIMARY KEY (card_id, version)
        )""",
        """CREATE TABLE card_sources (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            card_id TEXT NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
            doc_id TEXT REFERENCES documents(id) ON DELETE CASCADE,
            quote TEXT NOT NULL,
            position INTEGER NOT NULL,
            active INTEGER NOT NULL,
            UNIQUE (card_id, doc_id, quote)
        )""",
        """CREATE TABLE card_events (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            card_id TEXT NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
            version INTEGER NOT NULL,
            from_status TEXT,
            to_status TEXT,
            kind TEXT NOT NULL,
            at TEXT NOT NULL,
            actor TEXT NOT NULL,
            note TEXT NOT NULL
        )""",
        """CREATE TABLE embedding_model (
            table_name TEXT PRIMARY KEY,
            dim INTEGER NOT NULL,
            fields TEXT NOT NULL
        )""",
        """CREATE TABLE embedding_map (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            table_name TEXT NOT NULL REFERENCES embedding_model(table_name),
            ref_id TEXT NOT NULL,
            UNIQUE (table_name, ref_id)
        )""",
        """CREATE TABLE jobs (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE,
            kind TEXT NOT NULL,
            payload TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued',
            attempts INTEGER NOT NULL DEFAULT 0,
            error TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""",
        """CREATE TABLE patient_sessions (
            id TEXT PRIMARY KEY,
            code TEXT NOT NULL,
            population TEXT NOT NULL,
            note TEXT NOT NULL,
            token_hash TEXT UNIQUE,
            expires_at TEXT NOT NULL,
            status TEXT NOT NULL,
            consented INTEGER NOT NULL,
            created_at TEXT NOT NULL
        )""",
        """CREATE TABLE turns (
            session_id TEXT NOT NULL REFERENCES patient_sessions(id) ON DELETE CASCADE,
            idx INTEGER NOT NULL,
            role TEXT NOT NULL,
            text TEXT NOT NULL,
            PRIMARY KEY (session_id, idx)
        )""",
        """CREATE TABLE reports (
            session_id TEXT NOT NULL REFERENCES patient_sessions(id) ON DELETE CASCADE,
            revision INTEGER NOT NULL,
            body TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (session_id, revision)
        )""",
        """CREATE TABLE examples (
            id TEXT PRIMARY KEY,
            card_id TEXT REFERENCES cards(id) ON DELETE CASCADE,
            card_version INTEGER,
            metric_key TEXT,
            text TEXT NOT NULL,
            label TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""",
    ),
]


class Connection(sqlite3.Connection):
    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # pyright: ignore[reportArgumentType]
        self.lock = threading.RLock()
        self.depth = 0


def connect(path: Path | str) -> Connection:
    conn = sqlite3.connect(
        path, isolation_level=None, check_same_thread=False, factory=Connection
    )
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA secure_delete=ON")  # erased text does not stay in free pages
    if not hasattr(conn, "enable_load_extension"):
        raise RuntimeError(
            "this Python's sqlite3 cannot load extensions, so sqlite-vec is "
            "unavailable; use a Python built with them"
        )
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


@contextmanager
def transaction(conn: Connection) -> Iterator[Connection]:
    """`BEGIN IMMEDIATE` ... `COMMIT`, or `ROLLBACK` on any error; nests."""
    with conn.lock:
        if conn.depth:
            conn.depth += 1
            try:
                yield conn
            finally:
                conn.depth -= 1
            return
        conn.execute("BEGIN IMMEDIATE")
        conn.depth = 1
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:  # also when COMMIT itself failed
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.depth = 0


def migrate(conn: Connection) -> None:
    """Apply the schema steps the database has not seen yet."""
    with transaction(conn):
        (done,) = conn.execute("PRAGMA user_version").fetchone()
        for number, step in enumerate(SCHEMA[done:], start=done + 1):
            for statement in step:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {number}")


class Database:
    """Opens, creates and migrates the file on first use, not when built."""

    def __init__(self, path: Path | str) -> None:
        self.path = path
        self._conn: Connection | None = None
        self._lock = threading.Lock()

    @property
    def conn(self) -> Connection:
        with self._lock:
            if self._conn is None:
                if str(self.path) != ":memory:":
                    Path(self.path).parent.mkdir(parents=True, exist_ok=True)
                self._conn = connect(self.path)
                migrate(self._conn)
            return self._conn
