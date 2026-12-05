import sqlite3
import threading
from pathlib import Path

import pytest

from adhd_screener.app.bootstrap import sqlite_repo
from adhd_screener.contracts import Document, Flashcard, Provenance, VectorItem
from adhd_screener.contracts.retrieval import CARDS, table_name
from adhd_screener.infra.sqlite import (
    SCHEMA,
    Database,
    connect,
    migrate,
    transaction,
)
from adhd_screener.infra.sqlite_vec import SqliteVecStore

pytestmark = pytest.mark.unit


def test_sqlite_vec_is_loaded() -> None:
    (version,) = connect(":memory:").execute("select vec_version()").fetchone()
    assert version.startswith("v")


def test_a_file_database_uses_wal_and_foreign_keys(tmp_path: Path) -> None:
    conn = connect(tmp_path / "app.db")
    assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert conn.execute("PRAGMA foreign_keys").fetchone() == (1,)
    assert conn.execute("PRAGMA busy_timeout").fetchone() == (5000,)
    assert conn.execute("PRAGMA secure_delete").fetchone() == (1,)


def test_migrate_twice_is_a_no_op(tmp_path: Path) -> None:
    conn = connect(tmp_path / "app.db")
    migrate(conn)
    tables = conn.execute("select name from sqlite_master order by name").fetchall()
    migrate(conn)
    assert conn.execute("PRAGMA user_version").fetchone() == (len(SCHEMA),)
    assert conn.execute("select name from sqlite_master order by name").fetchall() == (
        tables
    )


def test_a_failing_block_rolls_back() -> None:
    conn = connect(":memory:")
    conn.execute("create table t (x integer)")

    def fail() -> None:
        with transaction(conn):
            conn.execute("insert into t values (1)")
            with transaction(conn):  # nested blocks join the outer one
                conn.execute("insert into t values (2)")
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        fail()
    assert conn.execute("select count(*) from t").fetchone() == (0,)
    with transaction(conn):
        conn.execute("insert into t values (3)")
    assert conn.execute("select x from t").fetchall() == [(3,)]
    assert not conn.in_transaction


def test_a_failed_commit_rolls_back_and_frees_the_connection() -> None:
    conn = connect(":memory:")
    conn.execute("create table parent (id integer primary key)")
    conn.execute("create table child (p integer references parent(id))")

    def dangling() -> None:
        with transaction(conn):
            conn.execute("PRAGMA defer_foreign_keys=ON")  # the check runs at COMMIT
            conn.execute("insert into child values (1)")

    with pytest.raises(sqlite3.IntegrityError):
        dangling()

    assert not conn.in_transaction
    assert conn.depth == 0
    with transaction(conn):
        conn.execute("insert into parent values (1)")
    assert conn.execute("select count(*) from child").fetchone() == (0,)
    assert conn.execute("select id from parent").fetchall() == [(1,)]


def test_a_transaction_holds_the_lock_against_other_threads() -> None:
    conn = connect(":memory:")
    entered = threading.Event()
    with transaction(conn):
        thread = threading.Thread(
            target=lambda: (conn.lock.acquire(), conn.lock.release(), entered.set())
        )
        thread.start()
        thread.join(0.1)
        assert not entered.is_set()
    thread.join(1)
    assert entered.is_set()


def test_erased_text_is_left_neither_in_the_file_nor_in_the_wal(
    tmp_path: Path,
) -> None:
    path = tmp_path / "app.db"
    database = Database(path)
    repo = sqlite_repo(path, database=database)
    quote = "Zupelnie wyjatkowe zdanie do wymazania."
    card = Flashcard(
        id="c1",
        feature="f",
        measure="miara (L1)",
        direction="more",
        population="adult",
        description="Opis.",
        quotes=(quote,),
        metric_id="L1",
        provenance=Provenance(extractor="x", model="y", prompt_hash="z"),
    )
    document = Document(id="d1", title="T", source="t.md", text="")
    repo.save_extraction(document, [card], actor="test")
    vectors = SqliteVecStore(database)
    for model in ("hash@1", "other@2"):  # every model's card table is erased
        table = table_name(CARDS, model)
        vectors.ensure_table(table, 2, {"version": int})
        vectors.upsert(
            table, [VectorItem(ref_id="c1", vector=(0.6, 0.8), fields={"version": 1})]
        )
    vectors.ensure_table("examples__hash_1", 2, {})  # another kind is kept
    vectors.upsert("examples__hash_1", [VectorItem(ref_id="c1", vector=(1.0, 0.0))])

    assert repo.erase_document("d1") == ["c1"]

    wal = path.with_name("app.db-wal")
    assert wal.stat().st_size == 0
    assert quote.encode() not in path.read_bytes()
    conn = database.conn
    assert conn.execute("SELECT table_name FROM embedding_map").fetchall() == [
        ("examples__hash_1",)
    ]
    for model in ("hash_1", "other_2"):
        assert conn.execute(f"SELECT count(*) FROM cards__{model}").fetchone() == (0,)  # noqa: S608


def test_erasure_removes_the_vector_of_a_card_it_withdraws(tmp_path: Path) -> None:
    database = Database(tmp_path / "app.db")
    repo = sqlite_repo(tmp_path / "app.db", database=database)
    card = Flashcard(
        id="c1",
        feature="f",
        measure="miara (L1)",
        direction="more",
        population="adult",
        description="Opis.",
        quotes=("Zdanie.",),
        metric_id="L1",
        provenance=Provenance(extractor="x", model="y", prompt_hash="z"),
    )
    for doc_id in ("d1", "d2"):  # one card, two sources
        document = Document(id=doc_id, title="T", source="t.md", text="")
        repo.save_extraction(document, [card], actor="test")
    repo.set_status("c1", "accepted", actor="test")
    repo.withdraw_document("d2", actor="test")  # d1 is still active
    table = table_name(CARDS, "hash@1")
    vectors = SqliteVecStore(database)
    vectors.ensure_table(table, 2, {})
    vectors.upsert(table, [VectorItem(ref_id="c1", vector=(0.6, 0.8))])

    assert repo.erase_document("d1") == ["c1"]  # survives (d2), now withdrawn

    assert repo.get("c1").status == "withdrawn"
    conn = database.conn
    assert conn.execute("SELECT count(*) FROM embedding_map").fetchone() == (0,)
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone() == (0,)  # noqa: S608
