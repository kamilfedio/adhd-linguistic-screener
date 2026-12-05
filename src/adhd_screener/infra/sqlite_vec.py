import json
import re
from collections.abc import Mapping, Sequence

import numpy as np

from adhd_screener.contracts import Filter, Hit, VectorItem
from adhd_screener.contracts.retrieval import FieldType

from .sqlite import Connection, Database, transaction

IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*")  # names go into SQL text
COLUMN_TYPES: dict[FieldType, str] = {str: "text", int: "integer"}


def _blob(vector: Sequence[float] | np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def _fields(conn: Connection, table: str) -> dict[str, str] | None:
    """The table's declared fields, or None when it was never created."""
    row = conn.execute(
        "SELECT fields FROM embedding_model WHERE table_name = ?", (table,)
    ).fetchone()
    return None if row is None else json.loads(row[0])


def _delete_rows(conn: Connection, rows: Sequence[tuple[str, int]]) -> None:
    for table, rowid in rows:
        conn.execute(f'DELETE FROM "{table}" WHERE rowid = ?', (rowid,))  # noqa: S608
        conn.execute("DELETE FROM embedding_map WHERE rowid = ?", (rowid,))


def delete_refs(conn: Connection, prefix: str, ref_ids: Sequence[str]) -> None:
    """Delete the vectors of `ref_ids` in every table whose name starts with
    `prefix` (all embedding models); the caller holds the transaction."""
    for ref_id in ref_ids:
        rows = conn.execute(
            "SELECT table_name, rowid FROM embedding_map "
            "WHERE ref_id = ? AND substr(table_name, 1, ?) = ?",
            (ref_id, len(prefix), prefix),
        ).fetchall()
        _delete_rows(conn, rows)


class SqliteVecStore:
    def __init__(self, database: Database) -> None:
        self._db = database

    def ensure_table(
        self, table: str, dim: int, fields: Mapping[str, FieldType]
    ) -> None:
        bad = [n for n in (table, *fields) if not IDENTIFIER.fullmatch(n)]
        if bad:
            raise ValueError(f"not a plain lowercase name: {bad}")
        declared = {name: COLUMN_TYPES[kind] for name, kind in fields.items()}
        with transaction(self._db.conn) as conn:
            row = conn.execute(
                "SELECT dim, fields FROM embedding_model WHERE table_name = ?",
                (table,),
            ).fetchone()
            if row is not None:
                if (row[0], json.loads(row[1])) != (dim, declared):
                    raise ValueError(f"table {table} holds another dim or fields")
                return
            columns = "".join(f", {name} {kind}" for name, kind in declared.items())
            conn.execute(
                f'CREATE VIRTUAL TABLE "{table}" USING vec0('
                f"embedding float[{dim}] distance_metric=cosine{columns}, +ref_id text)"
            )
            conn.execute(
                "INSERT INTO embedding_model (table_name, dim, fields) "
                "VALUES (?, ?, ?)",
                (table, dim, json.dumps(declared)),
            )

    def upsert(self, table: str, items: Sequence[VectorItem]) -> None:
        with transaction(self._db.conn) as conn:
            declared = _fields(conn, table)
            if declared is None:
                raise KeyError(f"call ensure_table first: {table}")
            names = list(declared)
            columns = ", ".join(["rowid", "embedding", "ref_id", *names])
            marks = ", ".join("?" * (3 + len(names)))
            for item in items:
                if extra := set(item.fields) - set(names):
                    raise ValueError(f"fields not declared for {table}: {extra}")
                self._delete(conn, table, item.ref_id)
                rowid = conn.execute(
                    "INSERT INTO embedding_map (table_name, ref_id) VALUES (?, ?)",
                    (table, item.ref_id),
                ).lastrowid
                conn.execute(
                    f'INSERT INTO "{table}" ({columns}) VALUES ({marks})',  # noqa: S608
                    (rowid, _blob(item.vector), item.ref_id)
                    + tuple(item.fields[n] for n in names),
                )

    def search(
        self, table: str, vector: np.ndarray, k: int, where: Filter | None = None
    ) -> list[Hit]:
        where = where or Filter()
        conn = self._db.conn
        with conn.lock:
            declared = _fields(conn, table)
            if declared is None:
                return []
            unknown = {*where.equals, *where.at_least} - set(declared)
            if unknown:
                raise ValueError(f"table {table} has no fields {sorted(unknown)}")
            names = list(declared)
            selected = "".join(f", {n}" for n in names)
            conditions = "".join(f" AND {n} = ?" for n in where.equals)
            conditions += "".join(f" AND {n} >= ?" for n in where.at_least)
            rows = conn.execute(
                f'SELECT ref_id, distance{selected} FROM "{table}" '  # noqa: S608
                f"WHERE embedding MATCH ? AND k = ?{conditions} ORDER BY distance",
                (_blob(vector), k, *where.equals.values(), *where.at_least.values()),
            ).fetchall()
        return [
            Hit(
                ref_id=row[0],
                score=0.0 if row[1] is None else 1.0 - row[1],  # NULL: a zero vector
                fields=dict(zip(names, row[2:], strict=True)),
            )
            for row in rows
        ]

    def delete(self, table: str, ref_ids: Sequence[str]) -> None:
        with transaction(self._db.conn) as conn:
            if _fields(conn, table) is not None:
                for ref_id in ref_ids:
                    self._delete(conn, table, ref_id)

    @staticmethod
    def _delete(conn: Connection, table: str, ref_id: str) -> None:
        rows = conn.execute(
            "SELECT table_name, rowid FROM embedding_map "
            "WHERE table_name = ? AND ref_id = ?",
            (table, ref_id),
        ).fetchall()
        _delete_rows(conn, rows)
