from __future__ import annotations  # methods named `list` shadow the builtin

from collections.abc import Callable, Sequence
from datetime import datetime

from adhd_screener.contracts import (
    CardEvent,
    CardEventKind,
    CardSource,
    CardStatus,
    Document,
    DocumentInfo,
    DocumentStatus,
    Flashcard,
    Provenance,
    card_sources,
    check_transition,
    merge_key,
    utc_now,
)
from adhd_screener.contracts.retrieval import CARDS, table_prefix

from .sqlite import Connection, Database, transaction
from .sqlite_vec import delete_refs

VERSION_COLUMNS = (
    "card_id, version, feature, measure, direction, population, description, "
    "metric_id, provenance"
)
EVENT_COLUMNS = "card_id, version, from_status, to_status, kind, at, actor, note"


class SqliteDocuments:
    def __init__(self, db: Database) -> None:
        self._db = db

    def get(self, doc_id: str) -> DocumentInfo:
        conn = self._db.conn
        with conn.lock:
            row = conn.execute(
                "SELECT id, title, source, status, added_at FROM documents "
                "WHERE id = ?",
                (doc_id,),
            ).fetchone()
        if row is None:
            raise KeyError(doc_id)
        return _document(row)

    def list(self, status: DocumentStatus | None = None) -> list[DocumentInfo]:
        conn = self._db.conn
        with conn.lock:
            rows = conn.execute(
                "SELECT id, title, source, status, added_at FROM documents "
                "WHERE ? IS NULL OR status = ? ORDER BY seq",
                (status, status),
            ).fetchall()
        return [_document(r) for r in rows]


def _document(row: tuple[str, str, str, str, str]) -> DocumentInfo:
    doc_id, title, source, status, added_at = row
    return DocumentInfo.model_validate(
        {
            "id": doc_id,
            "title": title,
            "source": source,
            "status": status,
            "added_at": added_at,
        }
    )


class SqliteKnowledgeRepo:
    """`FlashcardRepo` on SQLite; `documents` is its `DocumentRepo`."""

    def __init__(
        self,
        db: Database,
        *,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._db = db
        self._clock = clock
        self.documents = SqliteDocuments(db)

    @property
    def _conn(self) -> Connection:
        return self._db.conn

    def _status(self, card_id: str) -> CardStatus:
        row = self._conn.execute(
            "SELECT status FROM cards WHERE id = ?", (card_id,)
        ).fetchone()
        if row is None:
            raise KeyError(card_id)
        return row[0]

    def _current_version(self, card_id: str) -> int:
        (version,) = self._conn.execute(
            "SELECT max(version) FROM card_versions WHERE card_id = ?", (card_id,)
        ).fetchone()
        return version

    def _view(self, row: Sequence[object]) -> Flashcard:
        card_id, version, feature, measure, direction, population = row[:6]
        description, metric_id, provenance = row[6:]
        active = [s for s in self.sources(str(card_id)) if s.active]
        return Flashcard.model_validate(
            {
                "id": card_id,
                "version": version,
                "status": self._status(str(card_id)),
                "source_doc_ids": tuple(
                    dict.fromkeys(s.doc_id for s in active if s.doc_id is not None)
                ),
                "feature": feature,
                "measure": measure,
                "direction": direction,
                "population": population,
                "description": description,
                "quotes": tuple(s.quote for s in active if s.quote),
                "metric_id": metric_id,
                "provenance": Provenance.model_validate_json(str(provenance)),
            }
        )

    def _log(
        self,
        card_id: str,
        kind: CardEventKind,
        actor: str,
        *,
        old: CardStatus | None = None,
        new: CardStatus | None = None,
        note: str = "",
    ) -> None:
        self._conn.execute(
            f"INSERT INTO card_events ({EVENT_COLUMNS}) "  # noqa: S608
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                card_id,
                self._current_version(card_id),
                old,
                new,
                kind,
                self._clock().isoformat(),
                actor,
                note,
            ),
        )

    def _store_document(self, document: DocumentInfo) -> None:
        row = self._conn.execute(
            "SELECT status FROM documents WHERE id = ?", (document.id,)
        ).fetchone()
        if row is not None:
            if row[0] == "withdrawn":
                raise ValueError(f"document {document.id} is withdrawn")
            return
        self._conn.execute(
            "INSERT INTO documents (id, title, source, status, added_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                document.id,
                document.title,
                document.source,
                document.status,
                document.added_at.isoformat(),
            ),
        )

    def _attach(self, card_id: str, sources: Sequence[CardSource]) -> int:
        """Store the sources the card lacks; returns how many were new."""
        (position,) = self._conn.execute(
            "SELECT count(*) FROM card_sources WHERE card_id = ?", (card_id,)
        ).fetchone()
        added = 0
        for source in sources:
            known = self._conn.execute(
                "SELECT 1 FROM card_sources WHERE card_id = ? AND doc_id IS ? "
                "AND quote = ?",
                (card_id, source.doc_id, source.quote),
            ).fetchone()
            if known is None:
                self._conn.execute(
                    "INSERT INTO card_sources "
                    "(card_id, doc_id, quote, position, active) VALUES (?, ?, ?, ?, ?)",
                    (card_id, source.doc_id, source.quote, position + added, 1),
                )
                added += 1
        return added

    def _insert(
        self,
        card: Flashcard,
        status: CardStatus,
        sources: Sequence[CardSource],
        actor: str,
    ) -> None:
        if self._conn.execute(
            "SELECT 1 FROM cards WHERE id = ?", (card.id,)
        ).fetchone():
            raise ValueError(f"card {card.id} exists")
        self._conn.execute(
            "INSERT INTO cards (id, status, created_at) VALUES (?, ?, ?)",
            (card.id, status, self._clock().isoformat()),
        )
        self._insert_version(card, 1)
        self._attach(card.id, sources)
        self._log(card.id, "created", actor, new=status)

    def _insert_version(self, card: Flashcard, version: int) -> None:
        self._conn.execute(
            f"INSERT INTO card_versions ({VERSION_COLUMNS}) "  # noqa: S608
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                card.id,
                version,
                card.feature,
                card.measure,
                card.direction,
                card.population,
                card.description,
                card.metric_id,
                card.provenance.model_dump_json(),
            ),
        )

    def _merge_target(self, card: Flashcard) -> str | None:
        key = merge_key(card)
        live = (c for c in self.list() if c.status != "withdrawn")
        return next((c.id for c in live if merge_key(c) == key), None)

    def save_extraction(
        self, document: Document, cards: Sequence[Flashcard], *, actor: str
    ) -> list[Flashcard]:
        with transaction(self._conn):
            self._store_document(
                DocumentInfo(
                    id=document.id,
                    title=document.title,
                    source=document.source,
                    added_at=self._clock(),
                )
            )
            ids: list[str] = []
            for card in cards:
                sources = card_sources(card, document.id)
                exists = self._conn.execute(
                    "SELECT 1 FROM cards WHERE id = ?", (card.id,)
                ).fetchone()
                if exists:
                    if merge_key(self.get(card.id)) != merge_key(card):
                        raise ValueError(f"card id {card.id} names another card")
                    target = card.id
                else:
                    target = self._merge_target(card)
                if target is None:
                    self._insert(card, "proposed", sources, actor)
                    ids.append(card.id)
                else:
                    if self._attach(target, sources):
                        self._log(target, "source_added", actor)
                    ids.append(target)
            return [self.get(i) for i in ids]

    def add(
        self, card: Flashcard, *, actor: str, document: DocumentInfo | None = None
    ) -> Flashcard:
        with transaction(self._conn):
            if document is not None:
                self._store_document(document)
            doc_id = document.id if document is not None else None
            self._insert(card, card.status, card_sources(card, doc_id), actor)
            return self.get(card.id)

    def get(self, card_id: str, version: int | None = None) -> Flashcard:
        conn = self._conn
        with conn.lock:
            row = conn.execute(
                f"SELECT {VERSION_COLUMNS} FROM card_versions "  # noqa: S608
                "WHERE card_id = ? AND version = coalesce(?, "
                "(SELECT max(version) FROM card_versions WHERE card_id = ?))",
                (card_id, version, card_id),
            ).fetchone()
            if row is None:
                raise KeyError(card_id)
            return self._view(row)

    def list(self, status: CardStatus | None = None) -> list[Flashcard]:
        conn = self._conn
        with conn.lock:
            ids = conn.execute(
                "SELECT id FROM cards WHERE ? IS NULL OR status = ? ORDER BY seq",
                (status, status),
            ).fetchall()
            return [self.get(card_id) for (card_id,) in ids]

    def versions(self, card_id: str) -> list[Flashcard]:
        conn = self._conn
        with conn.lock:
            rows = conn.execute(
                f"SELECT {VERSION_COLUMNS} FROM card_versions "  # noqa: S608
                "WHERE card_id = ? ORDER BY version",
                (card_id,),
            ).fetchall()
            if not rows:
                raise KeyError(card_id)
            return [self._view(r) for r in rows]

    def sources(self, card_id: str) -> list[CardSource]:
        conn = self._conn
        with conn.lock:
            rows = conn.execute(
                "SELECT doc_id, quote, active FROM card_sources "
                "WHERE card_id = ? ORDER BY seq",
                (card_id,),
            ).fetchall()
        return [CardSource(doc_id=d, quote=q, active=bool(a)) for d, q, a in rows]

    def history(self, card_id: str) -> list[CardEvent]:
        conn = self._conn
        with conn.lock:
            rows = conn.execute(
                f"SELECT {EVENT_COLUMNS} FROM card_events "  # noqa: S608
                "WHERE card_id = ? ORDER BY seq",
                (card_id,),
            ).fetchall()
        names = EVENT_COLUMNS.split(", ")
        return [
            CardEvent.model_validate(dict(zip(names, r, strict=True))) for r in rows
        ]

    def _set(self, card_id: str, status: CardStatus, actor: str, note: str) -> None:
        old = self._status(card_id)
        self._conn.execute(
            "UPDATE cards SET status = ? WHERE id = ?", (status, card_id)
        )
        self._log(card_id, "status", actor, old=old, new=status, note=note)

    def set_status(
        self, card_id: str, status: CardStatus, *, actor: str, note: str = ""
    ) -> Flashcard:
        with transaction(self._conn):
            check_transition(self._status(card_id), status)
            self._set(card_id, status, actor, note)
            return self.get(card_id)

    def update_proposal(
        self, card_id: str, *, description: str, actor: str
    ) -> Flashcard:
        with transaction(self._conn):
            if self._status(card_id) != "proposed":
                raise ValueError(f"only a proposed card is edited in place: {card_id}")
            self._conn.execute(
                "UPDATE card_versions SET description = ? "
                "WHERE card_id = ? AND version = ?",
                (description, card_id, self._current_version(card_id)),
            )
            self._log(card_id, "edited", actor)
            return self.get(card_id)

    def new_version(self, card_id: str, *, description: str, actor: str) -> Flashcard:
        with transaction(self._conn):
            if self._status(card_id) != "accepted":
                raise ValueError(f"only an accepted card gets versions: {card_id}")
            last = self.get(card_id)
            self._insert_version(
                last.model_copy(update={"description": description}), last.version + 1
            )
            self._log(card_id, "new_version", actor)
            return self.get(card_id)

    def withdraw_document(self, doc_id: str, *, actor: str) -> list[str]:
        with transaction(self._conn) as conn:
            if self.documents.get(doc_id).status == "withdrawn":
                return []
            conn.execute(
                "UPDATE documents SET status = 'withdrawn' WHERE id = ?", (doc_id,)
            )
            affected = conn.execute(
                "SELECT id FROM cards WHERE id IN (SELECT card_id FROM card_sources "
                "WHERE doc_id = ? AND active = 1) ORDER BY seq",
                (doc_id,),
            ).fetchall()
            conn.execute(
                "UPDATE card_sources SET active = 0 WHERE doc_id = ?", (doc_id,)
            )
            withdrawn: list[str] = []
            for (card_id,) in affected:
                self._log(card_id, "source_withdrawn", actor)
                (left,) = conn.execute(
                    "SELECT count(*) FROM card_sources "
                    "WHERE card_id = ? AND active = 1",
                    (card_id,),
                ).fetchone()
                if not left and self._status(card_id) != "withdrawn":
                    self._set(card_id, "withdrawn", actor, "")
                    withdrawn.append(card_id)
            return withdrawn

    def erase_document(self, doc_id: str) -> list[str]:
        only_source = (
            "FROM cards WHERE id IN (SELECT card_id FROM card_sources "
            "WHERE doc_id = ?) AND NOT EXISTS (SELECT 1 FROM card_sources s "
            "WHERE s.card_id = cards.id AND s.doc_id IS NOT ?)"
        )
        with transaction(self._conn) as conn:
            self.documents.get(doc_id)
            touched = conn.execute(
                "SELECT DISTINCT card_id FROM card_sources WHERE doc_id = ?",
                (doc_id,),
            ).fetchall()
            erased = [
                card_id
                for (card_id,) in conn.execute(
                    f"SELECT id {only_source} ORDER BY seq",  # noqa: S608
                    (doc_id, doc_id),
                ).fetchall()
            ]
            conn.execute(f"DELETE {only_source}", (doc_id, doc_id))  # noqa: S608
            conn.execute("DELETE FROM card_sources WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            withdrawn: list[str] = []
            for (card_id,) in touched:  # survivors left with no active source
                left = conn.execute(
                    "SELECT 1 FROM cards WHERE id = ? AND status != 'withdrawn' "
                    "AND NOT EXISTS (SELECT 1 FROM card_sources "
                    "WHERE card_id = cards.id AND active = 1)",
                    (card_id,),
                ).fetchone()
                if left:
                    self._set(card_id, "withdrawn", "system", "")
                    withdrawn.append(card_id)
            # The card vectors of every embedding model go in the same transaction.
            delete_refs(conn, table_prefix(CARDS), erased + withdrawn)
        with self._conn.lock:  # outside the transaction: the WAL keeps no copy
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        return erased + withdrawn
