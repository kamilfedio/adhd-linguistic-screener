import csv
from datetime import UTC, datetime
from pathlib import Path

import pytest

from adhd_screener.app import demo
from adhd_screener.app.bootstrap import Services, build
from adhd_screener.app.demo import DemoSummary, seed_demo
from tests.fakes import HashEmbedder

pytestmark = pytest.mark.unit

FIELDS = (
    "article",
    "source_file",
    "feature",
    "measure",
    "direction",
    "population",
    "description",
    "quotes",
)
ROWS = (
    ("a1", "pętle jednego węzła (L1)", "more", "adult"),
    ("a1", "powtórzenia (repetitions)", "more", "adult"),
    ("a1", "dysfluentności (disfluencies)", "more", "adult"),
    ("a2", "dyskurs narracyjny (ND)", "more", "adult"),
    ("a2", "największy silnie spójny komponent (LSC)", "less", "adult"),
    ("a3", "średni współczynnik typów do tokenów (MATTR) (mattr)", "less", "kids"),
)


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    path = tmp_path / "review.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for article, measure, direction, population in ROWS:
            writer.writerow(
                [
                    article,
                    f"{article}.md",
                    "cecha",
                    measure,
                    direction,
                    population,
                    f"Opis miary {measure}.",
                    f"Cytat o {measure}.",
                ]
            )
    return path


@pytest.fixture
def seeded(tmp_path: Path, csv_path: Path) -> tuple[Path, DemoSummary]:
    db = tmp_path / "demo.db"
    return db, seed_demo(db, csv_path=csv_path, embedder=HashEmbedder())


def open_services(db: Path) -> Services:
    return build(demo.demo_config(db), llm=demo.DemoLLM(), embedder=HashEmbedder())


def test_the_seed_has_cards_documents_and_examples(
    seeded: tuple[Path, DemoSummary],
) -> None:
    db, summary = seeded
    services = open_services(db)
    accepted = services.cards.list("accepted")
    assert summary.accepted_cards == len(accepted) == len(ROWS)
    assert summary.proposed_cards == len(services.cards.list("proposed")) == 2
    assert summary.documents == 3
    assert summary.examples == 8
    assert summary.proposed_examples == 2
    assert len(services.examples.list()) == 10


def test_seeded_cards_have_clean_names(
    seeded: tuple[Path, DemoSummary],
) -> None:
    db, _ = seeded
    cards = open_services(db).cards.list()
    assert not any(") (" in c.measure for c in cards)
    by_metric = {c.metric_id: c for c in cards}
    assert by_metric["mattr"].measure == "średni współczynnik typów do tokenów (MATTR)"


def test_sessions_are_open_closed_and_expired(
    seeded: tuple[Path, DemoSummary],
) -> None:
    db, summary = seeded
    sessions = open_services(db).sessions.list()
    now = datetime.now(UTC)
    closed = [s for s in sessions if s.status == "closed"]
    active = [s for s in sessions if s.status == "open" and s.expires_at > now]
    expired = [s for s in sessions if s.status == "open" and s.expires_at <= now]
    assert (len(closed), len(active), len(expired)) == (3, 2, 2)
    assert summary.sessions == len(sessions) == 7
    assert sum(not s.consented for s in active) == 1  # the unused link
    assert sum(not s.consented for s in expired) == 1
    assert summary.active_link.startswith("/p#t=")


def test_every_closed_session_has_a_report_and_the_judge_ran_on_two(
    seeded: tuple[Path, DemoSummary],
) -> None:
    db, summary = seeded
    services = open_services(db)
    sessions = services.sessions.list()
    revisions = {s.code: services.reports.list(s.id) for s in sessions}
    assert revisions == {
        "DEMO-001": [1, 2],
        "DEMO-002": [1, 2],
        "DEMO-003": [1],
        "DEMO-004": [],
        "DEMO-005": [],
        "DEMO-006": [],
        "DEMO-007": [],
    }
    sid = next(s.id for s in sessions if s.code == "DEMO-001")
    rev1, rev2 = services.reports.get(sid, 1), services.reports.get(sid, 2)
    assert rev1.provenance.judge_pass is None
    assert (rev2.provenance.judge_pass or "").startswith(f"{demo.MODEL}:")
    assert rev1.provenance.anonymiser == "regex@2"
    assert {i.reason for i in rev1.items} != {"too_short"}
    assert summary.reports == 5
    assert summary.judge_waiting == 1
    assert [(j.kind, j.status) for j in services.jobs.list()] == [
        ("analyse", "done"),
        ("judge", "done"),
        ("analyse", "done"),
        ("judge", "done"),
        ("analyse", "done"),
        ("judge", "queued"),
    ]


def test_the_demo_texts_are_synthetic_sized_and_the_repeating_one_deviates(
    seeded: tuple[Path, DemoSummary],
) -> None:
    db, _ = seeded
    services = open_services(db)
    sessions = {s.code: s for s in services.sessions.list()}
    for chat in demo.CLOSED:
        turns = services.sessions.transcript(sessions[chat.code].id).patient_turns()
        assert 60 <= sum(len(t.text.split()) for t in turns) <= 300, chat.code
    sid = sessions["DEMO-002"].id
    report = services.reports.get(sid, 2)
    assert any(i.status == "deviation" for i in report.items)
    assert any(i.judge == "confirmed" for i in report.items)


def test_a_second_run_refuses_unless_forced(
    seeded: tuple[Path, DemoSummary], csv_path: Path
) -> None:
    db, summary = seeded
    with pytest.raises(FileExistsError, match="--force"):
        seed_demo(db, csv_path=csv_path, embedder=HashEmbedder())
    assert len(open_services(db).sessions.list()) == summary.sessions
    again = seed_demo(db, csv_path=csv_path, embedder=HashEmbedder(), force=True)
    assert again.accepted_cards == summary.accepted_cards
    assert again.sessions == summary.sessions


def test_a_missing_csv_is_a_clear_error_and_leaves_no_file(tmp_path: Path) -> None:
    db = tmp_path / "demo.db"
    with pytest.raises(FileNotFoundError, match="docs/ is local only"):
        seed_demo(db, csv_path=tmp_path / "missing.csv", embedder=HashEmbedder())
    assert not db.exists()
