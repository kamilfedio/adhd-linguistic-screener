"""The seed tool stores reviewed cards as accepted v1 and skips known ones."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest

from adhd_screener.app.bootstrap import sqlite_repo
from adhd_screener.knowledge.seed import review_cards, seed

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[3]

COLUMNS = ("article", "source_file", "feature", "measure", "direction")
COLUMNS += ("population", "description", "quotes")


def write_csv(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    """Synthetic review rows: (article, measure, direction)."""
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for article, measure, direction in rows:
            writer.writerow(
                {
                    "article": article,
                    "source_file": f"{article}.md",
                    "feature": "zjawisko",
                    "measure": measure,
                    "direction": direction,
                    "population": "adult",
                    "description": "Opis.",
                    "quotes": "Zdanie.",
                }
            )
    return path


ROWS = [("Art A", "miara (L1)", "more"), ("Art A", "miara (L1)", "more")]
ROWS += [("Art B", "miara (LSC)", "less")]


def test_seed_skips_a_duplicate_row_and_a_withdrawn_document(tmp_path: Path) -> None:
    repo = sqlite_repo(tmp_path / "app.db")
    pairs = review_cards(write_csv(tmp_path / "cards.csv", ROWS))
    assert seed(repo, repo.documents, pairs) == (2, 1)
    assert seed(repo, repo.documents, pairs) == (0, 3)

    repo.withdraw_document(pairs[2][0].id, actor="system")
    more = review_cards(
        write_csv(tmp_path / "more.csv", [("Art B", "m (MATTR)", "more")])
    )
    assert seed(repo, repo.documents, more) == (0, 1)
    assert len(repo.list()) == 2


def test_the_seed_tool_skips_a_duplicate_row_and_is_idempotent(tmp_path: Path) -> None:
    db = tmp_path / "app.db"
    tool = [sys.executable, str(ROOT / "tools" / "seed_cards.py"), "--db", str(db)]
    tool += ["--csv", str(write_csv(tmp_path / "cards.csv", ROWS))]
    runs = [
        subprocess.run(tool, check=True, capture_output=True, text=True)  # noqa: S603
        for _ in range(2)
    ]
    assert "2 cards stored, 1 skipped" in runs[0].stderr
    assert "0 cards stored, 3 skipped" in runs[1].stderr
    repo = sqlite_repo(db)
    cards = repo.list()
    assert len(cards) == 2
    assert {c.status for c in cards} == {"accepted"}
    assert all(len(repo.history(c.id)) == 1 for c in cards)
