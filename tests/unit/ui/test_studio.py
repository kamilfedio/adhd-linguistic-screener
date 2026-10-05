from datetime import datetime
from pathlib import Path

import pytest

from adhd_screener.ui.components import file_row, proposal_card, rule_card
from adhd_screener.ui.rules import Proposal, StudioRule
from adhd_screener.ui.studio import (
    MAX_TEXT_CHARS,
    MAX_UPLOAD_BYTES,
    archive_name,
    text_filename,
    text_issue,
    upload_issue,
)
from adhd_screener.ui.styles import CSS

pytestmark = pytest.mark.unit

NOW = datetime(2026, 1, 1, 9, 5)


def test_text_filename() -> None:
    assert text_filename("Mój Artykuł: ADHD!", NOW) == "mój-artykuł-adhd.txt"
    assert text_filename("  ", NOW) == "wklejony-tekst-0905.txt"


def test_text_issue() -> None:
    assert text_issue("   ") is not None
    assert text_issue("x" * (MAX_TEXT_CHARS + 1)) is not None
    assert text_issue("ok") is None


def test_archive_name_is_unique_and_path_safe() -> None:
    first = archive_name("artykuł.pdf", b"one")
    second = archive_name("artykuł.pdf", b"two")
    assert first != second
    assert Path(first).name == first
    traversal = archive_name("../../sekret.pdf", b"one")
    assert traversal.endswith("-sekret.pdf")
    assert ".." not in Path(traversal).parts


def test_upload_issue_rejects_over_50_mb() -> None:
    issue = upload_issue(MAX_UPLOAD_BYTES + 1)
    assert issue is not None
    assert "50 MB" in issue
    assert upload_issue(MAX_UPLOAD_BYTES) is None
    html = file_row("a.pdf", 50.1, None, issue)
    assert "Gotowe" not in html
    assert "Błąd" in html


def test_manual_rule_card_labels_doctor_comment_and_escapes() -> None:
    rule = StudioRule("r", "o", "<b>x</b>", [], [], origin="manual")
    html = rule_card(rule)
    assert "Komentarz lekarza" in html
    assert "Dodana ręcznie" in html
    assert "<b>x</b>" not in html
    assert "wygenerowane na podstawie" not in html


def test_css_keeps_chat_line_breaks_and_skips_remote_fonts() -> None:
    assert "pre-wrap" in CSS
    assert "fonts.googleapis.com" not in CSS


def test_new_and_delete_proposal_cards() -> None:
    rule = StudioRule("r", "<i>opis</i>", "k", ["p"], [], origin="manual")
    assert "nowa reguła" in proposal_card(Proposal("r", "", "", new_rule=rule))
    assert "<i>" not in proposal_card(Proposal("r", "", "", new_rule=rule))
    assert "usunięcie" in proposal_card(Proposal("r", "", "", delete_rules=[rule]))
