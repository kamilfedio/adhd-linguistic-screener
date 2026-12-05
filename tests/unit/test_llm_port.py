from pathlib import Path

import pytest

from adhd_screener.llm import prompt_hash

pytestmark = pytest.mark.unit


def test_prompt_hash_covers_names_and_contents(tmp_path: Path) -> None:
    (tmp_path / "flashcards_a.txt").write_text("one")
    (tmp_path / "flashcards_b.txt").write_text("two")
    (tmp_path / "assistant_edit.txt").write_text("ignored")
    first = prompt_hash("flashcards_*.txt", tmp_path)

    (tmp_path / "assistant_edit.txt").write_text("changed")
    assert prompt_hash("flashcards_*.txt", tmp_path) == first

    (tmp_path / "flashcards_b.txt").write_text("three")
    assert prompt_hash("flashcards_*.txt", tmp_path) != first
