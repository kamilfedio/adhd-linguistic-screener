from pathlib import Path
from typing import Any

import pytest

from adhd_screener.services import document_loader
from adhd_screener.services.document_loader import DocumentLoader


class FakeCleaner:
    def __init__(self) -> None:
        self.cleaned_inputs: list[str] = []

    def clean(self, content: str) -> str:
        self.cleaned_inputs.append(content)
        return f"cleaned: {content}"


class FakeDocument:
    def __init__(self, markdown: str) -> None:
        self.markdown = markdown
        self.compact_tables_calls: list[bool] = []

    def export_to_markdown(self, *, compact_tables: bool) -> str:
        self.compact_tables_calls.append(compact_tables)
        return self.markdown


class FakeConversionResult:
    def __init__(self, markdown: str) -> None:
        self.document = FakeDocument(markdown)


class FakeDocumentConverter:
    instances: list["FakeDocumentConverter"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.converted_paths: list[Path] = []
        self.result = FakeConversionResult("# Parsed document\n\nContent")
        self.instances.append(self)

    def convert(self, path: Path) -> FakeConversionResult:
        self.converted_paths.append(path)
        return self.result


@pytest.fixture
def fake_cleaner() -> FakeCleaner:
    return FakeCleaner()


@pytest.fixture(autouse=True)
def patched_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeDocumentConverter.instances.clear()
    monkeypatch.setattr(
        DocumentLoader,
        "_get_format_options",
        staticmethod(lambda: {}),
    )
    monkeypatch.setattr(
        document_loader,
        "DocumentConverter",
        FakeDocumentConverter,
    )


@pytest.mark.unit
def test_load_txt_cleans_content_and_saves_raw_and_cleaned_files(
    tmp_path: Path,
    fake_cleaner: FakeCleaner,
) -> None:
    raw_dir = tmp_path / "raw"
    cleaned_dir = tmp_path / "cleaned"
    source_path = tmp_path / "interview.txt"
    source_path.write_text("Original transcript\n", encoding="utf-8")
    loader = DocumentLoader(
        save_path=cleaned_dir,
        save_raw_path=raw_dir,
        cleaner=fake_cleaner,  # type: ignore
    )

    result = loader.load(source_path)

    assert result == "cleaned: Original transcript\n"
    assert fake_cleaner.cleaned_inputs == ["Original transcript\n"]
    assert (raw_dir / "interview.txt").read_text(encoding="utf-8") == (
        "Original transcript\n"
    )
    assert (cleaned_dir / "interview.txt").read_text(encoding="utf-8") == (
        "cleaned: Original transcript\n"
    )


@pytest.mark.unit
def test_load_markdown_parses_document_and_saves_raw_and_cleaned_markdown(
    tmp_path: Path,
    fake_cleaner: FakeCleaner,
) -> None:
    raw_dir = tmp_path / "raw"
    cleaned_dir = tmp_path / "cleaned"
    source_path = tmp_path / "article.md"
    source_path.write_text("# Source\n", encoding="utf-8")
    loader = DocumentLoader(
        save_path=cleaned_dir,
        save_raw_path=raw_dir,
        cleaner=fake_cleaner,  # type: ignore
    )

    result = loader.load(source_path)

    converter = FakeDocumentConverter.instances[0]
    assert result == "cleaned: # Parsed document\n\nContent"
    assert converter.converted_paths == [source_path]
    assert converter.result.document.compact_tables_calls == [True]
    assert fake_cleaner.cleaned_inputs == ["# Parsed document\n\nContent"]
    assert (raw_dir / "article.md").read_text(encoding="utf-8") == (
        "# Parsed document\n\nContent"
    )
    assert (cleaned_dir / "article.md").read_text(encoding="utf-8") == (
        "cleaned: # Parsed document\n\nContent"
    )


@pytest.mark.unit
def test_load_raises_file_not_found_for_missing_path(tmp_path: Path) -> None:
    loader = DocumentLoader(
        save_path=tmp_path / "cleaned",
        save_raw_path=tmp_path / "raw",
        cleaner=FakeCleaner(),  # type: ignore
    )

    with pytest.raises(FileNotFoundError, match="File not found"):
        loader.load(tmp_path / "missing.txt")


@pytest.mark.unit
def test_load_raises_value_error_for_unsupported_file_type(tmp_path: Path) -> None:
    source_path = tmp_path / "notes.csv"
    source_path.write_text("not supported", encoding="utf-8")
    loader = DocumentLoader(
        save_path=tmp_path / "cleaned",
        save_raw_path=tmp_path / "raw",
        cleaner=FakeCleaner(),  # type: ignore
    )

    with pytest.raises(ValueError, match="Unsupported file type: .csv"):
        loader.load(source_path)
