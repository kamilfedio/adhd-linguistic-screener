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
def test_load_txt_returns_cleaned_content_and_writes_nothing(
    tmp_path: Path,
    fake_cleaner: FakeCleaner,
) -> None:
    source_path = tmp_path / "interview.txt"
    source_path.write_text("Original transcript\n", encoding="utf-8")
    loader = DocumentLoader(cleaner=fake_cleaner)  # type: ignore

    result = loader.load(source_path)

    assert result == "cleaned: Original transcript\n"
    assert fake_cleaner.cleaned_inputs == ["Original transcript\n"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["interview.txt"]


@pytest.mark.unit
def test_load_markdown_parses_document_and_returns_cleaned_markdown(
    tmp_path: Path,
    fake_cleaner: FakeCleaner,
) -> None:
    source_path = tmp_path / "article.md"
    source_path.write_text("# Source\n", encoding="utf-8")
    loader = DocumentLoader(cleaner=fake_cleaner)  # type: ignore

    result = loader.load(source_path)

    converter = FakeDocumentConverter.instances[0]
    assert result == "cleaned: # Parsed document\n\nContent"
    assert converter.converted_paths == [source_path]
    assert converter.result.document.compact_tables_calls == [True]
    assert fake_cleaner.cleaned_inputs == ["# Parsed document\n\nContent"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["article.md"]


@pytest.mark.unit
def test_load_raises_file_not_found_for_missing_path(tmp_path: Path) -> None:
    loader = DocumentLoader(cleaner=FakeCleaner())  # type: ignore

    with pytest.raises(FileNotFoundError, match="File not found"):
        loader.load(tmp_path / "missing.txt")


@pytest.mark.unit
def test_load_raises_value_error_for_unsupported_file_type(tmp_path: Path) -> None:
    source_path = tmp_path / "notes.csv"
    source_path.write_text("not supported", encoding="utf-8")
    loader = DocumentLoader(cleaner=FakeCleaner())  # type: ignore

    with pytest.raises(ValueError, match="Unsupported file type: .csv"):
        loader.load(source_path)


@pytest.mark.unit
def test_build_with_the_docling_ingestor_creates_no_folders_in_a_read_only_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from adhd_screener.app.bootstrap import build
    from adhd_screener.config import AdaptersConfig, Config
    from tests.fakes import ScriptedLLM

    cwd = tmp_path / "app"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    config = Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        adapters=AdaptersConfig(ingestor="docling"),
    )
    cwd.chmod(0o555)
    try:
        build(config, llm=ScriptedLLM())
    finally:
        cwd.chmod(0o755)
    assert list(cwd.iterdir()) == []
