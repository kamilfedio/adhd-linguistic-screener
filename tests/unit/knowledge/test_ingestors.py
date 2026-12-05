"""Contract test of the Ingestor port, run against every adapter."""

from collections.abc import Callable
from pathlib import Path

import pytest

from adhd_screener.knowledge import DoclingIngestor, Ingestor, PlainTextIngestor
from adhd_screener.services import DocumentLoader, document_loader

pytestmark = pytest.mark.unit

TEXT = "# Results\n\nThe effect was large (p &lt; .05) in the ADHD group.\n"


class FailingConverter:
    """docling must not be used for plain text; this fails loudly if it is."""

    def __init__(self, **_kwargs: object) -> None:
        pass

    def convert(self, path: Path) -> object:
        raise AssertionError(f"docling called for {path}")


def docling(tmp_path: Path) -> Ingestor:
    return DoclingIngestor(DocumentLoader())


def plain_text(tmp_path: Path) -> Ingestor:
    return PlainTextIngestor()


@pytest.fixture(autouse=True)
def no_real_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DocumentLoader, "_get_format_options", staticmethod(lambda: {}))
    monkeypatch.setattr(document_loader, "DocumentConverter", FailingConverter)


@pytest.fixture(params=[docling, plain_text], ids=["docling", "plain_text"])
def ingestor(request: pytest.FixtureRequest, tmp_path: Path) -> Ingestor:
    factory: Callable[[Path], Ingestor] = request.param
    return factory(tmp_path / "out")


@pytest.fixture
def article(tmp_path: Path) -> Path:
    path = tmp_path / "upload" / "engelhardt_et_al_2011.txt"
    path.parent.mkdir()
    path.write_text(TEXT, encoding="utf-8")
    return path


def test_ingest_returns_a_cleaned_document(ingestor: Ingestor, article: Path) -> None:
    document = ingestor.ingest(article)

    assert document.title == "engelhardt_et_al_2011"
    assert document.source == "engelhardt_et_al_2011.txt"
    assert "p < .05" in document.text
    assert document.schema_version == 1


def test_document_id_depends_on_content_not_location(
    ingestor: Ingestor, article: Path, tmp_path: Path
) -> None:
    copy = tmp_path / "elsewhere.txt"
    copy.write_bytes(article.read_bytes())
    other = tmp_path / "other.txt"
    other.write_text(TEXT + "More.\n", encoding="utf-8")

    first = ingestor.ingest(article)
    assert ingestor.ingest(article).id == first.id
    assert ingestor.ingest(copy).id == first.id
    assert ingestor.ingest(other).id != first.id


def test_missing_file_raises(ingestor: Ingestor, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ingestor.ingest(tmp_path / "missing.txt")


def test_both_ingestors_give_the_same_text_for_plain_text(
    article: Path, tmp_path: Path
) -> None:
    by_docling = docling(tmp_path / "out").ingest(article)
    by_plain = plain_text(tmp_path).ingest(article)
    assert by_docling == by_plain


def test_plain_text_ingestor_rejects_binary_formats(tmp_path: Path) -> None:
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF")
    with pytest.raises(ValueError, match="Unsupported"):
        PlainTextIngestor().ingest(pdf)


def test_docling_ingestor_hashes_the_source_before_the_loader_rewrites_it(
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    source = out / "cleaned" / "note.txt"  # the loader writes its copy here
    source.parent.mkdir(parents=True)
    source.write_text(TEXT, encoding="utf-8")
    expected = PlainTextIngestor().ingest(source).id

    assert docling(out).ingest(source).id == expected
