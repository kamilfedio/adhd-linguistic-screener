import pytest

from adhd_screener.services import DocumentChunker


def chunker(max_chars: int = 3000, overlap: int = 3) -> DocumentChunker:
    return DocumentChunker(max_chars=max_chars, overlap_sentences=overlap)


def sentences(text: str) -> list[str]:
    return [text[a:b] for a, b in DocumentChunker._sentences(text)]  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "text",
    [
        "As shown by Coelho et al. (2018) loops differ. The effect held.",
        "Zob. np. Kowalski (2019) i inne prace. Wyniki były spójne.",
        "Różnice, m.in. Nowak (2020), były istotne. Kontrola mniej.",
        "See Fig. S2 for the loops. The rest follows.",
    ],
)
def test_abbreviations_do_not_end_a_sentence(text: str) -> None:
    assert len(sentences(text)) == 2


def test_ordinary_sentences_are_split() -> None:
    assert len(sentences("Poszedłem do sklepu. Kupiłem chleb. Wróciłem.")) == 3


def test_a_markdown_heading_stays_with_the_line_below() -> None:
    text = "# 1. Introduction\n\nThe study began. It was short."
    assert sentences(text)[0].startswith("# 1. Introduction\n\nThe study began.")


def test_empty_text_has_no_chunks() -> None:
    assert chunker().chunk("") == []
    assert chunker().chunk("  \n") == []


def test_short_text_is_one_chunk_with_its_offset() -> None:
    text = "  Pierwsze zdanie. Drugie zdanie."
    [only] = chunker().chunk(text)
    assert only.index == 0
    assert only.text == text.strip()
    assert text[only.start_char :].startswith(only.text)


def test_chunks_overlap_by_sentences_and_keep_offsets() -> None:
    text = " ".join(f"Zdanie numer {i} jest tutaj." for i in range(30))
    chunks = chunker(max_chars=200, overlap=2).chunk(text)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 200
        assert text[chunk.start_char :].startswith(chunk.text)
    first, second = sentences(chunks[0].text), sentences(chunks[1].text)
    assert first[-2:] == second[:2]
    assert chunks[-1].text.endswith("Zdanie numer 29 jest tutaj.")


def test_a_sentence_longer_than_the_limit_is_cut_at_spaces() -> None:
    long = "To jest bardzo " + "długie " * 50 + "zdanie."
    chunks = chunker(max_chars=100, overlap=1).chunk(f"Krótkie. {long} Koniec.")
    assert all(len(c.text) <= 100 for c in chunks)
    assert "".join(c.text for c in chunks).count("długie") >= 50


@pytest.mark.parametrize(
    "text",
    [
        "We found X. It was Y.",
        "It was vitamin C. The result held.",
        "Group A. Then B.",
    ],
)
def test_a_lone_capital_before_a_sentence_is_a_boundary(text: str) -> None:
    assert len(sentences(text)) == 2


@pytest.mark.parametrize(
    "text",
    [
        "# Table\n\n" + "\n".join(f"| {i} | {i * 7} |" for i in range(2000)),
        "słowo " * 2000,
        "x" * 10_001,
        "We found X. It was Y. " * 400,
    ],
)
def test_no_chunk_exceeds_the_limit(text: str) -> None:
    chunks = chunker(max_chars=3000).chunk(text)
    assert len(chunks) > 1
    for chunk in chunks:
        assert 0 < len(chunk.text) <= 3000
        assert text[chunk.start_char :].startswith(chunk.text)
