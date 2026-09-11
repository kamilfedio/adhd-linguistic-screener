import pytest

from adhd_screener.services.document_chunker import DocumentChunker


@pytest.mark.unit
def test_chunk_splits_text_on_sentence_boundaries() -> None:
    text = "Pierwsze zdanie. Drugie zdanie. Trzecie zdanie."

    chunks = DocumentChunker(max_chars=32, overlap_sentences=0).chunk(text)

    assert [chunk.text for chunk in chunks] == [
        "Pierwsze zdanie. Drugie zdanie.",
        "Trzecie zdanie.",
    ]
    assert [chunk.sentence_count for chunk in chunks] == [2, 1]


@pytest.mark.unit
def test_chunk_keeps_sentence_overlap() -> None:
    text = "Alfa beta. Gamma delta. Epsilon zeta. Eta theta."

    chunks = DocumentChunker(max_chars=27, overlap_sentences=1).chunk(text)

    assert [chunk.text for chunk in chunks] == [
        "Alfa beta. Gamma delta.",
        "Gamma delta. Epsilon zeta.",
        "Epsilon zeta. Eta theta.",
    ]


@pytest.mark.unit
def test_chunk_does_not_split_common_abbreviations() -> None:
    text = "Np. krótkie zdania mogą być markerem. Dr Smith opisał ten problem."

    chunks = DocumentChunker(max_chars=200, overlap_sentences=0).chunk(text)

    assert len(chunks) == 1
    assert chunks[0].sentence_count == 2
    assert "Np. krótkie zdania" in chunks[0].text
    assert "Dr Smith" in chunks[0].text


@pytest.mark.unit
def test_chunk_does_not_split_common_english_academic_abbreviations() -> None:
    text = (
        "Working memory deficits are common, e.g. in sustained attention tasks. "
        "Smith et al. described similar findings in Fig. 2. "
        "The marker remained significant."
    )

    chunks = DocumentChunker(max_chars=400, overlap_sentences=0).chunk(text)

    assert len(chunks) == 1
    assert chunks[0].sentence_count == 3
    assert "e.g. in sustained attention" in chunks[0].text
    assert "Smith et al. described" in chunks[0].text
    assert "Fig. 2" in chunks[0].text


@pytest.mark.unit
def test_chunk_tracks_source_character_positions() -> None:
    text = "  Pierwsze zdanie.\n\nDrugie zdanie.  "

    chunks = DocumentChunker(max_chars=200, overlap_sentences=0).chunk(text)

    assert len(chunks) == 1
    assert chunks[0].start_char == 2
    assert chunks[0].end_char == len(text.rstrip())
    assert (
        text[chunks[0].start_char : chunks[0].end_char]
        .strip()
        .startswith("Pierwsze zdanie.")
    )
