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


@pytest.mark.unit
def test_chunk_keeps_decimals_and_dois_intact() -> None:
    text = (
        "Data: https://doi.org/10.1371/journal.pone.0245113. "
        "Alpha was p = .0125 and the mean was .05 lower."
    )

    chunks = DocumentChunker(max_chars=400, overlap_sentences=0).chunk(text)

    assert len(chunks) == 1
    assert chunks[0].sentence_count == 2
    assert "journal.pone.0245113" in chunks[0].text
    assert "p = .0125" in chunks[0].text
    assert "pone. 0245113" not in chunks[0].text


@pytest.mark.unit
def test_chunk_reports_section_of_first_sentence() -> None:
    text = (
        "Wstęp bez nagłówka.\n\n"
        "## Metody\n\nPierwsze zdanie metod. Drugie zdanie metod.\n\n"
        "1. Wyniki\nZdanie wyników."
    )

    chunks = DocumentChunker(max_chars=45, overlap_sentences=0).chunk(text)

    assert [chunk.section for chunk in chunks] == [None, "Metody", "1. Wyniki"]
    assert [chunk.text for chunk in chunks] == [
        "Wstęp bez nagłówka.\n\n## Metody",
        "Pierwsze zdanie metod. Drugie zdanie metod.",
        "1. Wyniki\nZdanie wyników.",
    ]


@pytest.mark.unit
def test_chunk_keeps_heading_on_its_own_line() -> None:
    text = (
        "Analysis was corrected (p = .0125).\n\n"
        "#### Results\n\n"
        "Table 3 shows the correlation. L1 was positively correlated."
    )

    chunks = DocumentChunker(max_chars=3000, overlap_sentences=0).chunk(text)

    assert len(chunks) == 1
    assert "\n#### Results\n" in chunks[0].text
    assert "Table 3 shows the correlation. L1 was positively correlated." in (
        chunks[0].text
    )


@pytest.mark.unit
def test_chunk_keeps_table_rows_one_per_line() -> None:
    rows = [
        "|  | r | p |",
        "| - | - | - |",
        "| TNW | .334 | .010 a |",
        "| L1 | .403 | .002 a |",
    ]
    text = "Table 3. Correlations.\n\n" + "\n".join(rows) + "\n\nNote text."

    chunks = DocumentChunker(max_chars=3000, overlap_sentences=0).chunk(text)

    assert len(chunks) == 1
    lines = chunks[0].text.split("\n")
    for row in rows:
        assert row in lines


@pytest.mark.unit
def test_chunk_text_respects_max_chars_with_structure() -> None:
    text = (
        "## Opis\n\nPierwsze zdanie opisu. Drugie zdanie opisu.\n\n---\n\n"
        "Wskaźniki:\n- krótsze teksty\n- mniejsza liczba słów\n\n"
        "| A | B |\n| 1 | 2 |\n\n## Interpretacja\n\nOstatnie zdanie."
    )

    chunks = DocumentChunker(max_chars=60, overlap_sentences=1).chunk(text)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 60
        assert chunk.text == text[chunk.start_char : chunk.end_char]
