import pytest

from adhd_screener.services.document_cleaner import DocumentCleaner


@pytest.mark.unit
def test_clean_removes_docling_pdf_artifacts() -> None:
    markdown = """
<!-- image -->

###### OPEN ACCESS

10|

## Results

Adolescents with ADHD showed Attention-De fi cit markers for the fi rst time.
The markers potentially re fl ecting difficulties were relevant.
"""

    cleaned = DocumentCleaner().clean(markdown)

    assert "<!-- image -->" not in cleaned
    assert "OPEN ACCESS" not in cleaned
    assert "10|" not in cleaned
    assert "Attention-Deficit" in cleaned
    assert "first time" in cleaned
    assert "reflecting difficulties" in cleaned


@pytest.mark.unit
def test_clean_removes_boilerplate_sections_until_next_same_level_heading() -> None:
    markdown = """
## Results

Important clinical marker.

## References

This bibliography entry should not reach the extractor.

## Discussion

Another relevant clinical marker.
"""

    cleaned = DocumentCleaner().clean(markdown)

    assert "Important clinical marker." in cleaned
    assert "This bibliography entry" not in cleaned
    assert "Another relevant clinical marker." in cleaned


@pytest.mark.unit
def test_clean_removes_formula_blocks_until_next_heading() -> None:
    markdown = """
##### Wordcount

Definition useful for the extractor.

<!-- formula-not-decoded -->

Where:

N = Total number of tokens in the text.

##### Lexical diversity

Another useful definition.
"""

    cleaned = DocumentCleaner().clean(markdown)

    assert "Definition useful for the extractor." in cleaned
    assert "formula-not-decoded" not in cleaned
    assert "N = Total number" not in cleaned
    assert "Another useful definition." in cleaned


@pytest.mark.unit
def test_clean_removes_figure_blocks_and_bibliographic_footnotes() -> None:
    markdown = """
##### Features

Character 3-grams capture subtle stylistic nuances.

1 Thorne A. Manual for Coding Events in Self-Defining Memories (2001).

####### FIGURE 1

This figure caption should not reach the extractor.

##### Hyperparameters

Class weights are tested.
"""

    cleaned = DocumentCleaner().clean(markdown)

    assert "Character 3-grams capture subtle stylistic nuances." in cleaned
    assert "Manual for Coding Events" not in cleaned
    assert "FIGURE 1" not in cleaned
    assert "This figure caption" not in cleaned
    assert "Class weights are tested." in cleaned


@pytest.mark.unit
def test_clean_removes_boilerplate_headings_after_ligature_normalization() -> None:
    markdown = """
### Confl ict of interest

The authors declare no commercial or financial relationships.

### Discussion

Lower cohesion is often observed in individuals with ADHD.

### Publisher ' s note

All claims expressed in this article are solely those of the authors.
"""

    cleaned = DocumentCleaner().clean(markdown)

    assert "commercial or financial relationships" not in cleaned
    assert "Lower cohesion is often observed" in cleaned
    assert "All claims expressed" not in cleaned
