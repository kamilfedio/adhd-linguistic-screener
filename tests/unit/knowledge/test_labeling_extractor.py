import pytest

from adhd_screener.contracts import Document, Flashcard
from adhd_screener.knowledge import LabelingExtractor
from adhd_screener.knowledge.ingest import document_id
from adhd_screener.llm import load_prompt, prompt_hash
from adhd_screener.pipelines import FlashcardPipeline
from adhd_screener.schemas import FlashcardSchema
from adhd_screener.screening.matching import card_aliases, match_metric
from adhd_screener.services import DocumentChunker
from tests.extraction_script import ARTICLE, scripted_llm
from tests.fakes import ScriptedLLM

pytestmark = pytest.mark.unit


# Reviewed measures with no code function (yet): they stay `awaiting_llm`,
# `speech_only` or context. A new reviewed id must be added here or to METRICS.


def chunker() -> DocumentChunker:
    return DocumentChunker(max_chars=3000, overlap_sentences=3)


def document(text: str = ARTICLE) -> Document:
    return Document(
        id=document_id(text.encode()), title="article", source="a.md", text=text
    )


def extractor(dedup_groups: list[list[int]] | None = None) -> LabelingExtractor:
    return LabelingExtractor(
        scripted_llm(dedup_groups), chunker(), model="scripted", disable_thinking=True
    )


def test_cards_are_the_pipeline_cards_with_ids_and_provenance() -> None:
    doc = document()
    cards = extractor().extract(doc)
    pipeline = FlashcardPipeline(scripted_llm(), None, chunker(), True)
    expected = pipeline.run_text(doc.text).flashcards

    fields = set(FlashcardSchema.model_fields)
    assert [c.model_dump(mode="json", include=fields) for c in cards] == [
        e.model_dump(mode="json") for e in expected
    ]
    for card in cards:
        assert card.source_doc_ids == (doc.id,)
        assert (card.version, card.status) == (1, "proposed")
        assert card.provenance.extractor == "labeling/1"
        assert card.provenance.model == "scripted"
        assert card.provenance.prompt_hash == prompt_hash("flashcards_*.txt")


def test_card_ids_are_stable_and_unique() -> None:
    first = [c.id for c in extractor().extract(document())]
    assert first == [c.id for c in extractor().extract(document())]
    assert len(set(first)) == len(first)
    other = [c.id for c in extractor().extract(document(ARTICLE + "\nEnd.\n"))]
    assert set(other).isdisjoint(first)


def test_dedup_still_drops_duplicates() -> None:
    assert len(extractor(dedup_groups=[[0, 1]]).extract(document())) == 1


L1_ARTICLE = """## Results

Loops of one node (L1) were more frequent in the ADHD group.
Mean length of utterance (MLU) was higher in the ADHD group.
"""


def l1_extractor() -> LabelingExtractor:
    """The scripted article with one registered measure (L1) and one not (MLU)."""
    result = {
        "statement_type": "result",
        "effect": "increased",
        "scope": "clinical_group",
        "population": "adults",
    }
    llm = ScriptedLLM(
        {
            load_prompt("flashcards_glossary"): {
                "metrics": [
                    {"id": "L1", "aliases": ["loops of one node"], "name_pl": "pętle"},
                    {"id": "MLU", "aliases": [], "name_pl": "długość wypowiedzi"},
                ]
            },
            load_prompt("flashcards_label"): {
                "statements": [
                    result | {"quote": L1_ARTICLE.splitlines()[2], "metric_id": "L1"},
                    result | {"quote": L1_ARTICLE.splitlines()[3], "metric_id": "MLU"},
                ]
            },
            load_prompt("flashcards_dedup"): {"groups": []},
        }
    )
    return LabelingExtractor(llm, chunker(), model="scripted")


def unregistered(cards: list[Flashcard], listed: set[str]) -> list[str]:
    """Card ids that no registry function knows and that are not listed."""
    return [
        c.metric_id
        for c in cards
        if match_metric(c.metric_id, card_aliases(FlashcardSchema(**c.model_dump())))
        is None
        and c.metric_id not in listed
    ]


def test_extracted_metric_ids_are_in_the_registry_or_listed() -> None:
    """Semantic coupling guard on the extractor output itself."""
    cards = l1_extractor().extract(document(L1_ARTICLE))
    by_id = {c.metric_id: c for c in cards}
    assert set(by_id) == {"L1", "MLU"}

    l1 = FlashcardSchema(**by_id["L1"].model_dump())
    assert match_metric(l1.metric_id, card_aliases(l1)) == "l1_sga"
    assert unregistered(cards, listed={"MLU"}) == []


def test_the_guard_flags_an_unlisted_unregistered_id() -> None:
    cards = l1_extractor().extract(document(L1_ARTICLE))
    assert unregistered(cards, listed=set()) == ["MLU"]
    scripted = extractor().extract(document())
    assert sorted(unregistered(scripted, listed=set())) == ["MLU", "ULW"]
