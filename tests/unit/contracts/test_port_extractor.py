"""One contract for every `Extractor` adapter (labeling and one-shot baseline).

Both read the same document through a scripted LLM, so the contract is about
what leaves the port, not about the model.
"""

from collections.abc import Callable

import pytest

from adhd_screener.contracts import Document, Flashcard
from adhd_screener.knowledge import Extractor, LabelingExtractor
from adhd_screener.knowledge.ingest import document_id
from adhd_screener.llm import load_prompt, quote_position
from adhd_screener.schemas import FlashcardSchema
from adhd_screener.screening.matching import card_aliases, match_metric
from adhd_screener.services import DocumentChunker
from tests.fakes import ScriptedLLM

pytestmark = pytest.mark.unit

TEXT = """## Results

Loops of one node (L1) were more frequent in the ADHD group.
Mean length of utterance (MLU) was higher in the ADHD group.
"""
L1_LINE = TEXT.splitlines()[2]
MADE_UP = "A sentence the model made up."


def chunker() -> DocumentChunker:
    return DocumentChunker(max_chars=3000, overlap_sentences=3)


def labeling() -> Extractor:
    statement = {
        "statement_type": "result",
        "effect": "increased",
        "scope": "clinical_group",
        "population": "adults",
        "metric_id": "L1",
    }
    llm = ScriptedLLM(
        {
            load_prompt("flashcards_glossary"): {
                "metrics": [
                    {"id": "L1", "aliases": ["loops of one node"], "name_pl": "pętle"}
                ]
            },
            load_prompt("flashcards_label"): {
                "statements": [
                    statement | {"quote": L1_LINE},
                    statement | {"quote": MADE_UP},
                ]
            },
            load_prompt("flashcards_dedup"): {"groups": []},
        }
    )
    return LabelingExtractor(llm, chunker(), model="scripted")


@pytest.fixture(params=[labeling], ids=["labeling"])
def make(request: pytest.FixtureRequest) -> Callable[[], Extractor]:
    return request.param


def document() -> Document:
    return Document(id=document_id(TEXT.encode()), title="a", source="a.md", text=TEXT)


def in_vocabulary(card: Flashcard) -> bool:
    aliases = card_aliases(FlashcardSchema(**card.model_dump()))
    return card.metric_id == "" or match_metric(card.metric_id, aliases) is not None


def test_it_names_itself_and_its_provenance(make: Callable[[], Extractor]) -> None:
    extractor = make()
    assert extractor.name
    assert extractor.provenance.extractor.startswith(f"{extractor.name}/")
    assert extractor.provenance.model == "scripted"
    assert len(extractor.provenance.prompt_hash) == 64


def test_it_returns_proposed_contract_cards_with_provenance(
    make: Callable[[], Extractor],
) -> None:
    extractor, doc = make(), document()
    cards = extractor.extract(doc)
    assert cards
    for card in cards:
        assert isinstance(card, Flashcard)
        assert (card.version, card.status) == (1, "proposed")
        assert card.source_doc_ids == (doc.id,)
        assert card.provenance == extractor.provenance
    assert len({c.id for c in cards}) == len(cards)


def test_metric_ids_are_in_the_vocabulary_or_empty(
    make: Callable[[], Extractor],
) -> None:
    assert all(in_vocabulary(card) for card in make().extract(document()))


def test_every_quote_is_verbatim_in_the_document(
    make: Callable[[], Extractor],
) -> None:
    doc = document()
    cards = make().extract(doc)
    quotes = [q for card in cards for q in card.quotes]
    assert quotes
    assert MADE_UP not in quotes
    assert all(quote_position(q, doc.text) is not None for q in quotes)


def test_the_same_document_gives_the_same_cards(make: Callable[[], Extractor]) -> None:
    doc = document()
    assert make().extract(doc) == make().extract(doc)
