import hashlib

from adhd_screener.contracts import Document, Flashcard, Provenance
from adhd_screener.llm import LLM, prompt_hash
from adhd_screener.pipelines import ExtractionContext, FlashcardPipeline
from adhd_screener.schemas import FlashcardSchema
from adhd_screener.services import DocumentChunker

PROMPT_PATTERN = "flashcards_*.txt"


def card_id(document_id: str, card: FlashcardSchema) -> str:
    measure = card.metric_id or f"measure:{card.measure}"  # never equal to a metric id
    key = "|".join([document_id, measure, card.direction, card.population])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def to_contract(
    card: FlashcardSchema, document: Document, provenance: Provenance
) -> Flashcard:
    return Flashcard.model_validate(
        card.model_dump()
        | {
            "id": card_id(document.id, card),
            "source_doc_ids": [document.id],
            "provenance": provenance,
        }
    )


class LabelingExtractor:
    """Glossary + closed labels by the LLM, filter and resolve in code.

    Wraps `FlashcardPipeline` unchanged; only the output becomes contract cards.
    """

    name = "labeling"
    version = "1"

    def __init__(
        self,
        llm: LLM,
        chunker: DocumentChunker,
        *,
        model: str,
        disable_thinking: bool = False,
    ) -> None:
        self._pipeline = FlashcardPipeline(
            llm=llm, loader=None, chunker=chunker, disable_thinking=disable_thinking
        )
        self.provenance = Provenance(
            extractor=f"{self.name}/{self.version}",
            model=model,
            prompt_hash=prompt_hash(PROMPT_PATTERN),
        )

    def run(self, document: Document) -> ExtractionContext:
        """The full pipeline context (glossary, statements), for debugging."""
        return self._pipeline.run_text(document.text)

    def extract(self, document: Document) -> list[Flashcard]:
        ctx = self.run(document)
        return [to_contract(c, document, self.provenance) for c in ctx.flashcards]
