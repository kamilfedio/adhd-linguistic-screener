from pathlib import Path
from typing import Any

import pytest

from adhd_screener.llm import CompletionError, load_prompt
from adhd_screener.pipelines.extract import FlashcardPipeline
from adhd_screener.schemas import FlashcardSchema
from adhd_screener.services import DocumentChunker
from tests.extraction_script import ARTICLE
from tests.extraction_script import scripted_llm as FakeLLM  # noqa: N812
from tests.fakes import ScriptedLLM

pytestmark = pytest.mark.unit


class FakeLoader:
    def __init__(self, text: str) -> None:
        self.text = text

    def load(self, path: Path) -> str:
        return self.text


def run(
    text: str,
    dedup_groups: list[list[int]] | None = None,
    *,
    fail_first: int = 0,
    disable_thinking: bool = False,
) -> Any:
    pipeline = FlashcardPipeline(
        llm=FakeLLM(dedup_groups, fail_first=fail_first),
        loader=FakeLoader(text),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
        disable_thinking=disable_thinking,
    )
    return pipeline.run(Path("article.md"))


def sample_cards() -> list[FlashcardSchema]:
    return [
        FlashcardSchema(
            feature="f",
            measure="a",
            direction="more",
            population="adult",
            description="da",
            quotes=["qa"],
        ),
        FlashcardSchema(
            feature="f",
            measure="b",
            direction="more",
            population="adult",
            description="db",
            quotes=["qb"],
        ),
    ]


def test_pipeline_builds_flashcards_from_own_results_only() -> None:
    ctx = run(ARTICLE)

    assert [s.zone for s in ctx.statements][:2] == ["introduction", "results"]
    assert not ctx.statements[-1].quote_ok
    assert {c.measure for c in ctx.flashcards} == {
        "średnia długość wypowiedzi (MLU)",
        "długość wypowiedzi w słowach (ULW)",
    }
    mlu = ctx.flashcards[0]
    assert mlu.direction == "more"
    assert mlu.population == "adult"
    assert len(mlu.quotes) == 2
    assert mlu.description == (
        "Mierzono średnią liczbę słów w wypowiedzi. "
        "Wartość była wyższa w grupie z ADHD niż w grupie kontrolnej."
    )
    assert mlu.metric_id == "MLU"


def test_pipeline_drops_duplicates_reported_by_llm() -> None:
    ctx = run(ARTICLE, dedup_groups=[[0, 1]])

    assert len(ctx.flashcards) == 1
    assert len(ctx.flashcards[0].quotes) == 2  # the first card, unchanged


def test_pipeline_skips_review_articles() -> None:
    ctx = run("A systematic review of speech in ADHD.\n\n" + ARTICLE)

    assert ctx.candidates == []
    assert ctx.flashcards == []


def test_an_llm_error_surfaces() -> None:
    pipeline = FlashcardPipeline(
        llm=FakeLLM(fail_first=1),
        loader=FakeLoader(ARTICLE),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    with pytest.raises(CompletionError):
        pipeline._ask_json(load_prompt("flashcards_glossary"), "prompt")


def test_a_reply_that_is_not_a_json_object_is_an_error() -> None:
    glossary = load_prompt("flashcards_glossary")
    pipeline = FlashcardPipeline(
        llm=ScriptedLLM({glossary: "[1, 2]"}),
        loader=FakeLoader(ARTICLE),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    with pytest.raises(ValueError, match="not a JSON object"):
        pipeline._ask_json(glossary, "prompt")


def test_an_empty_list_reply_means_nothing_found() -> None:
    glossary = load_prompt("flashcards_glossary")
    pipeline = FlashcardPipeline(
        llm=ScriptedLLM({glossary: "[]"}),
        loader=FakeLoader(ARTICLE),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    assert pipeline._ask_json(glossary, "prompt") == {}


def test_pipeline_passes_disable_thinking_to_llm() -> None:
    llm = FakeLLM()
    pipeline = FlashcardPipeline(
        llm=llm,
        loader=FakeLoader(ARTICLE),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
        disable_thinking=True,
    )
    pipeline.run(Path("article.md"))
    assert llm.disable_thinking_flags
    assert all(llm.disable_thinking_flags)


def test_deduplicate_ignores_non_int_group_members() -> None:
    llm = FakeLLM(dedup_groups=[["0", 1], [0, True], "bad", [0, 1]])  # type: ignore
    pipeline = FlashcardPipeline(
        llm=llm,
        loader=FakeLoader(ARTICLE),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    cards = pipeline._deduplicate(sample_cards())
    assert len(cards) == 1
    assert cards[0].quotes == ["qa"]


def test_run_text_matches_run_through_a_loader() -> None:
    pipeline = FlashcardPipeline(
        llm=FakeLLM(),
        loader=None,
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    assert pipeline.run_text(ARTICLE).flashcards == run(ARTICLE).flashcards


def test_run_without_a_loader_raises() -> None:
    pipeline = FlashcardPipeline(
        llm=FakeLLM(),
        loader=None,
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    with pytest.raises(ValueError, match="run_text"):
        pipeline.run(Path("article.md"))


def test_the_stored_quote_is_the_documents_own_text_not_the_models() -> None:
    model_quote = "mean length of  utterance MLU was higher in the ADHD group"
    labels = {
        "statements": [
            {
                "quote": model_quote,
                "statement_type": "result",
                "effect": "increased",
                "scope": "clinical_group",
                "population": "adults",
                "metric_id": "MLU",
            }
        ]
    }
    llm = FakeLLM()
    llm.script[load_prompt("flashcards_label")] = labels
    pipeline = FlashcardPipeline(
        llm=llm,
        loader=None,
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )

    ctx = pipeline.run_text(ARTICLE)

    assert [c.quotes for c in ctx.flashcards] == [
        ["Mean length of utterance (MLU) was higher in the ADHD group"]
    ]
    assert ctx.flashcards[0].quotes[0] in ARTICLE
