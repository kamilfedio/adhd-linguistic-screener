import json
from pathlib import Path
from typing import Any

import pytest

from adhd_screener.clients.llm import CompletionError
from adhd_screener.pipelines.extract import FlashcardPipeline
from adhd_screener.pipelines.utils import load_prompt
from adhd_screener.schemas import FlashcardSchema
from adhd_screener.services import DocumentChunker

pytestmark = pytest.mark.unit

ARTICLE = """## Introduction

Previous studies found more pauses in ADHD (Smith, 2010).

## Results

Mean length of utterance (MLU) was higher in the ADHD group.
MLU was positively correlated with ADHD symptoms.
MLU was lower in ADHD participants during the second task.
Pauses may be longer in ADHD.
Utterance length in words was higher in the ADHD group.
"""


def statement(quote: str, effect: str, metric_id: str) -> dict[str, str]:
    return {
        "quote": quote,
        "statement_type": "result",
        "effect": effect,
        "scope": "clinical_group",
        "population": "adults",
        "metric_id": metric_id,
    }


GLOSSARY = {
    "metrics": [
        {
            "id": "MLU",
            "aliases": ["mean length of utterance"],
            "name_pl": "średnia długość wypowiedzi",
            "what_pl": "średnią liczbę słów w wypowiedzi",
            "phenomenon_pl": "długość wypowiedzi",
        },
        {
            "id": "ULW",
            "aliases": ["utterance length in words"],
            "name_pl": "długość wypowiedzi w słowach",
            "what_pl": "liczbę słów",
            "phenomenon_pl": "długość wypowiedzi",
        },
        {
            "id": "pause",
            "aliases": ["pauses"],
            "name_pl": "pauzy",
            "what_pl": "pauzy",
            "phenomenon_pl": "przerwy",
        },
    ]
}
LABELS = {
    "statements": [
        statement(
            "Previous studies found more pauses in ADHD (Smith, 2010).",
            "increased",
            "pause",
        ),
        statement(
            "Mean length of utterance (MLU) was higher in the ADHD group.",
            "increased",
            "MLU",
        ),
        statement(
            "MLU was positively correlated with ADHD symptoms.", "increased", "MLU"
        ),
        statement(
            "MLU was lower in ADHD participants during the second task.",
            "decreased",
            "MLU",
        ),
        statement("Pauses may be longer in ADHD.", "increased", "pause"),
        statement(
            "Utterance length in words was higher in the ADHD group.",
            "increased",
            "ULW",
        ),
        {
            "quote": "A sentence the model made up.",
            "statement_type": "result",
            "effect": "increased",
            "metric_id": "MLU",
        },
    ]
}


class FakeLLM:
    """Answers by system prompt, so the test does not depend on call order."""

    def __init__(
        self,
        dedup_groups: list[list[int]] | None = None,
        *,
        categorize: Any = 1,
        fail_first: int = 0,
    ) -> None:
        self.responses = {
            load_prompt("flashcards_glossary"): GLOSSARY,
            load_prompt("flashcards_label"): LABELS,
            load_prompt("flashcards_dedup"): {
                "explanation": "",
                "groups": dedup_groups or [],
            },
            load_prompt("flashcards_categorize"): {"category": categorize},
        }
        self.system_prompts: list[str | None] = []
        self.disable_thinking_flags: list[bool] = []
        self._fail_first = fail_first
        self.ask_count = 0

    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        self.ask_count += 1
        self.system_prompts.append(system_prompt)
        self.disable_thinking_flags.append(disable_thinking)
        if self.ask_count <= self._fail_first:
            raise CompletionError("transient")
        response: Any = self.responses[system_prompt or ""]
        return f"```json\n{json.dumps(response)}\n```"


class FakeLoader:
    def __init__(self, text: str) -> None:
        self.text = text

    def load(self, path: Path) -> str:
        return self.text


def run(
    text: str,
    dedup_groups: list[list[int]] | None = None,
    *,
    categorize: Any = 1,
    fail_first: int = 0,
    disable_thinking: bool = False,
) -> Any:
    pipeline = FlashcardPipeline(
        llm=FakeLLM(dedup_groups, categorize=categorize, fail_first=fail_first),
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
            scope="clinical_group",
            attention_required=False,
            description="da",
            source_fragment="qa",
            quotes=["qa"],
            chunk_ids=[0],
        ),
        FlashcardSchema(
            feature="f",
            measure="b",
            direction="more",
            population="adult",
            scope="clinical_group",
            attention_required=False,
            description="db",
            source_fragment="qb",
            quotes=["qb"],
            chunk_ids=[1],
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
    assert mlu.attention_required
    assert mlu.population == "adult"
    assert len(mlu.quotes) == 2
    assert mlu.description == (
        "Mierzono średnią liczbę słów w wypowiedzi. "
        "Wartość była wyższa w grupie z ADHD niż w grupie kontrolnej."
    )
    assert mlu.category == "language_production"


def test_pipeline_merges_duplicates_reported_by_llm() -> None:
    ctx = run(ARTICLE, dedup_groups=[[0, 1]])

    assert len(ctx.flashcards) == 1
    assert len(ctx.flashcards[0].quotes) == 3


def test_pipeline_skips_review_articles() -> None:
    ctx = run("A systematic review of speech in ADHD.\n\n" + ARTICLE)

    assert ctx.candidates == []
    assert ctx.flashcards == []


def test_ask_json_retries_once_then_succeeds() -> None:
    llm = FakeLLM(fail_first=1)
    pipeline = FlashcardPipeline(
        llm=llm,
        loader=FakeLoader(ARTICLE),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    payload = pipeline._ask_json(load_prompt("flashcards_glossary"), "prompt")
    assert payload == GLOSSARY
    assert llm.ask_count == 2


def test_ask_json_returns_empty_dict_after_two_failures() -> None:
    llm = FakeLLM(fail_first=2)
    pipeline = FlashcardPipeline(
        llm=llm,
        loader=FakeLoader(ARTICLE),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    assert pipeline._ask_json(load_prompt("flashcards_glossary"), "prompt") == {}
    assert llm.ask_count == 2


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


@pytest.mark.parametrize("category", [None, "1", True, -1])
def test_categorize_falls_back_to_other_for_bad_index(category: Any) -> None:
    llm = FakeLLM(categorize=category)
    pipeline = FlashcardPipeline(
        llm=llm,
        loader=FakeLoader(ARTICLE),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    cards = pipeline._categorize(sample_cards()[:1])
    assert cards[0].category == "other"


def test_deduplicate_ignores_non_int_group_members() -> None:
    llm = FakeLLM(dedup_groups=[["0", 1], [0, True], "bad", [0, 1]])  # type: ignore
    pipeline = FlashcardPipeline(
        llm=llm,
        loader=FakeLoader(ARTICLE),
        chunker=DocumentChunker(max_chars=3000, overlap_sentences=3),
    )
    cards = pipeline._deduplicate(sample_cards())
    assert len(cards) == 1
    assert cards[0].quotes == ["qa", "qb"]
