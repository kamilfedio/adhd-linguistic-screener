from pathlib import Path
from typing import Any

import numpy as np

from adhd_screener.pipelines.extract import (
    DeduplicationStep,
    ExtractRulesStep,
    PipelineContext,
    VerifySourceFragmentsStep,
)
from adhd_screener.schemas import RuleSchema
from adhd_screener.services.document_chunker import DocumentChunk


class FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "system_prompt": system_prompt,
                "temperature": temperature,
                "model": model,
                "max_completion_tokens": max_completion_tokens,
                "disable_thinking": disable_thinking,
            }
        )
        return self.response


class FakeEmbeddingsClient:
    def __init__(self, embeddings: list[list[float]]) -> None:
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.calls: list[str | list[str]] = []

    def embed(self, text: str | list[str], query: bool = False) -> np.ndarray:
        del query
        self.calls.append(text)
        return self.embeddings


def _chunk(index: int = 0, text: str = "Badany fragment.") -> DocumentChunk:
    return DocumentChunk(
        index=index,
        text=text,
        start_char=0,
        end_char=len(text),
        sentence_count=1,
    )


def _prompt_file(tmp_path: Path) -> Path:
    path = tmp_path / "prompt.txt"
    path.write_text("Prompt testowy.")
    return path


def _rule(name: str, description: str) -> RuleSchema:
    return RuleSchema(
        name=name,
        description=description,
        type="local",
        source_fragment="fragment źródłowy",
        examples=[],
    )


def test_try_chunk_accepts_json_wrapped_in_markdown(tmp_path: Path) -> None:
    llm = FakeLLM(
        """```json
{
  "explanation": "Dodano regułę krotkie-odpowiedzi.",
  "rules": [
    {
      "name": "krotkie-odpowiedzi",
      "description": "Pacjent odpowiada bardzo krótko.",
      "type": "local",
      "source_fragment": "Krótki opis źródłowy.",
      "examples": [
        {
          "text": "Tak.",
          "label": "positive",
          "source_fragment": "Krótki opis źródłowy."
        }
      ]
    }
  ]
}
```"""
    )
    step = ExtractRulesStep(llm=llm, system_prompt_path=_prompt_file(tmp_path))  # type: ignore

    rules = step._try_chunk(_chunk(), tries=1)

    assert len(rules) == 1
    assert rules[0].name == "krotkie-odpowiedzi"
    assert rules[0].type == "local"
    assert rules[0].examples[0].text == "Tak."


def test_try_chunk_treats_empty_rules_object_as_no_rules(tmp_path: Path) -> None:
    llm = FakeLLM(
        """```json
{
  "explanation": "Nie dodano reguł.",
  "rules": {}
}
```"""
    )
    step = ExtractRulesStep(llm=llm, system_prompt_path=_prompt_file(tmp_path))

    rules = step._try_chunk(_chunk(), tries=1)

    assert rules == []


def test_extract_rules_assigns_source_chunk_index(tmp_path: Path) -> None:
    llm = FakeLLM(
        """{
  "explanation": "Dodano regułę.",
  "rules": [
    {
      "name": "krotkie-odpowiedzi",
      "description": "Pacjent odpowiada bardzo krótko.",
      "type": "local",
      "source_fragment": "Badany fragment",
      "examples": []
    }
  ]
}"""
    )
    step = ExtractRulesStep(llm=llm, system_prompt_path=_prompt_file(tmp_path))  # type: ignore
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        chunks=[
            _chunk(index=0, text="Pierwszy badany fragment."),
            _chunk(index=1, text="Drugi badany fragment."),
        ],
    )

    result = step.run(ctx)

    assert [rule.chunk_index for rule in result.rules] == [0, 1]


def test_deduplication_removes_hard_threshold_duplicates(tmp_path: Path) -> None:
    first = _rule("krótkie odpowiedzi", "Pacjent odpowiada bardzo krótko.")
    duplicate = _rule(
        "lakoniczne wypowiedzi",
        "Pacjent używa bardzo krótkich odpowiedzi.",
    )
    distinct = _rule("zmiana tematu", "Pacjent gwałtownie zmienia temat wypowiedzi.")
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        verified_rules=[first, duplicate, distinct],
    )
    embeddings = FakeEmbeddingsClient(
        [
            [1.0, 0.0],
            [0.96, 0.28],
            [0.0, 1.0],
        ]
    )
    llm = FakeLLM('{"result": "False"}')
    step = DeduplicationStep(
        embedding_client=embeddings,  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
        system_prompt=_prompt_file(tmp_path),
        similarity_threshold=0.9,
        similarity_hard_threshold=0.95,
    )

    result = step.run(ctx)

    assert result.deduplicated_rules == [first, distinct]
    assert embeddings.calls == [
        [
            "krótkie odpowiedzi: pacjent odpowiada bardzo krótko.",
            "lakoniczne wypowiedzi: pacjent używa bardzo krótkich odpowiedzi.",
            "zmiana tematu: pacjent gwałtownie zmienia temat wypowiedzi.",
        ]
    ]
    assert llm.calls == []


def test_deduplication_keeps_soft_match_when_llm_says_false(tmp_path: Path) -> None:
    first = _rule("krótkie odpowiedzi", "Pacjent odpowiada bardzo krótko.")
    similar = _rule("odpowiedzi bez szczegółów", "Pacjent pomija detale w odpowiedzi.")
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        verified_rules=[first, similar],
    )
    embeddings = FakeEmbeddingsClient(
        [
            [1.0, 0.0],
            [0.92, 0.39],
        ]
    )
    llm = FakeLLM('{"result": "False"}')
    step = DeduplicationStep(
        embedding_client=embeddings,  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
        system_prompt=_prompt_file(tmp_path),
        similarity_threshold=0.9,
        similarity_hard_threshold=0.95,
    )

    result = step.run(ctx)

    assert result.deduplicated_rules == [first, similar]
    assert len(llm.calls) == 1


def test_deduplication_removes_soft_match_when_llm_says_true(tmp_path: Path) -> None:
    first = _rule("krótkie odpowiedzi", "Pacjent odpowiada bardzo krótko.")
    duplicate = _rule("lakoniczne wypowiedzi", "Pacjent używa krótkich odpowiedzi.")
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        verified_rules=[first, duplicate],
    )
    embeddings = FakeEmbeddingsClient(
        [
            [1.0, 0.0],
            [0.92, 0.39],
        ]
    )
    llm = FakeLLM('{"result": "True"}')
    step = DeduplicationStep(
        embedding_client=embeddings,  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
        system_prompt=_prompt_file(tmp_path),
        similarity_threshold=0.9,
        similarity_hard_threshold=0.95,
    )

    result = step.run(ctx)

    assert result.deduplicated_rules == [first]
    assert len(llm.calls) == 1


def test_deduplication_keeps_all_rules_when_similarity_is_below_threshold(
    tmp_path: Path,
) -> None:
    first = _rule("krótkie odpowiedzi", "Pacjent odpowiada bardzo krótko.")
    distinct = _rule("zmiana tematu", "Pacjent gwałtownie zmienia temat wypowiedzi.")
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        verified_rules=[first, distinct],
    )
    embeddings = FakeEmbeddingsClient(
        [
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )
    llm = FakeLLM('{"result": "True"}')
    step = DeduplicationStep(
        embedding_client=embeddings,  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
        system_prompt=_prompt_file(tmp_path),
        similarity_threshold=0.9,
        similarity_hard_threshold=0.95,
    )

    result = step.run(ctx)

    assert result.deduplicated_rules == [first, distinct]
    assert llm.calls == []


def test_verify_source_fragments_accepts_rule_from_first_chunk(
    tmp_path: Path,
) -> None:
    rule = RuleSchema(
        chunk_index=0,
        name="krótkie odpowiedzi",
        description="Pacjent odpowiada bardzo krótko.",
        type="local",
        source_fragment="Badany fragment",
        examples=[],
    )
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        chunks=[_chunk()],
        rules=[rule],
    )
    step = VerifySourceFragmentsStep()

    result = step.run(ctx)

    assert result.verified_rules == [rule]


def test_verify_source_fragments_accepts_normalized_whitespace(
    tmp_path: Path,
) -> None:
    rule = RuleSchema(
        chunk_index=0,
        name="krotkie odpowiedzi",
        description="Pacjent odpowiada bardzo krotko.",
        type="local",
        source_fragment="Badany   fragment z\ntekstu",
        examples=[],
    )
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        chunks=[_chunk(text="Badany fragment z tekstu.")],
        rules=[rule],
    )
    step = VerifySourceFragmentsStep()

    result = step.run(ctx)

    assert result.verified_rules == [rule]


def test_verify_source_fragments_accepts_punctuation_differences(
    tmp_path: Path,
) -> None:
    rule = RuleSchema(
        chunk_index=0,
        name="pragmatyka-przerywanie",
        description="Pacjent czesciej przerywa rozmowcy.",
        type="global",
        source_fragment=(
            "more interruption/overlap of speakers, no feedback to speakers, "
            "poor cohesion, and lack of subject specificity."
        ),
        examples=[],
    )
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        chunks=[
            _chunk(
                text=(
                    "more frequent inappropriate pragmatic behavior (no response "
                    "to a question or request, more interruption/overlap of "
                    "speakers, no feedback to speakers, poor cohesion, and lack "
                    "of subject specificity)."
                ),
            )
        ],
        rules=[rule],
    )
    step = VerifySourceFragmentsStep()

    result = step.run(ctx)

    assert result.verified_rules == [rule]
