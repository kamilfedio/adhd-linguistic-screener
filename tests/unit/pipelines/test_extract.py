import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from adhd_screener.clients.llm import CompletionError
from adhd_screener.pipelines.extract import (
    DeduplicationStep,
    ExtractRulesStep,
    PipelineContext,
    VerifySourceFragmentsStep,
    build_extract_chunk_prompt,
)
from adhd_screener.schemas import RuleExample, RuleSchema
from adhd_screener.services.document_chunker import DocumentChunk


class FakeLLM:
    def __init__(self, response: str | Exception | list[str | Exception]) -> None:
        self.responses = (
            [response] if isinstance(response, str | Exception) else list(response)
        )
        self._call_index = 0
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
        index = min(self._call_index, len(self.responses) - 1)
        self._call_index += 1
        response = self.responses[index]
        if isinstance(response, Exception):
            raise response
        return response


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


def _balanced_examples() -> list[RuleExample]:
    return [
        RuleExample(text="Tak.", label="positive"),
        RuleExample(text="Poszedłem wczoraj do sklepu po chleb.", label="negative"),
    ]


def _rule(name: str, description: str) -> RuleSchema:
    return RuleSchema(
        name=name,
        description=description,
        source_fragment="fragment źródłowy",
        examples=_balanced_examples(),
    )


def _valid_rule_json(
    *,
    name: str = "krotkie-odpowiedzi",
    description: str = "Pacjent odpowiada bardzo krótko.",
    source_fragment: str | list[str] = "Krótki opis źródłowy.",
    examples: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    if examples is None:
        examples = [
            {"text": "Tak.", "label": "positive"},
            {
                "text": "Poszedłem wczoraj do sklepu po chleb.",
                "label": "negative",
            },
        ]
    return {
        "name": name,
        "description": description,
        "source_fragment": source_fragment,
        "examples": examples,
    }


def test_try_chunk_accepts_json_wrapped_in_markdown(tmp_path: Path) -> None:
    payload = {
        "explanation": "Dodano regułę krotkie-odpowiedzi.",
        "rules": [_valid_rule_json()],
    }
    llm = FakeLLM(f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```")
    step = ExtractRulesStep(llm=llm, system_prompt_path=_prompt_file(tmp_path))  # type: ignore

    rules = step._try_chunk(_chunk(), tries=1)

    assert len(rules) == 1
    assert rules[0].name == "krotkie-odpowiedzi"
    assert rules[0].examples[0].text == "Tak."


def test_extract_chunk_response_uses_shared_chunk_prompt(tmp_path: Path) -> None:
    llm = FakeLLM('{"explanation": "Brak reguł.", "rules": []}')
    step = ExtractRulesStep(llm=llm, system_prompt_path=_prompt_file(tmp_path))
    chunk = _chunk(text="Tekst wejściowy.")

    step.extract_chunk_response(chunk, tries=1)

    assert llm.calls[0]["prompt"] == build_extract_chunk_prompt(chunk, rules=[])


def test_extract_chunk_response_repairs_trailing_gemma_garbage(
    tmp_path: Path,
) -> None:
    rule = _valid_rule_json(source_fragment="Badany fragment.")
    llm = FakeLLM(
        json.dumps(
            {"explanation": "Dodano regułę.", "rules": [rule]},
            ensure_ascii=False,
        )
        + "]}"
    )
    step = ExtractRulesStep(llm=llm, system_prompt_path=_prompt_file(tmp_path))

    output = step.extract_chunk_response(_chunk(), tries=1)

    payload = json.loads(output)
    assert payload["rules"][0]["name"] == "krotkie-odpowiedzi"
    assert payload["rules"][0]["chunk_index"] == 0


def test_extract_chunk_response_recovers_missing_leading_brace(
    tmp_path: Path,
) -> None:
    payload = {
        "explanation": "Dodano reguły a i b.",
        "rules": [
            _valid_rule_json(name="a", description="Opis a."),
            _valid_rule_json(name="b", description="Opis b."),
        ],
    }
    malformed = json.dumps(payload, ensure_ascii=False)[1:]
    llm = FakeLLM(malformed)
    step = ExtractRulesStep(llm=llm, system_prompt_path=_prompt_file(tmp_path))

    output = step.extract_chunk_response(_chunk(), tries=1)

    payload_out = json.loads(output)
    assert [rule["name"] for rule in payload_out["rules"]] == ["a", "b"]
    assert len(llm.calls) == 1


def test_extract_chunk_response_never_returns_broken_json(tmp_path: Path) -> None:
    llm = FakeLLM("not-json-at-all")
    step = ExtractRulesStep(llm=llm, system_prompt_path=_prompt_file(tmp_path))

    output = step.extract_chunk_response(_chunk(), tries=2)

    payload = json.loads(output)
    assert payload["rules"] == []
    assert "Nie udało się" in payload["explanation"]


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
    rule = _valid_rule_json(source_fragment="Badany fragment")
    llm = FakeLLM(
        json.dumps(
            {"explanation": "Dodano regułę.", "rules": [rule]},
            ensure_ascii=False,
        )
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


def test_extract_chunk_response_retries_incomplete_examples(
    tmp_path: Path,
) -> None:
    incomplete = _valid_rule_json(examples=[])
    complete = _valid_rule_json(source_fragment="Badany fragment.")
    llm = FakeLLM(
        [
            json.dumps(
                {"explanation": "Dodano regułę.", "rules": [incomplete]},
                ensure_ascii=False,
            ),
            json.dumps(
                {"explanation": "Dodano regułę.", "rules": [complete]},
                ensure_ascii=False,
            ),
        ]
    )
    step = ExtractRulesStep(llm=llm, system_prompt_path=_prompt_file(tmp_path))

    output = step.extract_chunk_response(_chunk(), tries=3)

    payload = json.loads(output)
    assert len(llm.calls) == 2
    assert payload["rules"][0]["name"] == "krotkie-odpowiedzi"
    assert {ex["label"] for ex in payload["rules"][0]["examples"]} == {
        "positive",
        "negative",
    }


def test_rule_schema_coerces_list_source_fragment_to_string() -> None:
    rule = RuleSchema.model_validate(
        {
            "name": "problemy-z-organizacja-narracji",
            "description": "Opis.",
            "source_fragment": [
                "While control narratives were sequential.",
                "Foo.",
            ],
            "examples": _balanced_examples(),
        }
    )

    assert rule.source_fragment == "While control narratives were sequential. Foo."


def test_rule_schema_keeps_plain_string_source_fragment_unchanged() -> None:
    rule = RuleSchema(
        name="problemy-z-organizacja-narracji",
        description="Opis.",
        source_fragment="Plain contiguous quote.",
        examples=_balanced_examples(),
    )

    assert rule.source_fragment == "Plain contiguous quote."


def test_extract_chunk_response_accepts_list_source_fragment(
    tmp_path: Path,
) -> None:
    quote = (
        "While control narratives were typically sequential, with no or "
        "little recursiveness, narratives were convoluted in ADHD patients."
    )
    rule = _valid_rule_json(source_fragment=[quote])
    llm = FakeLLM(
        json.dumps(
            {"explanation": "Dodano regułę.", "rules": [rule]},
            ensure_ascii=False,
        )
    )
    step = ExtractRulesStep(
        llm=llm,
        system_prompt_path=_prompt_file(tmp_path),
    )

    output = step.extract_chunk_response(_chunk(text=quote), tries=1)

    payload = json.loads(output)
    assert len(llm.calls) == 1
    assert payload["rules"][0]["source_fragment"] == quote


def test_rule_schema_requires_balanced_examples() -> None:
    RuleSchema(
        name="krotkie-odpowiedzi",
        description="Krótko.",
        source_fragment="fragment",
        examples=_balanced_examples(),
    )

    with pytest.raises(ValidationError, match="positive"):
        RuleSchema(
            name="krotkie-odpowiedzi",
            description="Krótko.",
            source_fragment="fragment",
            examples=[],
        )

    with pytest.raises(ValidationError, match="positive"):
        RuleSchema(
            name="krotkie-odpowiedzi",
            description="Krótko.",
            source_fragment="fragment",
            examples=[RuleExample(text="Tak.", label="positive")],
        )

    with pytest.raises(ValidationError, match="positive"):
        RuleSchema(
            name="krotkie-odpowiedzi",
            description="Krótko.",
            source_fragment="fragment",
            examples=[
                RuleExample(
                    text="Poszedłem wczoraj do sklepu po chleb.",
                    label="negative",
                )
            ],
        )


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


def test_deduplication_keeps_soft_match_when_llm_completion_fails(
    tmp_path: Path,
) -> None:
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
    llm = FakeLLM(CompletionError("LLM response did not contain text content"))
    step = DeduplicationStep(
        embedding_client=embeddings,  # type: ignore[arg-type]
        llm=llm,  # type: ignore[arg-type]
        system_prompt=_prompt_file(tmp_path),
        similarity_threshold=0.9,
        similarity_hard_threshold=0.95,
    )

    result = step.run(ctx)

    assert result.deduplicated_rules == [first, similar]
    assert len(llm.calls) == 3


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
        source_fragment="Badany fragment",
        examples=_balanced_examples(),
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
        source_fragment="Badany   fragment z\ntekstu",
        examples=_balanced_examples(),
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
        source_fragment=(
            "more interruption/overlap of speakers, no feedback to speakers, "
            "poor cohesion, and lack of subject specificity."
        ),
        examples=_balanced_examples(),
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


def test_verify_source_fragments_rejects_numbered_lit_review_citation(
    tmp_path: Path,
) -> None:
    fragment = (
        "Finally, deficits were demonstrated in comprehension and elaboration "
        "of the main plot, monitorization and autocorrection of speech, online "
        "monitorization and organization of discourse and story resolution; "
        "such deficits could be a linguistic expression of executive deficits "
        "often seen in ADHD [5-12]."
    )
    rule = RuleSchema(
        chunk_index=0,
        name="problemy-z-organizacja-narracji",
        description="Trudnosci w organizacji narracji.",
        source_fragment=fragment,
        examples=_balanced_examples(),
    )
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        chunks=[_chunk(text=fragment)],
        rules=[rule],
    )
    step = VerifySourceFragmentsStep()

    result = step.run(ctx)

    assert result.verified_rules == []


def test_verify_source_fragments_keeps_primary_finding_with_supporting_cite(
    tmp_path: Path,
) -> None:
    fragment = (
        "Our results suggest that the higher the number of ADHD symptoms, "
        "the less connectivity among words, and a higher number of words "
        "in narrative discourse [52]."
    )
    rule = RuleSchema(
        chunk_index=0,
        name="obnizona-spojnosc-wypowiedzi",
        description="Niska spojnosc wypowiedzi.",
        source_fragment=fragment,
        examples=_balanced_examples(),
    )
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        chunks=[_chunk(text=fragment)],
        rules=[rule],
    )
    step = VerifySourceFragmentsStep()

    result = step.run(ctx)

    assert result.verified_rules == [rule]


def test_deduplication_merges_same_name_rules_before_embedding(
    tmp_path: Path,
) -> None:
    kept = RuleSchema(
        chunk_index=1,
        name="gadatliwosc-verbosity",
        description="Zachowana po hard-merge.",
        source_fragment="TNW was positively correlated with ADHD symptoms.",
        examples=_balanced_examples(),
    )
    stale_verified = RuleSchema(
        chunk_index=19,
        name="gadatliwosc-verbosity",
        description="Nie powinna trafic do embeddingu.",
        source_fragment="they are more verbose",
        examples=_balanced_examples(),
    )
    ctx = PipelineContext(
        raw_file=tmp_path / "article.md",
        verified_rules=[kept, stale_verified],
    )
    embeddings = FakeEmbeddingsClient(
        embeddings=[[1.0, 0.0]],
    )
    llm = FakeLLM('{"result": false}')
    step = DeduplicationStep(
        embedding_client=embeddings,
        llm=llm,
        system_prompt=_prompt_file(tmp_path),
        similarity_threshold=0.9,
        similarity_hard_threshold=0.95,
    )

    result = step.run(ctx)

    assert result.deduplicated_rules == [kept]
    assert embeddings.calls == [["gadatliwosc-verbosity: zachowana po hard-merge."]]
    assert llm.calls == []
