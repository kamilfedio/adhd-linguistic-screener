import json
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol

import numpy as np
from loguru import logger
from pydantic import ValidationError

from adhd_screener.clients import EmbeddingsClient
from adhd_screener.clients.llm import CompletionError
from adhd_screener.schemas import ExtractRulesResponse, RuleSchema
from adhd_screener.services import DocumentChunk, DocumentChunker, DocumentLoader

from .schemas import RuleSimilarityChecker, SimilarRulePair
from .utils import (
    SupportsEmbed,
    SupportsLLMAsk,
    build_rule_texts,
    extract_json_content,
    is_literature_review_attribution,
    merge_rules_by_canonical_name,
    source_fragment_matches,
)

RuleSummary = dict[str, str]


def build_extract_chunk_prompt(
    chunk: DocumentChunk,
    rules: list[RuleSummary],
) -> str:
    return (
        "Existing Rules:\n"
        f"{json.dumps(rules, ensure_ascii=False)}\n\n"
        f"Input Fragment:\n'{chunk.text}'"
    )


@dataclass
class PipelineContext:
    raw_file: Path
    cleaned_file_content: str | None = None
    chunks: list[DocumentChunk] = field(default_factory=list)
    rules: list[RuleSchema] = field(default_factory=list)
    verified_rules: list[RuleSchema] = field(default_factory=list)
    deduplicated_rules: list[RuleSchema] = field(default_factory=list)

    errors: list[Exception] = field(default_factory=list)

    status: Literal["running", "completed", "failed", "waiting"] = "running"


class PipelineStep(Protocol):
    def run(self, ctx: PipelineContext) -> PipelineContext: ...


class LoadFileStep:
    def __init__(self, document_loader: DocumentLoader) -> None:
        self._document_loader = document_loader

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if ctx.cleaned_file_content:
            logger.debug(
                "LoadFileStep: skipping, content already loaded ({} chars)",
                len(ctx.cleaned_file_content),
            )
            return ctx

        try:
            logger.info("LoadFileStep: loading file {}", ctx.raw_file)
            content = self._document_loader.load(ctx.raw_file)
            ctx.cleaned_file_content = content
            logger.info(
                "LoadFileStep: loaded {} chars from {}",
                len(content),
                ctx.raw_file,
            )
        except Exception as e:
            logger.error("LoadFileStep: failed to load {}: {}", ctx.raw_file, e)
            ctx.errors.append(e)
            ctx.status = "failed"
        return ctx


class SplitToChunksStep:
    def __init__(self, chunker: DocumentChunker) -> None:
        self._chunker = chunker

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if len(ctx.chunks) > 0:
            logger.debug(
                "SplitToChunksStep: skipping, {} chunks already present",
                len(ctx.chunks),
            )
            return ctx

        if ctx.cleaned_file_content is None:
            logger.warning("SplitToChunksStep: no cleaned content, skipping")
            return ctx

        logger.info(
            "SplitToChunksStep: chunking {} chars",
            len(ctx.cleaned_file_content),
        )
        ctx.chunks = self._chunker.chunk(ctx.cleaned_file_content)
        logger.info("SplitToChunksStep: produced {} chunks", len(ctx.chunks))
        return ctx


class ExtractRulesStep:
    def __init__(
        self,
        llm: SupportsLLMAsk,
        system_prompt_path: Path = Path("./prompts/extract_rules.txt"),
        temperature: float = 0.1,
        max_completion_tokens: int = 4096,
        disable_thinking: bool = False,
    ) -> None:
        self._llm = llm

        self._system_prompt: str = system_prompt_path.read_text()
        self._temperature = temperature
        self._max_completion_tokens = max_completion_tokens
        self._disable_thinking = disable_thinking

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if len(ctx.rules) > 0:
            logger.debug(
                "ExtractRulesStep: skipping, {} rules already present",
                len(ctx.rules),
            )
            return ctx

        if len(ctx.chunks) == 0:
            logger.warning("ExtractRulesStep: no chunks, skipping")
            return ctx

        logger.info(
            "ExtractRulesStep: extracting rules from {} chunks",
            len(ctx.chunks),
        )
        rules: list[RuleSchema] = []
        extracted_rules: list[RuleSummary] = []
        empty_chunks = 0

        for chunk in ctx.chunks:
            logger.debug(
                "ExtractRulesStep: processing chunk {}/{} (index={}, {} chars, "
                "{} known rule names)",
                chunk.index + 1,
                len(ctx.chunks),
                chunk.index,
                len(chunk.text),
                len(extracted_rules),
            )
            rule_ = self._try_chunk(chunk, extracted_rules)
            if not rule_:
                empty_chunks += 1
                logger.debug(
                    "ExtractRulesStep: chunk {} yielded no rules",
                    chunk.index,
                )
            else:
                logger.info(
                    "ExtractRulesStep: chunk {} yielded {} rule(s): {}",
                    chunk.index,
                    len(rule_),
                    [rule.name for rule in rule_],
                )

            extracted_rules.extend(self._rule_summary(rule) for rule in rule_)
            rules.extend(rule_)

        ctx.rules = rules
        logger.info(
            "ExtractRulesStep: extracted {} rules from {} chunks ({} chunks empty)",
            len(rules),
            len(ctx.chunks),
            empty_chunks,
        )
        return ctx

    def extract_chunk_response(
        self,
        chunk: DocumentChunk,
        rules: list[RuleSummary] | None = None,
        tries: int = 3,
    ) -> str:
        response = self._extract_chunk_response_model(
            chunk,
            rules=[] if rules is None else rules,
            tries=tries,
        )
        return response.model_dump_json()

    def _extract_chunk_response_model(
        self, chunk: DocumentChunk, rules: list[RuleSummary], tries: int = 3
    ) -> ExtractRulesResponse:
        empty_fallback = ExtractRulesResponse(
            explanation=(
                "Nie dodano reguł, ponieważ fragment nie zawiera "
                "wystarczających informacji językowych."
            ),
            rules=[],
        )
        failed_fallback = ExtractRulesResponse(
            explanation="Nie udało się wyekstrahować reguł.",
            rules=[],
        )

        prompt_text = self._chunk_prompt(chunk, rules)

        for idx in range(tries):
            logger.debug(
                "ExtractRulesStep: LLM ask for chunk {} (attempt {}/{})",
                chunk.index,
                idx + 1,
                tries,
            )
            content = self._llm.ask(
                prompt=prompt_text,
                system_prompt=self._system_prompt,
                temperature=self._temperature,
                max_completion_tokens=self._max_completion_tokens,
                disable_thinking=self._disable_thinking,
            )
            json_content = extract_json_content(content)
            if self._is_empty_rules_response(json_content):
                logger.debug(
                    "ExtractRulesStep: chunk {} returned empty rules response",
                    chunk.index,
                )
                if json_content.strip() == "{}":
                    return empty_fallback
                try:
                    response = ExtractRulesResponse.model_validate_json(json_content)
                    return response
                except ValidationError:
                    logger.warning(
                        "ExtractRulesStep: empty-rules payload invalid for "
                        "chunk {}, using fallback",
                        chunk.index,
                    )
                    return ExtractRulesResponse(
                        explanation="Nie dodano reguł.",
                        rules=[],
                    )

            try:
                response = ExtractRulesResponse.model_validate_json(json_content)
                for rule in response.rules:
                    rule.chunk_index = chunk.index
                return response
            except ValidationError:
                logger.warning(
                    "ExtractRulesStep: response not in available schema for "
                    "chunk {}, try {}/{}",
                    chunk.index,
                    idx + 1,
                    tries,
                )

        logger.error(
            "ExtractRulesStep: all {} attempts failed for chunk {}",
            tries,
            chunk.index,
        )
        return failed_fallback

    def _chunk_prompt(self, chunk: DocumentChunk, rules: list[RuleSummary]) -> str:
        return build_extract_chunk_prompt(chunk, rules)

    def _rule_summary(self, rule: RuleSchema) -> RuleSummary:
        return {"name": rule.name, "description": rule.description}

    def _try_chunk(
        self,
        chunk: DocumentChunk,
        extracted_rules: list[RuleSummary] | None = None,
        tries: int = 3,
    ) -> list[RuleSchema]:
        response = self._extract_chunk_response_model(
            chunk,
            rules=[] if extracted_rules is None else extracted_rules,
            tries=tries,
        )
        if not response.rules:
            return []
        return response.rules

    def _is_empty_rules_response(self, content: str) -> bool:
        try:
            payload = json.loads(content)
        except json.JSONDecodeError:
            return False

        if payload == {}:
            return True
        if isinstance(payload, dict) and payload.get("rules") in ({}, []):
            return True
        return False


class VerifySourceFragmentsStep:
    def run(self, ctx: PipelineContext) -> PipelineContext:
        logger.info(
            "VerifySourceFragmentsStep: verifying {} rules against {} chunks",
            len(ctx.rules),
            len(ctx.chunks),
        )

        verified = []
        if not ctx.chunks or not ctx.rules:
            logger.warning(
                "VerifySourceFragmentsStep: missing chunks or rules, skipping"
            )
            return ctx

        skipped_out_of_range = 0
        skipped_lit_review = 0
        skipped_no_match = 0

        for rule in ctx.rules:
            if rule.chunk_index is None or rule.chunk_index >= len(ctx.chunks):
                skipped_out_of_range += 1
                logger.debug(
                    "VerifySourceFragmentsStep: skipping rule={!r}: "
                    "chunk index out of range (chunk_index={})",
                    rule.name,
                    rule.chunk_index,
                )
                continue

            if is_literature_review_attribution(rule.source_fragment):
                skipped_lit_review += 1
                logger.debug(
                    "VerifySourceFragmentsStep: skipping rule={!r}: "
                    "literature-review attribution "
                    "(chunk_index={}, source_fragment={!r})",
                    rule.name,
                    rule.chunk_index,
                    rule.source_fragment,
                )
                continue

            chunk = ctx.chunks[rule.chunk_index]
            if source_fragment_matches(rule.source_fragment, chunk.text):
                verified.append(rule)
            else:
                skipped_no_match += 1
                logger.debug(
                    "VerifySourceFragmentsStep: skipping rule={!r}: "
                    "source fragment not found in chunk "
                    "(chunk_index={}, source_fragment={!r})",
                    rule.name,
                    rule.chunk_index,
                    rule.source_fragment,
                )

        ctx.verified_rules = verified
        logger.info(
            "VerifySourceFragmentsStep: kept {}/{} rules "
            "(skipped: out_of_range={}, lit_review={}, no_match={})",
            len(verified),
            len(ctx.rules),
            skipped_out_of_range,
            skipped_lit_review,
            skipped_no_match,
        )
        return ctx


class DeduplicationStep:
    def __init__(
        self,
        embedding_client: SupportsEmbed,
        llm: SupportsLLMAsk,
        system_prompt: Path = Path("./prompts/extract_rules_similarity_check.txt"),
        similarity_threshold: float = 0.9,
        similarity_hard_threshold: float = 0.95,
        temperature: float = 0.0,
        max_completion_tokens: int = 1024,
        disable_thinking: bool = False,
    ) -> None:
        self._llm = llm
        self._embedding_client = embedding_client
        self._similarity_threshold = similarity_threshold
        self._similarity_hard_threshold = similarity_hard_threshold
        self._system_prompts = system_prompt.read_text()
        self._temperature = temperature
        self._max_completion_tokens = max_completion_tokens
        self._disable_thinking = disable_thinking

    def run(self, ctx: PipelineContext) -> PipelineContext:
        rules = merge_rules_by_canonical_name(ctx.verified_rules)
        logger.info(
            "DeduplicationStep: deduplicating {} verified rules after name merge "
            "(source_rules={}, soft_threshold={}, hard_threshold={})",
            len(rules),
            len(ctx.verified_rules),
            self._similarity_threshold,
            self._similarity_hard_threshold,
        )

        if not rules:
            logger.warning("DeduplicationStep: no rules to deduplicate, skipping")
            return ctx

        rule_texts = build_rule_texts(rules)
        embeddings = self._embed_rules(rule_texts)
        logger.debug(
            "DeduplicationStep: embedded {} rules, shape={}",
            len(rule_texts),
            embeddings.shape,
        )
        similar_pairs = self._find_similar_pairs(embeddings)
        candidate_count = sum(len(pairs) for pairs in similar_pairs)
        logger.info(
            "DeduplicationStep: found {} similarity candidate edges (threshold={})",
            candidate_count,
            self._similarity_threshold,
        )
        ctx.deduplicated_rules = self._deduplicate_rules(
            rules,
            similar_pairs,
        )
        logger.info(
            "DeduplicationStep: reduced rules from {} to {}",
            len(rules),
            len(ctx.deduplicated_rules),
        )

        return ctx

    def _embed_rules(self, rule_texts: list[str]) -> np.ndarray:
        embeddings = self._embedding_client.embed(rule_texts)
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        return embeddings

    def _find_similar_pairs(
        self,
        embeddings: np.ndarray,
    ) -> list[list[SimilarRulePair]]:
        similarity = embeddings @ embeddings.T
        np.fill_diagonal(similarity, -1.0)
        similar_pairs: list[list[SimilarRulePair]] = []
        for i in range(len(embeddings)):
            ids = np.where(similarity[i] >= self._similarity_threshold)[0]
            ids = ids[np.argsort(similarity[i, ids])[::-1]]
            similar_pairs.append(
                [{"idx": int(j), "score": float(similarity[i, j])} for j in ids]
            )
        return similar_pairs

    def _deduplicate_rules(
        self,
        rules: list[RuleSchema],
        similar_pairs: list[list[SimilarRulePair]],
    ) -> list[RuleSchema]:
        banned_rules_ids = set()
        hard_dupes = 0
        llm_dupes = 0
        llm_kept = 0

        for idx, (rule, pairs) in enumerate(zip(rules, similar_pairs, strict=True)):
            if idx in banned_rules_ids:
                continue

            for pair in pairs:
                pair_idx = pair["idx"]
                if pair_idx <= idx or pair_idx in banned_rules_ids:
                    continue

                other_rule = rules[pair_idx]
                score = pair["score"]
                if score >= self._similarity_hard_threshold:
                    banned_rules_ids.add(pair_idx)
                    hard_dupes += 1
                    logger.debug(
                        "DeduplicationStep: hard-threshold duplicate "
                        "{!r} ≈ {!r} (score={:.4f})",
                        rule.name,
                        other_rule.name,
                        score,
                    )
                    continue

                if self._llm_confirms_duplicate(rule, other_rule):
                    banned_rules_ids.add(pair_idx)
                    llm_dupes += 1
                    logger.debug(
                        "DeduplicationStep: LLM confirmed duplicate "
                        "{!r} ≈ {!r} (score={:.4f})",
                        rule.name,
                        other_rule.name,
                        score,
                    )
                else:
                    llm_kept += 1
                    logger.debug(
                        "DeduplicationStep: LLM kept distinct "
                        "{!r} vs {!r} (score={:.4f})",
                        rule.name,
                        other_rule.name,
                        score,
                    )

        logger.info(
            "DeduplicationStep: banned {} rules "
            "(hard_threshold={}, llm_confirmed={}, llm_kept_distinct={})",
            len(banned_rules_ids),
            hard_dupes,
            llm_dupes,
            llm_kept,
        )
        return [rule for idx, rule in enumerate(rules) if idx not in banned_rules_ids]

    def _llm_confirms_duplicate(
        self, rule: RuleSchema, other_rule: RuleSchema, tries: int = 3
    ) -> bool:
        prompt = (
            f"Rule 1: {rule.model_dump_json()}\nRule 2: {other_rule.model_dump_json()}"
        )

        for attempt in range(tries):
            logger.debug(
                "DeduplicationStep: LLM similarity check {!r} vs {!r} (attempt {}/{})",
                rule.name,
                other_rule.name,
                attempt + 1,
                tries,
            )
            try:
                content = self._llm.ask(
                    prompt=prompt,
                    system_prompt=self._system_prompts,
                    temperature=self._temperature,
                    max_completion_tokens=self._max_completion_tokens,
                    disable_thinking=self._disable_thinking,
                )
            except CompletionError as error:
                logger.warning(
                    "DeduplicationStep: LLM similarity check failed "
                    "on attempt {}/{}: {}",
                    attempt + 1,
                    tries,
                    error,
                )
                continue

            json_content = extract_json_content(content)

            try:
                result = RuleSimilarityChecker.model_validate_json(json_content)
                return result.result
            except ValidationError:
                logger.warning(
                    "DeduplicationStep: failed to validate similarity JSON "
                    "on attempt {}/{}: {}",
                    attempt + 1,
                    tries,
                    json_content,
                )

        logger.warning(
            "DeduplicationStep: all {} similarity checks failed for "
            "{!r} vs {!r}, treating as distinct",
            tries,
            rule.name,
            other_rule.name,
        )
        return False


class HumanApprovalStep:
    def run(self, ctx: PipelineContext) -> PipelineContext:
        logger.info(
            "HumanApprovalStep: pausing pipeline for approval ({} deduplicated rules)",
            len(ctx.deduplicated_rules),
        )
        ctx.status = "waiting"

        return ctx


class Pipeline:
    def __init__(self, steps: list[PipelineStep]) -> None:
        self._steps = steps

    def run(self, ctx: PipelineContext) -> PipelineContext:
        logger.info(
            "Pipeline: starting with {} steps for file {}",
            len(self._steps),
            ctx.raw_file,
        )
        start = perf_counter()

        for step in self._steps:
            step_name = type(step).__name__
            logger.info("Pipeline: running step {}", step_name)

            if ctx.status in ["failed", "waiting"]:
                logger.warning(
                    "Pipeline: status is {}, stopping before {}",
                    ctx.status,
                    step_name,
                )
                break
            step_start = perf_counter()
            ctx = step.run(ctx)
            logger.info(
                "Pipeline: step {} finished in {:.2f}s (status={})",
                step_name,
                perf_counter() - step_start,
                ctx.status,
            )

        end = perf_counter()
        logger.info(
            "Pipeline: finished in {:.2f}s (status={}, "
            "rules={}, verified={}, deduplicated={}, errors={})",
            end - start,
            ctx.status,
            len(ctx.rules),
            len(ctx.verified_rules),
            len(ctx.deduplicated_rules),
            len(ctx.errors),
        )

        return ctx


if __name__ == "__main__":
    from argparse import ArgumentParser

    from adhd_screener.clients import LLMClient
    from adhd_screener.config import Config

    parser = ArgumentParser()

    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = Config()

    ctx = PipelineContext(raw_file=args.path)

    document_loader = DocumentLoader(
        save_path=config.document_loader.save_path,
        save_raw_path=config.document_loader.raw_path,
    )
    chunker = DocumentChunker(
        max_chars=config.document_chunker.chunk_size,
        overlap_sentences=config.document_chunker.chunk_overlap,
    )
    llm = LLMClient(
        url=config.open_ai.url,
        api_key=config.open_ai.api_key.get_secret_value(),
        model=config.open_ai.model,
        max_completion_tokens=8192,
    )
    embedding_client = EmbeddingsClient(model_name=config.embedding.model)

    load_file_step = LoadFileStep(document_loader=document_loader)
    chunk_step = SplitToChunksStep(chunker=chunker)
    extract_step = ExtractRulesStep(
        llm=llm,
        temperature=config.extract_rules_step.temperature,
        disable_thinking=config.extract_rules_step.disable_thinking,
        max_completion_tokens=config.extract_rules_step.max_completions,
    )
    verify_step = VerifySourceFragmentsStep()
    deduplicate_step = DeduplicationStep(
        llm=llm,
        embedding_client=embedding_client,
        similarity_hard_threshold=0.95,
        similarity_threshold=0.8,
        temperature=0.0,
        disable_thinking=config.extract_rules_step.disable_thinking,
    )

    pipeline = Pipeline(
        steps=[
            load_file_step,
            chunk_step,
            extract_step,
            verify_step,
            deduplicate_step,
        ],
    )
    ctx = pipeline.run(ctx)

    if args.output:
        with open(args.output, "w") as f:
            for rule in ctx.deduplicated_rules:
                f.write(rule.model_dump_json() + "\n")
    for rule in ctx.deduplicated_rules:
        logger.info("Result: {}", rule.model_dump_json())
