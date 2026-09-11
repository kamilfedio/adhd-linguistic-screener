import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Literal, Protocol, TypedDict

import numpy as np
from loguru import logger
from pydantic import BaseModel, ValidationError

from adhd_screener.clients import EmbeddingsClient, LLMClient
from adhd_screener.schemas import ExtractRulesResponse, RuleSchema
from adhd_screener.services import DocumentChunk, DocumentChunker, DocumentLoader

JSON_MARKDOWN_RE = re.compile(r"^\s*```(?:json)?\s*(?P<json>.*?)\s*```\s*$", re.DOTALL)


class RuleSimilarityChecker(BaseModel):
    result: bool


class SimilarRulePair(TypedDict):
    idx: int
    score: float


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
            return ctx

        try:
            logger.debug("Loading file: {}", ctx.raw_file)
            content = self._document_loader.load(ctx.raw_file)
            ctx.cleaned_file_content = content
        except Exception as e:
            ctx.errors.append(e)
            ctx.status = "failed"
        return ctx


class SplitToChunksStep:
    def __init__(self, chunker: DocumentChunker) -> None:
        self._chunker = chunker

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if len(ctx.chunks) > 0:
            return ctx

        if ctx.cleaned_file_content is None:
            return ctx

        ctx.chunks = self._chunker.chunk(ctx.cleaned_file_content)
        return ctx


class ExtractRulesStep:
    def __init__(
        self,
        llm: LLMClient,
        system_prompt_path: Path = Path("./prompts/extract_rules.txt"),
        temperature: float = 0.1,
        max_completion_tokens: int = 4096,
        disable_thinking: bool = True,
    ) -> None:
        self._llm = llm

        self._system_prompt: str = system_prompt_path.read_text()
        self._temperature = temperature
        self._max_completion_tokens = max_completion_tokens
        self._disable_thinking = disable_thinking

    def run(self, ctx: PipelineContext) -> PipelineContext:
        if len(ctx.rules) > 0:
            return ctx

        if len(ctx.chunks) == 0:
            return ctx

        rules: list[RuleSchema] = []

        for chunk in ctx.chunks:
            rules.extend(self._try_chunk(chunk))

        ctx.rules = rules
        return ctx

    def _try_chunk(self, chunk: DocumentChunk, tries: int = 3) -> list[RuleSchema]:
        idx = 0
        while idx < tries:
            content = self._llm.ask(
                prompt=chunk.text,
                system_prompt=self._system_prompt,
                temperature=self._temperature,
                max_completion_tokens=self._max_completion_tokens,
                disable_thinking=self._disable_thinking,
            )
            json_content = extract_json_content(content)
            if self._is_empty_rules_response(json_content):
                return []

            try:
                response = ExtractRulesResponse.model_validate_json(json_content)
                for rule in response.rules:
                    rule.chunk_index = chunk.index

                return response.rules
            except ValidationError:
                logger.warning("response not in available schema, try: {}", idx)
                idx += 1
        return []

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
        logger.info("verifying source fragments")

        verified = []
        if not ctx.chunks or not ctx.rules:
            return ctx

        for rule in ctx.rules:
            if rule.chunk_index is None or rule.chunk_index >= len(ctx.chunks):
                logger.debug("skipping rule: chunk index out of range")
                continue

            chunk = ctx.chunks[rule.chunk_index]
            if source_fragment_matches(rule.source_fragment, chunk.text):
                verified.append(rule)
            else:
                logger.debug(
                    "skipping rule: source fragment not found in chunk: "
                    "rule={}, chunk_index={}, source_fragment={}",
                    rule.name,
                    rule.chunk_index,
                    rule.source_fragment,
                )

        ctx.verified_rules = verified
        return ctx


class DeduplicationStep:
    def __init__(
        self,
        embedding_client: EmbeddingsClient,
        llm: LLMClient,
        system_prompt: Path = Path("./prompts/extract_rules_similarity_check.txt"),
        similarity_threshold: float = 0.9,
        similarity_hard_threshold: float = 0.95,
        temperature: float = 0.0,
        max_completion_tokens: int = 400,
        disable_thinking: bool = True,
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
        logger.info("deduplicating rules")

        if not ctx.verified_rules:
            return ctx

        rule_texts = self._build_rule_texts(ctx.verified_rules)
        embeddings = self._embed_rules(rule_texts)
        similar_pairs = self._find_similar_pairs(embeddings)
        ctx.deduplicated_rules = self._deduplicate_rules(
            ctx.verified_rules,
            similar_pairs,
        )

        return ctx

    def _build_rule_texts(self, rules: list[RuleSchema]) -> list[str]:
        return [
            f"{rule.name.strip().casefold()}: {rule.description.strip().casefold()}"
            for rule in rules
        ]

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

        for idx, (rule, pairs) in enumerate(zip(rules, similar_pairs, strict=True)):
            if idx in banned_rules_ids:
                continue

            for pair in pairs:
                pair_idx = pair["idx"]
                if pair_idx <= idx or pair_idx in banned_rules_ids:
                    continue

                other_rule = rules[pair_idx]
                if self._is_duplicate(rule, other_rule, pair["score"]):
                    banned_rules_ids.add(pair_idx)

        return [rule for idx, rule in enumerate(rules) if idx not in banned_rules_ids]

    def _is_duplicate(
        self,
        rule: RuleSchema,
        other_rule: RuleSchema,
        score: float,
    ) -> bool:
        if score >= self._similarity_hard_threshold:
            return True
        return self._llm_confirms_duplicate(rule, other_rule)

    def _llm_confirms_duplicate(self, rule: RuleSchema, other_rule: RuleSchema) -> bool:
        prompt = (
            f"Rule 1: {rule.model_dump_json()}\nRule 2: {other_rule.model_dump_json()}"
        )

        for attempt in range(3):
            content = self._llm.ask(
                prompt=prompt,
                system_prompt=self._system_prompts,
                temperature=self._temperature,
                max_completion_tokens=self._max_completion_tokens,
                disable_thinking=self._disable_thinking,
            )

            json_content = extract_json_content(content)

            try:
                result = RuleSimilarityChecker.model_validate_json(json_content)
                return result.result
            except ValidationError:
                logger.warning(
                    "failed to validate json content on attempt {}: {}",
                    attempt,
                    json_content,
                )

        return False


class HumanApprovalStep:
    def run(self, ctx: PipelineContext) -> PipelineContext:
        ctx.status = "waiting"

        return ctx


class Pipeline:
    def __init__(self, steps: list[PipelineStep]) -> None:
        self._steps = steps

    def run(self, ctx: PipelineContext) -> PipelineContext:
        logger.info("Running pipeline")
        start = perf_counter()

        for step in self._steps:
            logger.debug("Running step: {}", step)

            if ctx.status in ["failed", "waiting"]:
                logger.warning("Pipeline status is {}, stopping", ctx.status)
                break
            ctx = step.run(ctx)

        end = perf_counter()
        logger.info("Pipeline completed in {} seconds", end - start)

        return ctx


def extract_json_content(content: str) -> str:
    match = JSON_MARKDOWN_RE.match(content)
    if match is None:
        return content.strip()
    return match.group("json").strip()


def normalize_fragment_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", normalized).strip()


def normalize_fragment_match_text(text: str) -> str:
    normalized = normalize_fragment_text(text).casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized)
    return normalize_fragment_text(normalized)


def source_fragment_matches(source_fragment: str, chunk_text: str) -> bool:
    source = normalize_fragment_text(source_fragment)
    chunk = normalize_fragment_text(chunk_text)
    if source in chunk:
        return True

    source_for_matching = normalize_fragment_match_text(source_fragment)
    chunk_for_matching = normalize_fragment_match_text(chunk_text)
    return source_for_matching in chunk_for_matching


if __name__ == "__main__":
    from argparse import ArgumentParser

    from adhd_screener.config import Config

    parser = ArgumentParser()

    parser.add_argument("--path", type=Path, required=True)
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

    load_file_step = LoadFileStep(document_loader=document_loader)
    chunk_step = SplitToChunksStep(chunker=chunker)
    extract_step = ExtractRulesStep(
        llm=llm,
        temperature=config.extract_rules_step.temperature,
        disable_thinking=config.extract_rules_step.disable_thinking,
        max_completion_tokens=config.extract_rules_step.max_completions,
    )
    verify_step = VerifySourceFragmentsStep()

    pipeline = Pipeline(
        steps=[load_file_step, chunk_step, extract_step, verify_step],
    )
    ctx = pipeline.run(ctx)

    result_rules = ctx.deduplicated_rules or ctx.verified_rules
    for rule in result_rules:
        logger.info("Result: {}", rule.model_dump_json())
