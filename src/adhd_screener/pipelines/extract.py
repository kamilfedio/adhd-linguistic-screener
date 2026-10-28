import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from pydantic import ValidationError

from adhd_screener.analysis import example_decision, match_metric
from adhd_screener.clients.llm import CompletionError
from adhd_screener.schemas import FlashcardSchema, Metric, Statement
from adhd_screener.services import DocumentChunk, DocumentChunker, DocumentLoader

from .utils import (
    SupportsLLMAsk,
    SupportsLoad,
    describe,
    extract_json_content,
    is_hedged,
    is_literature_review_attribution,
    is_own_result,
    is_review,
    load_prompt,
    majority,
    merge_glossary,
    quote_position,
    section_zones,
    zone_at,
)

DIRECTIONS: dict[str, Literal["more", "less"]] = {
    "increased": "more",
    "decreased": "less",
}
SCOPES = ("total_symptoms", "clinical_group")


@dataclass
class ExtractionContext:
    """Results of every stage, kept for debugging."""

    text: str = ""
    chunks: list[DocumentChunk] = field(default_factory=list)
    glossary: dict[str, Metric] = field(default_factory=dict)
    statements: list[Statement] = field(default_factory=list)
    candidates: list[Statement] = field(default_factory=list)
    flashcards: list[FlashcardSchema] = field(default_factory=list)


class FlashcardPipeline:
    def __init__(
        self,
        llm: SupportsLLMAsk,
        loader: SupportsLoad,
        chunker: DocumentChunker,
        disable_thinking: bool = False,
    ) -> None:
        self._llm = llm
        self._loader = loader
        self._chunker = chunker
        self._disable_thinking = disable_thinking
        self._prompts = {
            name: load_prompt(f"flashcards_{name}")
            for name in ("glossary", "label", "dedup")
        }

    def run(self, path: Path) -> ExtractionContext:
        ctx = ExtractionContext(text=self._loader.load(path))
        ctx.chunks = self._chunker.chunk(ctx.text)
        logger.info("Pipeline: {} -> {} chunks", path.name, len(ctx.chunks))

        ctx.glossary = self._glossary(ctx.chunks)
        logger.info("Pipeline: glossary {}", sorted(ctx.glossary))

        ctx.statements = self._label(ctx.text, ctx.chunks, ctx.glossary)
        logger.info("Pipeline: {} labelled statements", len(ctx.statements))

        ctx.candidates = self._filter(ctx.text, ctx.statements)
        logger.info("Pipeline: {} candidate results", len(ctx.candidates))

        cards = self._resolve(ctx.candidates, ctx.glossary)
        logger.info("Pipeline: {} flashcards", len(cards))

        ctx.flashcards = self._deduplicate(cards)
        logger.info("Pipeline: {} flashcards after deduplication", len(ctx.flashcards))

        for card in ctx.flashcards:
            aliases = ctx.glossary[card.metric_id].aliases
            match = match_metric(card.metric_id, aliases)
            card.metric_key = match[0] if match else ""
            card.example_decision = example_decision(card.metric_id, aliases)
        logger.info(
            "Pipeline: example decisions {}",
            dict(Counter(c.example_decision for c in ctx.flashcards)),
        )
        return ctx

    def _ask_json(
        self, system_prompt: str, prompt: str, tries: int = 2
    ) -> dict[str, Any]:
        for attempt in range(tries):
            try:
                content = self._llm.ask(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=0.0,
                    max_completion_tokens=8192,
                    disable_thinking=self._disable_thinking,
                )
                payload = json.loads(extract_json_content(content))
            except (CompletionError, json.JSONDecodeError) as error:
                logger.warning(
                    "Ask JSON: attempt {}/{} failed: {}",
                    attempt + 1,
                    tries,
                    error,
                )
                continue
            if isinstance(payload, dict):
                return payload
            logger.warning(
                "Ask JSON: attempt {}/{} returned non-object: {!r}",
                attempt + 1,
                tries,
                payload,
            )
        return {}

    def _glossary(self, chunks: list[DocumentChunk]) -> dict[str, Metric]:
        glossary: dict[str, Metric] = {}
        alias_to_id: dict[str, str] = {}
        for chunk in chunks:
            known = "\n".join(
                f"- {m.id}: {', '.join(m.aliases)}" for m in glossary.values()
            )
            payload = self._ask_json(
                self._prompts["glossary"],
                f"Known measures:\n{known or '(none)'}\n\nFragment:\n'{chunk.text}'",
            )
            metrics: list[Metric] = []
            for item in payload.get("metrics", []):
                try:
                    metrics.append(Metric.model_validate(item))
                except ValidationError:
                    logger.warning("Glossary: skipping invalid metric {!r}", item)
            logger.debug(
                "Glossary: chunk {} -> {}", chunk.index, [m.id for m in metrics]
            )
            merge_glossary(glossary, alias_to_id, metrics)
        return glossary

    def _label(
        self, text: str, chunks: list[DocumentChunk], glossary: dict[str, Metric]
    ) -> list[Statement]:
        zones = section_zones(text)
        measures = "\n".join(
            f"- {m.id}: {', '.join(m.aliases)}" for m in glossary.values()
        )
        statements: list[Statement] = []
        for chunk in chunks:
            payload = self._ask_json(
                self._prompts["label"],
                f"MEASURES:\n{measures}\n\nFragment:\n'{chunk.text}'",
            )
            items = payload.get("statements", [])
            logger.debug("Label: chunk {} -> {} statements", chunk.index, len(items))
            for item in items:
                try:
                    statement = Statement.model_validate(item)
                except ValidationError:
                    logger.warning("Label: skipping invalid statement {!r}", item)
                    continue
                position = quote_position(statement.quote, chunk.text)
                statement.chunk_index = chunk.index
                statement.quote_ok = position is not None
                statement.zone = zone_at(zones, chunk.start_char + (position or 0))
                statements.append(statement)
        return statements

    def _filter(self, text: str, statements: list[Statement]) -> list[Statement]:
        if is_review(text):
            logger.info("Filter: article is a review, no own results")
            return []

        populations = [
            "adult" if s.population.startswith("adult") else "kids"
            for s in statements
            if s.statement_type == "result"
        ]
        study_population = majority(populations) if populations else "adult"

        seen: set[tuple[str, str]] = set()
        candidates: list[Statement] = []
        for s in statements:
            key = (s.metric_id, " ".join(s.quote.casefold().split()))
            if key in seen:  # chunk overlap repeats sentences
                continue
            seen.add(key)
            if (
                s.statement_type == "result"
                and s.effect in DIRECTIONS
                and s.scope in SCOPES
                and s.quote_ok
                and is_own_result(s)
                and not is_literature_review_attribution(s.quote)
                and not is_hedged(s.quote)
            ):
                candidates.append(s.model_copy(update={"population": study_population}))
        return candidates

    def _resolve(
        self, candidates: list[Statement], glossary: dict[str, Metric]
    ) -> list[FlashcardSchema]:
        groups: dict[tuple[str, str], list[Statement]] = {}
        for s in candidates:
            if s.metric_id in glossary:
                groups.setdefault((s.metric_id, s.population), []).append(s)
            else:
                logger.debug("Resolve: unknown metric {!r}", s.metric_as_written)

        cards: list[FlashcardSchema] = []
        for (metric_id, population), items in groups.items():
            effect = majority([s.effect for s in items])
            attention_required = any(s.effect != effect for s in items)
            items = [s for s in items if s.effect == effect]
            metric = glossary[metric_id]
            direction = DIRECTIONS[effect]
            scope = majority([s.scope for s in items])
            cards.append(
                FlashcardSchema(
                    feature=metric.phenomenon_pl,
                    measure=f"{metric.name_pl} ({metric_id})",
                    direction=direction,
                    population=population,
                    scope=scope,
                    attention_required=attention_required,
                    description=describe(metric, scope, direction),
                    source_fragment=items[0].quote,
                    quotes=[s.quote for s in items],
                    chunk_ids=sorted({s.chunk_index for s in items}),
                    metric_id=metric_id,
                )
            )
        return cards

    def _deduplicate(self, cards: list[FlashcardSchema]) -> list[FlashcardSchema]:
        buckets: dict[tuple[str, str], list[int]] = {}
        for i, card in enumerate(cards):
            buckets.setdefault((card.direction, card.population), []).append(i)

        dropped: set[int] = set()
        for idxs in buckets.values():
            if len(idxs) < 2:
                continue
            listing = [
                {
                    "id": n,
                    "measure": cards[i].measure,
                    "description": cards[i].description,
                }
                for n, i in enumerate(idxs)
            ]
            payload = self._ask_json(
                self._prompts["dedup"],
                json.dumps(listing, ensure_ascii=False, indent=1),
            )
            for group in payload.get("groups", []):
                if not isinstance(group, list):
                    continue
                indices = [
                    n
                    for n in group
                    if isinstance(n, int)
                    and not isinstance(n, bool)
                    and 0 <= n < len(idxs)
                ]
                members = [idxs[n] for n in sorted(set(indices))]
                members = [i for i in members if i not in dropped]
                if len(members) < 2:
                    continue
                keep, *others = members
                for other in others:
                    logger.debug(
                        "Dedup: {!r} dropped as duplicate of {!r}",
                        cards[other].measure,
                        cards[keep].measure,
                    )
                    dropped.add(other)
        return [card for i, card in enumerate(cards) if i not in dropped]


if __name__ == "__main__":
    from argparse import ArgumentParser

    from adhd_screener.clients import LLMClient
    from adhd_screener.config import Config

    parser = ArgumentParser()
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = Config()
    pipeline = FlashcardPipeline(
        llm=LLMClient(
            url=config.open_ai.url,
            api_key=config.open_ai.api_key.get_secret_value(),
            model=config.open_ai.model,
        ),
        loader=DocumentLoader(
            save_path=config.document_loader.save_path,
            save_raw_path=config.document_loader.raw_path,
        ),
        chunker=DocumentChunker(
            max_chars=config.document_chunker.chunk_size,
            overlap_sentences=config.document_chunker.chunk_overlap,
        ),
        disable_thinking=config.extract_rules_step.disable_thinking,
    )
    flashcards = pipeline.run(args.path).flashcards
    lines = [card.model_dump_json() for card in flashcards]
    if args.output:
        args.output.write_text("\n".join(lines) + "\n")
    for line in lines:
        logger.info("Flashcard: {}", line)
