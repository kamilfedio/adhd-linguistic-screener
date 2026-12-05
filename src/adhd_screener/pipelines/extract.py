import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from loguru import logger
from pydantic import ValidationError

from adhd_screener.llm import (
    LLM,
    extract_json_content,
    load_prompt,
    quote_span,
)
from adhd_screener.schemas import FlashcardSchema, Metric, Statement
from adhd_screener.services import DocumentChunk, DocumentChunker

from .utils import (
    SupportsLoad,
    describe,
    is_hedged,
    is_literature_review_attribution,
    is_own_result,
    is_review,
    majority,
    merge_glossary,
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
    text: str = ""
    chunks: list[DocumentChunk] = field(default_factory=list)
    glossary: dict[str, Metric] = field(default_factory=dict)
    statements: list[Statement] = field(default_factory=list)
    candidates: list[Statement] = field(default_factory=list)
    flashcards: list[FlashcardSchema] = field(default_factory=list)


class FlashcardPipeline:
    def __init__(
        self,
        llm: LLM,
        loader: SupportsLoad | None,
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
        if self._loader is None:
            raise ValueError("FlashcardPipeline.run needs a loader; use run_text")
        logger.info("Pipeline: loading {}", path.name)
        return self.run_text(self._loader.load(path))

    def run_text(self, text: str) -> ExtractionContext:
        ctx = ExtractionContext(text=text)
        ctx.chunks = self._chunker.chunk(ctx.text)
        logger.info("Pipeline: {} chunks", len(ctx.chunks))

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
        return ctx

    def _ask_json(self, system_prompt: str, prompt: str) -> dict[str, Any]:
        content = self._llm.ask(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=0.0,
            max_completion_tokens=8192,
            disable_thinking=self._disable_thinking,
        )
        payload = json.loads(extract_json_content(content))
        if payload == []:  # a small model answers `[]` for "nothing in this chunk"
            return {}
        if not isinstance(payload, dict):
            raise ValueError("the model reply is not a JSON object")
        return cast(dict[str, Any], payload)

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
                    logger.warning("Glossary: skipping an invalid metric")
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
                    logger.warning("Label: skipping an invalid statement")
                    continue
                span = quote_span(statement.quote, chunk.text)
                if span is not None:  # keep the document's own words
                    statement.quote = chunk.text[slice(*span)]
                statement.quote_ok = span is not None
                statement.zone = zone_at(
                    zones, chunk.start_char + (span[0] if span else 0)
                )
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
            if key in seen:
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
                    description=describe(metric, scope, direction),
                    quotes=[s.quote for s in items],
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


if __name__ == "__main__":  # `pipelines` sits below `app`, so it cannot run the CLI
    raise SystemExit("use: python -m adhd_screener.app.extract_cli --path <article>")
