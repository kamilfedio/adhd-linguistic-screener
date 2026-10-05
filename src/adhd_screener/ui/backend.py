from dataclasses import dataclass
from pathlib import Path

from adhd_screener.clients import EmbeddingsClient, LLMClient
from adhd_screener.config import Config
from adhd_screener.pipelines.extract import (
    DeduplicationStep,
    ExtractRulesStep,
    LoadFileStep,
    Pipeline,
    PipelineContext,
    SplitToChunksStep,
    VerifySourceFragmentsStep,
)
from adhd_screener.services import DocumentChunker, DocumentLoader
from adhd_screener.ui.assistant import MAX_COMPLETION_TOKENS, RuleAssistant
from adhd_screener.ui.rules import StudioRule


@dataclass(frozen=True)
class ExtractionResult:
    rules: list[StudioRule]
    error: str | None = None


class Backend:
    def __init__(self, config: Config | None = None) -> None:
        config = config or Config()
        llm = LLMClient(
            url=config.open_ai.url,
            api_key=config.open_ai.api_key.get_secret_value(),
            model=config.open_ai.model,
            max_completion_tokens=8192,
        )
        step_cfg = config.extract_rules_step
        self.assistant = RuleAssistant(
            llm,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            disable_thinking=step_cfg.disable_thinking,
        )
        self._pipeline = Pipeline(
            steps=[
                LoadFileStep(
                    DocumentLoader(
                        save_path=config.document_loader.save_path,
                        save_raw_path=config.document_loader.raw_path,
                    )
                ),
                SplitToChunksStep(
                    DocumentChunker(
                        max_chars=config.document_chunker.chunk_size,
                        overlap_sentences=config.document_chunker.chunk_overlap,
                    )
                ),
                ExtractRulesStep(
                    llm=llm,
                    temperature=step_cfg.temperature,
                    disable_thinking=step_cfg.disable_thinking,
                    max_completion_tokens=step_cfg.max_completions,
                ),
                VerifySourceFragmentsStep(),
                DeduplicationStep(
                    llm=llm,
                    embedding_client=EmbeddingsClient(
                        model_name=config.embedding.model
                    ),
                    similarity_hard_threshold=0.95,
                    similarity_threshold=0.8,
                    disable_thinking=step_cfg.disable_thinking,
                ),
            ]
        )

    def extract(self, path: Path) -> ExtractionResult:
        ctx = self._pipeline.run(PipelineContext(raw_file=path))
        if ctx.status == "failed":
            reason = "; ".join(str(e) for e in ctx.errors) or "nieznany błąd"
            return ExtractionResult([], error=reason)
        return ExtractionResult(
            [StudioRule.from_schema(rule) for rule in ctx.deduplicated_rules]
        )
