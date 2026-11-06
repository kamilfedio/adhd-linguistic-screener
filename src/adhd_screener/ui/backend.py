from dataclasses import dataclass
from pathlib import Path

from adhd_screener.clients import LLMClient
from adhd_screener.config import Config
from adhd_screener.pipelines import FlashcardPipeline
from adhd_screener.ui.assistant import MAX_COMPLETION_TOKENS, FlashcardAssistant
from adhd_screener.ui.flashcards import Flashcard


@dataclass(frozen=True)
class ExtractionResult:
    flashcards: list[Flashcard]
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
        self.assistant = FlashcardAssistant(
            llm,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
            disable_thinking=config.extract_rules_step.disable_thinking,
        )
        self._pipeline = FlashcardPipeline.from_config(config, llm)

    def extract(self, path: Path) -> ExtractionResult:
        ctx = self._pipeline.run(path)
        return ExtractionResult([Flashcard.from_schema(c) for c in ctx.flashcards])
