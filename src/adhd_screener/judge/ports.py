from typing import Protocol

from adhd_screener.contracts import ExampleSnippet, Flashcard


class ExampleSource(Protocol):
    def snippets(
        self,
        text: str,
        *,
        metric_key: str | None = None,
        card: Flashcard | None = None,
        k: int = 3,
    ) -> list[ExampleSnippet]: ...


class CardSource(Protocol):
    """Accepted cards nearest to a text (the knowledge `CardIndex`)."""

    def search(self, query: str, k: int = 5) -> list[tuple[Flashcard, float]]: ...
