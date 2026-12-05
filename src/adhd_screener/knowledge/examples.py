from collections.abc import Sequence

from adhd_screener.contracts import Example, ExampleSnippet, Filter, Flashcard
from adhd_screener.contracts.retrieval import JUDGE_EXAMPLES, FieldType

from .ports import ExampleRepo
from .retrieval import Retriever

FIELDS: dict[str, FieldType] = {
    "label": str,
    "metric_key": str,
    "card_id": str,
    "card_version": int,
}


class ExampleIndex:
    def __init__(self, retriever: Retriever, repo: ExampleRepo) -> None:
        self.retriever = retriever
        self._repo = repo

    def index(self, example: Example) -> None:
        self.retriever.ensure(JUDGE_EXAMPLES, FIELDS)
        self.retriever.index(
            JUDGE_EXAMPLES,
            {example.id: example.text},
            {
                example.id: {
                    "label": example.label,
                    "metric_key": example.metric_key or "",
                    "card_id": example.card_id or "",
                    "card_version": example.card_version or 0,
                }
            },
        )

    def forget(self, ids: Sequence[str]) -> None:
        self.retriever.forget(JUDGE_EXAMPLES, ids)

    def snippets(
        self,
        text: str,
        *,
        metric_key: str | None = None,
        card: Flashcard | None = None,
        k: int = 3,
    ) -> list[ExampleSnippet]:
        where = Filter(
            equals={"card_id": card.id} if card else {"metric_key": metric_key or ""}
        )
        hits = self.retriever.search(JUDGE_EXAMPLES, text, k * 3, where)
        found = []
        for h in hits:
            try:
                e = self._repo.get(h.ref_id)
            except KeyError:
                continue
            if e.status != "accepted":
                continue
            if card is not None and e.card_version != card.version:
                continue
            found.append(e)
        return [
            ExampleSnippet.model_validate(
                e.model_dump(exclude={"status", "schema_version"})
            )
            for e in found
        ][:k]
