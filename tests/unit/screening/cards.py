"""Contract cards for screening tests."""

from adhd_screener.contracts import Direction, Flashcard, Population, Provenance

PROVENANCE = Provenance(extractor="test", model="none", prompt_hash="none")


def contract_card(
    metric_id: str,
    direction: Direction,
    population: Population = "adult",
    *,
    card_id: str | None = None,
    version: int = 1,
) -> Flashcard:
    return Flashcard(
        id=card_id or f"{metric_id}-{direction}-{population}",
        version=version,
        feature="f",
        measure=f"miara ({metric_id})",
        direction=direction,
        population=population,
        description="d",
        quotes=("cytat",),
        metric_id=metric_id,
        provenance=PROVENANCE,
    )
