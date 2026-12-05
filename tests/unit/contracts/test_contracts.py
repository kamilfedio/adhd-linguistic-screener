from datetime import UTC, datetime

import pytest
from pydantic import BaseModel, ValidationError

from adhd_screener.contracts import (
    CardEvent,
    CardSource,
    Document,
    DocumentInfo,
    Example,
    ExampleSnippet,
    Flashcard,
    Hit,
    Job,
    NormVersion,
    Provenance,
    Transcript,
    Turn,
)

pytestmark = pytest.mark.unit

PROVENANCE = Provenance(extractor="labeling/1", model="gpt-4o-mini", prompt_hash="ab")
CARD = Flashcard(
    id="c1",
    source_doc_ids=("d1",),
    feature="powtarzanie słów",
    measure="pętle jednego węzła (L1)",
    direction="more",
    population="adult",
    description="Mierzono pętle.",
    quotes=("ADHD symptomatology was positively correlated with L1.",),
    metric_id="L1",
    provenance=PROVENANCE,
)

SAMPLES: list[BaseModel] = [
    Document(id="d1", title="coelho", source="coelho.md", text="Tekst — ą ę."),
    CARD,
    Example(id="e1", card_id="c1", card_version=1, text="tak tak", label="present"),
    ExampleSnippet(
        id="e1", text="tak tak", label="absent", card_id="c1", card_version=2
    ),
    Transcript(
        id="t1",
        session_id="s1",
        turns=(
            Turn(index=0, role="assistant", text="Dzień dobry."),
            Turn(index=1, role="patient", text="Dzień dobry, [OSOBA]."),
        ),
        anonymiser="fake/1",
    ),
    Job(id="j1", kind="analyse", payload={"session_id": "s1", "attempt": 1}),
    Hit(ref_id="c1", score=0.42),
    Hit(ref_id="e1:0", score=0.3, fields={"label": "present", "candidates": 2}),
    NormVersion(name="polemo", hash="deadbeef"),
    DocumentInfo(
        id="d1", title="coelho", source="coelho.md", added_at=datetime(2026, 1, 1)
    ),
    CardSource(doc_id="d1", quote="ADHD symptomatology was positively correlated."),
    CardEvent(
        card_id="c1",
        version=1,
        to_status="proposed",
        kind="created",
        at=datetime(2026, 1, 1, tzinfo=UTC),
        actor="seed",
    ),
]


def test_json_round_trip() -> None:
    for model in SAMPLES:
        assert type(model).model_validate_json(model.model_dump_json()) == model


@pytest.mark.parametrize(
    "update",
    [{"direction": "up"}, {"population": "children"}, {"status": "deleted"}],
)
def test_flashcard_rejects_values_outside_the_closed_sets(
    update: dict[str, str],
) -> None:
    with pytest.raises(ValidationError):
        Flashcard.model_validate(CARD.model_dump() | update)


VERSIONED = [m for m in SAMPLES if "schema_version" in type(m).model_fields]


@pytest.mark.parametrize("model", VERSIONED, ids=lambda m: type(m).__name__)
def test_an_unknown_schema_version_is_rejected(model: BaseModel) -> None:
    with pytest.raises(ValidationError):
        type(model).model_validate(model.model_dump() | {"schema_version": 2})
