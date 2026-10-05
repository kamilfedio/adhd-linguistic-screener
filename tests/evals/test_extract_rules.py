import json
from pathlib import Path

import pytest
from deepeval import assert_test
from deepeval.dataset import EvaluationDataset, Golden
from extract_app import run_traced_extract_rules
from metrics import get_single_turn_trace_metrics

DATASET_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "datasets"
    / "extract"
    / "golden_dataset.jsonl"
)


def _load_dataset(path: Path) -> EvaluationDataset:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    dataset = EvaluationDataset()
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} in {path}"
                ) from error

            expected = record.get("expected_output")
            if expected is not None and not isinstance(expected, str):
                expected = json.dumps(expected, ensure_ascii=False)

            dataset.add_golden(
                Golden(
                    input=record["input"],
                    expected_output=expected,
                    multimodal=False,
                )
            )
    return dataset


dataset = _load_dataset(DATASET_PATH)


def _golden_id(golden: Golden) -> str:
    expected = golden.expected_output or ""
    if expected in ("{}", ""):
        kind = "empty"
    else:
        try:
            payload = json.loads(expected)
            kind = str(payload.get("name") or "positive")[:40]
        except (json.JSONDecodeError, TypeError, AttributeError):
            kind = "positive"
    return f"{kind}-{abs(hash(golden.input)) % 10_000:04d}"


@pytest.mark.deepeval
@pytest.mark.parametrize("golden", dataset.goldens, ids=_golden_id)
def test_extract_rules_tracing(golden: Golden) -> None:
    run_traced_extract_rules(golden.input)
    assert_test(golden=golden, metrics=get_single_turn_trace_metrics())
