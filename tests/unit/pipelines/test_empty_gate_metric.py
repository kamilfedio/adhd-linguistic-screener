import json
import sys
from pathlib import Path

from deepeval.test_case import LLMTestCase

_EVALS_DIR = Path(__file__).resolve().parents[2] / "evals"
if str(_EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(_EVALS_DIR))

from metrics import (  # noqa: E402
    EmptyGateAccuracyMetric,
    ExampleCompletenessMetric,
    actual_output_examples_complete,
    actual_output_rules_empty,
    expected_output_is_empty,
    rule_examples_are_complete,
)


def test_expected_output_is_empty_for_empty_object() -> None:
    assert expected_output_is_empty("{}")
    assert expected_output_is_empty(json.dumps({}))


def test_expected_output_is_empty_for_positive_rule() -> None:
    payload = {
        "name": "gadatliwosc-verbosity",
        "source_fragment": "TNW was positively correlated with ADHD symptoms.",
    }
    assert not expected_output_is_empty(json.dumps(payload))


def test_actual_output_rules_empty() -> None:
    empty = {"explanation": "Nie dodano reguł.", "rules": []}
    positive = {
        "explanation": "Dodano regułę.",
        "rules": [
            {
                "name": "gadatliwosc-verbosity",
                "description": "desc",
                "source_fragment": "TNW was positively correlated.",
                "examples": [],
            }
        ],
    }
    assert actual_output_rules_empty(json.dumps(empty))
    assert not actual_output_rules_empty(json.dumps(positive))


def test_empty_gate_accuracy_metric_scores_match_and_mismatch() -> None:
    metric = EmptyGateAccuracyMetric()

    match_case = LLMTestCase(
        input="chunk",
        actual_output=json.dumps({"explanation": "x", "rules": []}),
        expected_output="{}",
    )
    assert metric.measure(match_case, _show_indicator=False) == 1.0
    assert metric.is_successful() is True

    miss_case = LLMTestCase(
        input="chunk",
        actual_output=json.dumps({"explanation": "x", "rules": []}),
        expected_output=json.dumps(
            {
                "name": "gadatliwosc-verbosity",
                "source_fragment": "TNW was positively correlated.",
            }
        ),
    )
    assert metric.measure(miss_case, _show_indicator=False) == 0.0
    assert metric.is_successful() is False


def _balanced_examples() -> list[dict[str, str]]:
    return [
        {"text": "Tak.", "label": "positive"},
        {"text": "Poszedłem wczoraj do sklepu po chleb.", "label": "negative"},
    ]


def test_rule_examples_are_complete() -> None:
    assert rule_examples_are_complete({"examples": _balanced_examples()})
    assert not rule_examples_are_complete({"examples": []})
    assert not rule_examples_are_complete(
        {"examples": [{"text": "Tak.", "label": "positive"}]}
    )
    assert not rule_examples_are_complete(
        {
            "examples": [
                {
                    "text": "Poszedłem wczoraj do sklepu po chleb.",
                    "label": "negative",
                }
            ]
        }
    )


def test_actual_output_examples_complete() -> None:
    empty_rules = {"explanation": "Nie dodano reguł.", "rules": []}
    complete = {
        "explanation": "Dodano regułę.",
        "rules": [
            {
                "name": "gadatliwosc-verbosity",
                "description": "desc",
                "source_fragment": "TNW was positively correlated.",
                "examples": _balanced_examples(),
            }
        ],
    }
    incomplete = {
        "explanation": "Dodano regułę.",
        "rules": [
            {
                "name": "gadatliwosc-verbosity",
                "description": "desc",
                "source_fragment": "TNW was positively correlated.",
                "examples": [],
            }
        ],
    }
    assert actual_output_examples_complete(json.dumps(empty_rules))
    assert actual_output_examples_complete(json.dumps(complete))
    assert not actual_output_examples_complete(json.dumps(incomplete))


def test_example_completeness_metric_scores_complete_and_incomplete() -> None:
    metric = ExampleCompletenessMetric()

    complete_case = LLMTestCase(
        input="chunk",
        actual_output=json.dumps(
            {
                "explanation": "Dodano regułę.",
                "rules": [
                    {
                        "name": "gadatliwosc-verbosity",
                        "description": "desc",
                        "source_fragment": "TNW was positively correlated.",
                        "examples": _balanced_examples(),
                    }
                ],
            }
        ),
        expected_output="{}",
    )
    assert metric.measure(complete_case, _show_indicator=False) == 1.0
    assert metric.is_successful() is True

    empty_rules_case = LLMTestCase(
        input="chunk",
        actual_output=json.dumps({"explanation": "x", "rules": []}),
        expected_output="{}",
    )
    assert metric.measure(empty_rules_case, _show_indicator=False) == 1.0

    incomplete_case = LLMTestCase(
        input="chunk",
        actual_output=json.dumps(
            {
                "explanation": "Dodano regułę.",
                "rules": [
                    {
                        "name": "gadatliwosc-verbosity",
                        "description": "desc",
                        "source_fragment": "TNW was positively correlated.",
                        "examples": [],
                    }
                ],
            }
        ),
        expected_output="{}",
    )
    assert metric.measure(incomplete_case, _show_indicator=False) == 0.0
    assert metric.is_successful() is False
