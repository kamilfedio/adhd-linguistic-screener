import json
import os
from typing import Any

# Keep judge calls resilient under concurrent eval runs.
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "600")

from deepeval.metrics import (
    BaseMetric,
    GEval,
    JsonCorrectnessMetric,
)
from deepeval.metrics.g_eval import Rubric
from deepeval.metrics.indicator import metric_progress_indicator
from deepeval.metrics.utils import check_llm_test_case_params, construct_verbose_logs
from deepeval.models import GeminiModel
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase, SingleTurnParams
from dotenv import load_dotenv

from adhd_screener.schemas import ExtractRulesResponse

load_dotenv()

_EVAL_MODEL = GeminiModel(
    model="gemini-3.8-flash",
    api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    temperature=0.0,
)

# Locked CoT for ADHD rule extraction. Schema validity is scored separately by
# JsonCorrectnessMetric — do not re-check JSON parseability here.
# Empty and positive references are scored symmetrically: inventing on empty
# and missing a positive reference are equally hard fails (no empty-bias).
_EXTRACT_RULES_EVALUATION_STEPS = [
    (
        "Classify expected_output: empty reference means {} or an object without "
        "usable rule fields (no name/source_fragment); positive reference "
        "means a single RuleSchema-like object. actual_output is an "
        "ExtractRulesResponse with explanation and a rules list. Treat empty "
        "and positive references with equal weight — neither branch is preferred."
    ),
    (
        "Empty reference: score high only when actual_output.rules is empty. "
        "Invented rules, article paraphrases presented as markers, or filler "
        "rules are a hard fail (0-2), equal in severity to missing a positive "
        "reference rule."
    ),
    (
        "Positive reference: at least one actual rule must match the reference "
        "on semantic name/marker and source_fragment that is a verbatim "
        "contiguous quote from input "
        "(findings about speech/discourse, not methodology-only text). "
        "Returning empty rules when a positive reference exists is a hard fail "
        "(0-2), equal in severity to inventing on an empty reference."
    ),
    (
        "After the reference gate passes, check examples: every extracted rule "
        "MUST have at least one positive AND one negative example. A completely "
        "empty examples list on a matched positive rule is a hard fail (0-2), "
        "equal in severity to inventing/missing the reference rule. Soft "
        "penalties (3-6) cover thin examples, first-person/quote flaws — "
        "not zero examples."
    ),
    (
        "Penalize near-duplicate rules, overlapping source_fragments, "
        "third-person clinical narration in examples, and extras beyond the "
        "reference without stronger grounded evidence in input."
    ),
    (
        "Assign the final score from the rubric. Do NOT prefer empty rules over "
        "a positive extraction when expected_output is positive. Empty is "
        "correct only for empty references; for positive references, a "
        "partially imperfect matched rule scores higher than an empty list."
    ),
]

_EXTRACT_RULES_RUBRIC = [
    Rubric(
        score_range=(0, 2),
        expected_outcome=(
            "Hard fail (symmetric): invented rules on an empty reference, OR "
            "missing the positive reference rule (including empty rules when "
            "expected is positive), OR a matched rule with zero examples "
            "(empty examples list), OR non-first-person examples with no "
            "usable match."
        ),
    ),
    Rubric(
        score_range=(3, 4),
        expected_outcome=(
            "Weak match: the right marker is present, but quote or examples "
            "are materially wrong, or near-duplicates remain."
        ),
    ),
    Rubric(
        score_range=(5, 6),
        expected_outcome=(
            "Partial pass: core rule matches name/quote and has both labels, "
            "yet examples are thin, or one soft constraint fails. Do NOT use "
            "this band for empty examples lists."
        ),
    ),
    Rubric(
        score_range=(7, 8),
        expected_outcome=(
            "Strong pass: reference rule matched with verbatim quote and solid "
            "positive/negative examples; at most a minor wording issue."
        ),
    ),
    Rubric(
        score_range=(9, 10),
        expected_outcome=(
            "Excellent: empty reference with empty rules, OR a precise "
            "positive reference match with clean first-person examples, "
            "and no extras or duplicates."
        ),
    ),
]


def _parse_json_blob(raw: str | None) -> Any | None:
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def expected_output_is_empty(expected_output: str | None) -> bool:
    """True when the golden reference is an empty/non-rule expected_output."""
    payload = _parse_json_blob(expected_output)
    if payload is None:
        return True
    if not isinstance(payload, dict):
        return True
    if not payload:
        return True
    if "rules" in payload:
        rules = payload.get("rules")
        return not isinstance(rules, list) or len(rules) == 0
    # Single RuleSchema-like object: empty if no usable identity fields.
    return not (payload.get("name") or payload.get("source_fragment"))


def actual_output_rules_empty(actual_output: str | None) -> bool:
    """True when actual ExtractRulesResponse has an empty rules list."""
    payload = _parse_json_blob(actual_output)
    if not isinstance(payload, dict):
        return True
    rules = payload.get("rules")
    return not isinstance(rules, list) or len(rules) == 0


class EmptyGateAccuracyMetric(BaseMetric):
    """Deterministic gate: expected emptiness == actual.rules emptiness."""

    _required_params: list[SingleTurnParams] = [
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ]

    def __init__(
        self,
        threshold: float = 1.0,
        verbose_mode: bool = False,
        flaky: bool = False,
    ) -> None:
        self.threshold = threshold
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.async_mode = False

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case,
            self._required_params,
            None,
            None,
            self,
            None,
            test_case.multimodal,
        )

        with metric_progress_indicator(
            self, _show_indicator=_show_indicator, _in_component=_in_component
        ):
            expected_empty = expected_output_is_empty(test_case.expected_output)
            actual_empty = actual_output_rules_empty(test_case.actual_output)
            matched = expected_empty == actual_empty
            self.score = 1.0 if matched else 0.0
            self.reason = (
                f"expected_empty={expected_empty}, actual_empty={actual_empty}, "
                f"match={matched}"
            )
            self.success = self.is_successful()

            if self.verbose_mode:
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Score: {self.score:.2f}",
                        f"Reason: {self.reason}",
                    ],
                )

            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        return self.measure(
            test_case,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    @property
    def __name__(self) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
        return "Empty Gate Accuracy"


def rule_examples_are_complete(rule: Any) -> bool:
    """True when a rule dict has ≥1 positive and ≥1 negative example."""
    if not isinstance(rule, dict):
        return False
    examples = rule.get("examples")
    if not isinstance(examples, list) or not examples:
        return False
    labels: set[str] = set()
    for example in examples:
        if isinstance(example, dict) and isinstance(example.get("label"), str):
            labels.add(example["label"])
    return "positive" in labels and "negative" in labels


def actual_output_examples_complete(actual_output: str | None) -> bool:
    """True when every rule in actual_output has balanced examples.

    An empty rules list is considered complete (nothing to check).
    """
    payload = _parse_json_blob(actual_output)
    if not isinstance(payload, dict):
        return False
    rules = payload.get("rules")
    if not isinstance(rules, list):
        return False
    if not rules:
        return True
    return all(rule_examples_are_complete(rule) for rule in rules)


class ExampleCompletenessMetric(BaseMetric):
    """Deterministic gate: every extracted rule has pos+neg examples."""

    _required_params: list[SingleTurnParams] = [
        SingleTurnParams.ACTUAL_OUTPUT,
    ]

    def __init__(
        self,
        threshold: float = 1.0,
        verbose_mode: bool = False,
        flaky: bool = False,
    ) -> None:
        self.threshold = threshold
        self.verbose_mode = verbose_mode
        self.flaky = flaky
        self.async_mode = False

    def measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        check_llm_test_case_params(
            test_case,
            self._required_params,
            None,
            None,
            self,
            None,
            test_case.multimodal,
        )

        with metric_progress_indicator(
            self, _show_indicator=_show_indicator, _in_component=_in_component
        ):
            complete = actual_output_examples_complete(test_case.actual_output)
            self.score = 1.0 if complete else 0.0
            self.reason = f"examples_complete={complete}"
            self.success = self.is_successful()

            if self.verbose_mode:
                self.verbose_logs = construct_verbose_logs(
                    self,
                    steps=[
                        f"Score: {self.score:.2f}",
                        f"Reason: {self.reason}",
                    ],
                )

            return self.score

    async def a_measure(
        self,
        test_case: LLMTestCase,
        _show_indicator: bool = True,
        _in_component: bool = False,
    ) -> float:
        return self.measure(
            test_case,
            _show_indicator=_show_indicator,
            _in_component=_in_component,
        )

    @property
    def __name__(self) -> str:  # pyright: ignore[reportIncompatibleMethodOverride]
        return "Example Completeness"


def make_extract_rules_correctness(model: DeepEvalBaseLLM) -> GEval:
    """Semantic correctness of extracted ADHD linguistic rules (LLM-as-judge)."""
    return GEval(
        name="Extract Rules Correctness",
        evaluation_steps=_EXTRACT_RULES_EVALUATION_STEPS,
        rubric=_EXTRACT_RULES_RUBRIC,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=model,
        threshold=0.5,
    )


def make_extract_json_correctness(model: DeepEvalBaseLLM) -> JsonCorrectnessMetric:
    """Deterministic schema gate for ExtractRulesResponse."""
    return JsonCorrectnessMetric(
        # deepeval annotates expected_schema as an instance, but expects a class.
        expected_schema=ExtractRulesResponse,  # pyright: ignore[reportArgumentType]
        model=model,
        threshold=0.5,
    )


def make_empty_gate_accuracy() -> EmptyGateAccuracyMetric:
    """Deterministic empty/positive gate accuracy (no LLM judge)."""
    return EmptyGateAccuracyMetric(threshold=1.0)


def make_example_completeness() -> ExampleCompletenessMetric:
    """Deterministic pos+neg example completeness (no LLM judge)."""
    return ExampleCompletenessMetric(threshold=1.0)


def make_extract_optimization_metrics(model: DeepEvalBaseLLM) -> list[Any]:
    """Metrics used by GEPA prompt optimization for extract_rules."""
    return [
        make_empty_gate_accuracy(),
        make_example_completeness(),
        make_extract_rules_correctness(model),
        make_extract_json_correctness(model),
    ]


EXTRACT_RULES_CORRECTNESS = make_extract_rules_correctness(_EVAL_MODEL)
EMPTY_GATE_ACCURACY = make_empty_gate_accuracy()
EXAMPLE_COMPLETENESS = make_example_completeness()

# Same quality gates as GEPA scoring (+ JsonCorrectness, skipped in optimizer for cost).
SINGLE_TURN_TRACE_METRICS = [
    EMPTY_GATE_ACCURACY,
    EXAMPLE_COMPLETENESS,
    EXTRACT_RULES_CORRECTNESS,
    make_extract_json_correctness(_EVAL_MODEL),
]
