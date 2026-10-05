import os
from typing import Any

os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "600")

from deepeval.metrics import GEval, JsonCorrectnessMetric
from deepeval.models import OpenAIModel
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams
from dotenv import load_dotenv

from adhd_screener.schemas import ExtractRulesResponse

_DEFAULT_EVAL_MODEL = "gpt-4o-mini"

_eval_model: OpenAIModel | None = None
_single_turn_trace_metrics: list[Any] | None = None


def get_eval_model() -> OpenAIModel:
    global _eval_model
    if _eval_model is None:
        load_dotenv()
        _eval_model = OpenAIModel(
            model=os.getenv("DEEPEVAL_EVAL_MODEL", _DEFAULT_EVAL_MODEL),
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=0.0,
        )
    return _eval_model


_EXTRACT_RULES_EVALUATION_STEPS = [
    (
        "Classify expected_output: empty means {} or no usable rule fields; "
        "positive means a single RuleSchema-like object. actual_output is an "
        "ExtractRulesResponse with explanation and a rules list."
    ),
    (
        "Empty reference: score high only when actual_output.rules is empty. "
        "Positive reference: at least one actual rule must match the reference "
        "marker and use a verbatim source_fragment from input, with both "
        "positive and negative examples."
    ),
    (
        "Penalize invented rules, missing positive matches, empty examples, "
        "and non-grounded quotes. Prefer a partial positive match over an "
        "empty list when expected_output is positive."
    ),
]


def make_extract_rules_correctness(model: DeepEvalBaseLLM) -> GEval:
    return GEval(
        name="Extract Rules Correctness",
        evaluation_steps=_EXTRACT_RULES_EVALUATION_STEPS,
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
        ],
        model=model,
        threshold=0.5,
    )


def make_extract_json_correctness(model: DeepEvalBaseLLM) -> JsonCorrectnessMetric:
    return JsonCorrectnessMetric(
        expected_schema=ExtractRulesResponse,  # pyright: ignore[reportArgumentType]
        model=model,
        threshold=0.5,
    )


def make_extract_metrics(model: DeepEvalBaseLLM) -> list[Any]:
    return [
        make_extract_rules_correctness(model),
        make_extract_json_correctness(model),
    ]


def get_single_turn_trace_metrics() -> list[Any]:
    global _single_turn_trace_metrics
    if _single_turn_trace_metrics is None:
        _single_turn_trace_metrics = make_extract_metrics(get_eval_model())
    return _single_turn_trace_metrics
