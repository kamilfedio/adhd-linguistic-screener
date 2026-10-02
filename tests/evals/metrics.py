"""Scaffold metrics for extract_rules evals.

Keep this module thin. Future improvements (deterministic source grounding,
reference-rule match, expected_output shaped as ExtractRulesResponse) should
land here as separate metric factories — not inside the GEval criteria below.
"""

import os
from typing import Any

# Keep judge calls resilient under concurrent eval runs.
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "600")

from deepeval.metrics import GEval, JsonCorrectnessMetric
from deepeval.models import GeminiModel
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams
from dotenv import load_dotenv

from adhd_screener.schemas import ExtractRulesResponse

load_dotenv()

_EVAL_MODEL = GeminiModel(
    model="gemini-3.8-flash",
    api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
    temperature=0.0,
)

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
    """Semantic correctness of extracted ADHD linguistic rules (LLM-as-judge)."""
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
    """Schema gate for ExtractRulesResponse."""
    return JsonCorrectnessMetric(
        # deepeval annotates expected_schema as an instance, but expects a class.
        expected_schema=ExtractRulesResponse,  # pyright: ignore[reportArgumentType]
        model=model,
        threshold=0.5,
    )


def make_extract_metrics(model: DeepEvalBaseLLM) -> list[Any]:
    """Shared metric list for evals and GEPA.

    GEPA may omit JsonCorrectness to cut judge calls.
    """
    return [
        make_extract_rules_correctness(model),
        make_extract_json_correctness(model),
    ]


SINGLE_TURN_TRACE_METRICS = make_extract_metrics(_EVAL_MODEL)
