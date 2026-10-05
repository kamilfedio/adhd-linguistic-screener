import os
from collections.abc import Callable

import pytest

from tests.fakes import deterministic_embedding as _deterministic_embedding

EmbeddingFn = Callable[[str], list[float]]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    slow_skip = pytest.mark.skip(reason="set RUN_SLOW_TESTS=1 to run slow tests")
    llm_skip = pytest.mark.skip(reason="set RUN_LLM_TESTS=1 to run local LLM tests")
    deepeval_skip = pytest.mark.skip(
        reason="set OPENAI_API_KEY to run DeepEval metric tests"
    )

    run_slow = os.getenv("RUN_SLOW_TESTS") == "1"
    run_llm = os.getenv("RUN_LLM_TESTS") == "1"
    run_deepeval = bool(os.getenv("OPENAI_API_KEY"))

    for item in items:
        keywords = item.keywords
        if "slow" in keywords and not run_slow:
            item.add_marker(slow_skip)
        if "llm" in keywords and not run_llm:
            item.add_marker(llm_skip)
        if "deepeval" in keywords and not run_deepeval:
            item.add_marker(deepeval_skip)


@pytest.fixture
def deterministic_embedding() -> EmbeddingFn:
    return _deterministic_embedding
