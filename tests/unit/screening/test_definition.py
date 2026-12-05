import os
import subprocess
import sys
from dataclasses import replace

import pytest

from adhd_screener.screening import (
    METRICS,
    POLEMO_DEFINITION_HASH,
    NormAnalyzer,
    NormMismatchError,
    metrics,
    norm,
    registry_hash,
)
from tests.unit.screening.test_analysis import make_norm

pytestmark = pytest.mark.unit


def test_todays_registry_matches_the_shipped_norm() -> None:
    assert registry_hash(METRICS) == POLEMO_DEFINITION_HASH
    analyzer = NormAnalyzer(METRICS, make_norm(), None)
    assert analyzer.provenance.registry_hash == POLEMO_DEFINITION_HASH


def test_a_bumped_spec_version_raises() -> None:
    bumped = METRICS | {"l1_sga": replace(METRICS["l1_sga"], version="2")}
    with pytest.raises(NormMismatchError):
        NormAnalyzer(bumped, make_norm(), None)


def test_a_removed_spec_raises() -> None:
    reduced = {k: v for k, v in METRICS.items() if k != "ald"}
    with pytest.raises(NormMismatchError):
        NormAnalyzer(reduced, make_norm(), None)


@pytest.mark.parametrize(
    ("module", "name", "value"),
    [(metrics, "NORM_MIN_WORDS", 50), (norm, "REPEAT_MIN", 3)],
    ids=["NORM_MIN_WORDS", "REPEAT_MIN"],
)
def test_a_changed_constant_raises(
    monkeypatch: pytest.MonkeyPatch, module: object, name: str, value: int
) -> None:
    monkeypatch.setattr(module, name, value)
    with pytest.raises(NormMismatchError):
        NormAnalyzer(METRICS, make_norm(), None)


def test_a_norm_file_hash_wins_over_the_constant() -> None:
    stamped = make_norm().model_copy(update={"definition_hash": "f" * 16})
    with pytest.raises(NormMismatchError):
        NormAnalyzer(METRICS, stamped, None)
    own = make_norm().model_copy(update={"definition_hash": registry_hash(METRICS)})
    NormAnalyzer(METRICS, own, None)


def test_the_hash_is_stable_across_processes() -> None:
    code = (
        "from adhd_screener.screening import METRICS, registry_hash;"
        "print(registry_hash(METRICS))"
    )
    runs = {
        subprocess.run(  # noqa: S603
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env={**os.environ, "PYTHONHASHSEED": seed},
        ).stdout.strip()
        for seed in ("1", "2")
    }
    assert runs == {POLEMO_DEFINITION_HASH}
