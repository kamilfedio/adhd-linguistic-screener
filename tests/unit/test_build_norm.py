import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from build_norm import (  # noqa: E402  # pyright: ignore[reportMissingImports]
    ALPHA,
    build,
    load_texts,
)

from adhd_screener.metrics import METRICS, compute_all  # noqa: E402
from adhd_screener.norm import (  # noqa: E402
    REPEAT_MIN,
    Norm,
    Null,
    deviates,
    observed,
)

pytestmark = pytest.mark.unit

META = ROOT / "data/external/polemo_raw/meta.tsv"
NORM = ROOT / "data/norms/polemo.json"


def texts(n: int) -> list[str]:
    """n small texts of 60+ words; every tenth has a repeated word."""
    out = []
    for i in range(n):
        words = [f"s{chr(97 + (i + j) % 26)}{chr(97 + j % 7)}" for j in range(60 + i)]
        if i % 10 == 0:
            words[5:5] = ["ten", "ten", "ale", "ale"]
        out.append(" ".join(words))
    return out


def test_null_rows_follow_the_same_rule_as_analyze() -> None:
    refs = texts(200)
    norm_json, null_json = build(refs)
    norm, null = Norm.model_validate(norm_json), Null.model_validate(null_json)
    assert null.n == sum(c for _, c in null.patterns) == 200
    rows = [0] * len(null.columns)
    for mask, count in null.patterns:
        for j in range(len(null.columns)):
            rows[j] += count * bool(mask >> j & 1)
    expected = [0] * len(null.columns)
    for text in refs:
        for j, column in enumerate(null.columns):
            key, direction = column.split(":")
            value = compute_all(text)[key]
            assert value is not None
            x = observed(key, text, value)
            expected[j] += deviates(norm.tails[key], x, direction)  # pyright: ignore[reportArgumentType]
    assert rows == expected
    assert norm_json["alpha"] == ALPHA
    for key, tail in norm.tails.items():  # events per word only for count-ruled
        assert (tail.rate > 0) == (METRICS[key].count is not None)


@pytest.mark.slow
@pytest.mark.skipif(not (META.exists() and NORM.exists()), reason="needs PolEmo")
def test_polemo_tails_and_count_cutoffs_reproduce() -> None:
    norm_json, null_json = build(load_texts(META))
    stored = json.loads(NORM.read_text())
    assert norm_json["tails"] == stored["tails"]
    assert null_json["n"] == 5868
    for key, spec in METRICS.items():
        if spec.count:  # the PolEmo tail gives the raw-count rule
            assert stored["tails"][key]["high"] == REPEAT_MIN - 1
