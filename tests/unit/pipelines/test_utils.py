import json

import pytest

from adhd_screener.llm import extract_json_content, quote_position
from adhd_screener.pipelines.utils import (
    is_literature_review_attribution,
    is_review,
    majority,
    merge_glossary,
    norm_metric_name,
    section_zones,
    zone_at,
)
from adhd_screener.schemas import Metric

RULES = {"explanation": "ok", "rules": []}
TWO_RULES = (
    '"explanation":"Dodano reguły a i b.","rules":['
    '{"name":"a","description":"da","source_fragment":"fa","examples":[]},'
    '{"name":"b","description":"db","source_fragment":"fb","examples":[]}]}'
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('{"explanation":"ok","rules":[]}', RULES),
        ('```json\n{"explanation":"ok","rules":[]}\n```', RULES),  # fence
        ('{"explanation":"ok","rules":[]}]}', RULES),  # trailing bracket garbage
        ('{"explanation":"ok","rules":[]}}', RULES),  # trailing extra brace
        ('"explanation":"ok","rules":[]}', RULES),  # missing leading brace
        (TWO_RULES, json.loads("{" + TWO_RULES)),
    ],
)
def test_extract_json_content_repairs_common_model_output(
    raw: str, expected: dict
) -> None:
    assert json.loads(extract_json_content(raw)) == expected


def test_extract_json_content_leaves_broken_input_as_it_is() -> None:
    assert extract_json_content("not-json-at-all") == "not-json-at-all"


@pytest.mark.parametrize(
    ("fragment", "review"),
    [
        (
            "Finally, deficits were demonstrated in comprehension and elaboration "
            "of the main plot, monitorization and autocorrection of speech, online "
            "monitorization and organization of discourse and story resolution; "
            "such deficits could be a linguistic expression of executive deficits "
            "often seen in ADHD [5-12].",
            True,  # numbered cluster without an own-study cue
        ),
        (
            "participants with ADHD produced significantly fewer essential "
            "narrative elements (Derefinko et al., 2009; Flory et al., 2006).",
            True,  # author-year without a cue
        ),
        ("poor cohesion, and lack of subject specificity). 2-4", True),
        (
            "Our results suggest that the higher the number of ADHD symptoms, "
            "the less connectivity among words [52].",
            False,  # own result with a supporting citation
        ),
        (
            "ADHD symptoms were significantly associated with low lexical diversity "
            "(Smith et al., 2020).",
            True,  # cited passive association
        ),
        (
            "Language measures were positively correlated with ADHD symptoms "
            "(Smith et al., 2020).",
            True,  # cited passive correlation
        ),
        (
            "Total number of words was positively correlated with "
            "Hyperactivity-Impulsivity.",
            False,  # uncited primary correlation
        ),
    ],
)
def test_is_literature_review_attribution(fragment: str, review: bool) -> None:
    assert is_literature_review_attribution(fragment) is review


def test_quote_position_ignores_spacing_and_case() -> None:
    text = "Intro. Adults with ADHDcurrent symptoms, p < .05, spoke more."
    assert quote_position("adults with ADHD current symptoms, p<.05", text) == 7
    assert quote_position("not in the text", text) is None


@pytest.mark.parametrize("quote", ["", "...", "   "])
def test_quote_position_rejects_empty_or_punctuation_only(quote: str) -> None:
    assert quote_position(quote, "Hello ADHD world") is None
    assert quote_position(quote, "") is None


def test_section_zones_map_headings_to_zones() -> None:
    text = "Title\n\n## 1. Introduction\n\nA\n\n## Results\n\nB\n\n## Notes\n\nC"
    zones = section_zones(text)
    assert [zone for _, zone in zones] == ["introduction", "results"]
    assert zone_at(zones, 0) == "front"
    assert zone_at(zones, text.index("A")) == "introduction"
    assert zone_at(zones, text.index("C")) == "results"


def test_is_review_looks_only_at_the_start() -> None:
    assert is_review("A systematic review following PRISMA.")
    assert not is_review("An empirical study." + " " * 3000 + "meta-analysis")


def test_majority_breaks_ties_by_first_value() -> None:
    assert majority(["less", "more", "more"]) == "more"
    assert majority(["less", "more"]) == "less"


@pytest.mark.parametrize("name", ["Filled pauses", "filled_pause", "filled-Pause"])
def test_norm_metric_name(name: str) -> None:
    assert norm_metric_name(name) == "filled pause"


def test_merge_glossary_reuses_known_id_for_aliases() -> None:
    glossary: dict[str, Metric] = {}
    alias_to_id: dict[str, str] = {}
    merge_glossary(
        glossary, alias_to_id, [Metric(id="L1", aliases=["loops of one node"])]
    )
    merge_glossary(
        glossary, alias_to_id, [Metric(id="loops of one node", aliases=["L1 loops"])]
    )
    assert list(glossary) == ["L1"]
    assert glossary["L1"].aliases == ["l1", "l1 loop", "loop of one node"]
