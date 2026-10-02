import json

from adhd_screener.pipelines.utils import (
    extract_json_content,
    is_literature_review_attribution,
    merge_rules_by_canonical_name,
)
from adhd_screener.schemas import RuleExample, RuleSchema


def test_extract_json_content_leaves_valid_json_unchanged() -> None:
    payload = '{"explanation":"ok","rules":[]}'
    assert extract_json_content(payload) == payload


def test_extract_json_content_strips_markdown_fence() -> None:
    raw = '```json\n{"explanation":"ok","rules":[]}\n```'
    assert extract_json_content(raw) == '{"explanation":"ok","rules":[]}'


def test_extract_json_content_strips_trailing_bracket_garbage() -> None:
    raw = '{"explanation":"ok","rules":[]}]}'
    repaired = extract_json_content(raw)
    assert json.loads(repaired) == {"explanation": "ok", "rules": []}


def test_extract_json_content_strips_trailing_extra_brace() -> None:
    raw = '{"explanation":"ok","rules":[]}}'
    repaired = extract_json_content(raw)
    assert json.loads(repaired) == {"explanation": "ok", "rules": []}


def test_extract_json_content_broken_input_does_not_crash() -> None:
    raw = "not-json-at-all"
    assert extract_json_content(raw) == raw


def test_extract_json_content_repairs_missing_leading_brace() -> None:
    raw = (
        '"explanation":"Dodano regułę x.",'
        '"rules":[{"name":"x","description":"d",'
        '"source_fragment":"f","examples":[]}]}'
    )
    repaired = extract_json_content(raw)
    payload = json.loads(repaired)
    assert payload["explanation"] == "Dodano regułę x."
    assert payload["rules"][0]["name"] == "x"


def test_extract_json_content_repairs_missing_leading_brace_multi_rule() -> None:
    raw = (
        '"explanation":"Dodano reguły a i b.",'
        '"rules":['
        '{"name":"a","description":"da",'
        '"source_fragment":"fa","examples":[]},'
        '{"name":"b","description":"db",'
        '"source_fragment":"fb","examples":[]}'
        "]}"
    )
    repaired = extract_json_content(raw)
    payload = json.loads(repaired)
    assert [rule["name"] for rule in payload["rules"]] == ["a", "b"]


def test_is_literature_review_rejects_numbered_cluster_without_cue() -> None:
    fragment = (
        "Finally, deficits were demonstrated in comprehension and elaboration "
        "of the main plot, monitorization and autocorrection of speech, online "
        "monitorization and organization of discourse and story resolution; "
        "such deficits could be a linguistic expression of executive deficits "
        "often seen in ADHD [5-12]."
    )
    assert is_literature_review_attribution(fragment) is True


def test_is_literature_review_rejects_author_year_without_cue() -> None:
    fragment = (
        "participants with ADHD produced significantly fewer essential "
        "narrative elements (Derefinko et al., 2009; Flory et al., 2006)."
    )
    assert is_literature_review_attribution(fragment) is True


def test_is_literature_review_rejects_bare_trailing_numbers() -> None:
    fragment = "poor cohesion, and lack of subject specificity). 2-4"
    assert is_literature_review_attribution(fragment) is True


def test_is_literature_review_keeps_primary_with_supporting_cite() -> None:
    fragment = (
        "Our results suggest that the higher the number of ADHD symptoms, "
        "the less connectivity among words [52]."
    )
    assert is_literature_review_attribution(fragment) is False


def test_is_literature_review_rejects_cited_passive_association() -> None:
    fragment = (
        "ADHD symptoms were significantly associated with low lexical diversity "
        "(Smith et al., 2020)."
    )
    assert is_literature_review_attribution(fragment) is True


def test_is_literature_review_rejects_cited_passive_correlation() -> None:
    fragment = (
        "Language measures were positively correlated with ADHD symptoms "
        "(Smith et al., 2020)."
    )
    assert is_literature_review_attribution(fragment) is True


def test_is_literature_review_keeps_uncited_primary_correlation() -> None:
    fragment = (
        "Total number of words was positively correlated with "
        "Hyperactivity-Impulsivity."
    )
    assert is_literature_review_attribution(fragment) is False


def test_merge_rules_by_canonical_name_keeps_first_per_name() -> None:
    first = RuleSchema(
        chunk_index=1,
        name="gadatliwosc-verbosity",
        description="Pierwszy opis.",
        source_fragment="TNW was positively correlated with ADHD symptoms.",
        examples=[
            RuleExample(text="Poszedłem do sklepu po chleb.", label="positive"),
            RuleExample(text="Kupiłem chleb.", label="negative"),
        ],
    )
    duplicate = RuleSchema(
        chunk_index=19,
        name="Gadatliwosc-Verbosity",
        description="Drugi opis.",
        source_fragment="they are more verbose",
        examples=[
            RuleExample(text="Mówię bardzo dużo o wszystkim.", label="positive"),
            RuleExample(text="Odpowiadam krótko.", label="negative"),
        ],
    )
    distinct = RuleSchema(
        chunk_index=15,
        name="nieplynnosc-wypowiedzi",
        description="Powtórzenia lokalne.",
        source_fragment="positively correlated with loops of one node (L1)",
        examples=[
            RuleExample(text="Poszedłem, poszedłem do lekarza.", label="positive"),
            RuleExample(text="Poszedłem do lekarza.", label="negative"),
        ],
    )

    merged = merge_rules_by_canonical_name([first, duplicate, distinct])

    assert merged == [first, distinct]
