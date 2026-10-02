import json
import os
import random
import re
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from loguru import logger
from pydantic import ValidationError

from adhd_screener.config import Config
from adhd_screener.pipelines.utils import (
    canonical_rule_name,
    extract_json_content,
    source_fragment_matches,
)
from adhd_screener.schemas import ExtractRulesResponse, RuleSchema
from adhd_screener.services import DocumentChunk, DocumentChunker, DocumentLoader
from adhd_screener.services.document_cleaner import normalize_fragment_text

MAX_RULES_PER_CHUNK = 2
ELLIPSIS_MARKERS = ("...", "…", "[...]")
_FORBIDDEN_EXAMPLE_RE = re.compile(
    r"^\s*(pacjent|osoba|uczestnik|badany|dziecko|adolescent|the patient)\b"
    r"|\b(w badaniu|korelacja|wskaźnik|statystyk|grupa adhd|"
    r"wyniki pokaz|według badania|meta-?analiz)",
    re.IGNORECASE,
)

SUPPORTED_ARTICLE_SUFFIXES = {
    ".docx",
    ".html",
    ".latex",
    ".md",
    ".pdf",
    ".tex",
    ".txt",
}


def load_feature_map(path: Path) -> dict[str, list[str | dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Features JSON must be an object: filename -> features")

    result: dict[str, list[str | dict[str, Any]]] = {}
    for article_file, raw_features in payload.items():
        if not isinstance(article_file, str):
            raise ValueError("Features JSON keys must be file names")

        result[article_file] = [
            normalize_feature(article_file, raw_feature)
            for raw_feature in extract_raw_features(article_file, raw_features)
        ]

    return result


def extract_raw_features(article_file: str, raw_value: object) -> list[object]:
    if isinstance(raw_value, list):
        return raw_value

    if isinstance(raw_value, dict):
        features = raw_value.get("features")
        if isinstance(features, list):
            return features

    raise ValueError(
        f"Features for {article_file} must be a list or an object with a features list"
    )


def normalize_feature(article_file: str, raw_feature: object) -> str | dict[str, Any]:
    if isinstance(raw_feature, str) and raw_feature.strip():
        return raw_feature.strip()

    if isinstance(raw_feature, dict):
        name = raw_feature.get("name")
        if isinstance(name, str) and name.strip():
            return raw_feature

    raise ValueError(
        f"Feature for {article_file} must be a non-empty string or object with name"
    )


def iter_article_paths(path: Path) -> list[Path]:
    return sorted(
        file_path
        for file_path in path.iterdir()
        if (
            file_path.is_file()
            and file_path.suffix.lower() in SUPPORTED_ARTICLE_SUFFIXES
        )
    )


def features_for_article(
    feature_map: dict[str, list[str | dict[str, Any]]],
    article_path: Path,
) -> list[str | dict[str, Any]]:
    for key in (article_path.name, article_path.stem):
        features = feature_map.get(key)
        if features is not None:
            return features

    article_stem = article_path.stem
    for key, features in feature_map.items():
        if Path(key).stem == article_stem:
            return features
    return []


def find_unused_feature_keys(
    feature_map: dict[str, list[str | dict[str, Any]]],
    article_paths: Iterable[Path],
) -> list[str]:
    article_stems = {path.stem for path in article_paths}
    article_names = {path.name for path in article_paths}
    matched_keys: set[str] = set()
    for key in feature_map:
        key_stem = Path(key).stem
        if key in article_names or key in article_stems or key_stem in article_stems:
            matched_keys.add(key)
    return sorted(set(feature_map) - matched_keys)


def make_google_expert(
    *,
    model: str,
    api_key: str | None = None,
    temperature: float = 0.0,
    max_output_tokens: int = 8192,
) -> Callable[..., ExtractRulesResponse]:
    from google import genai
    from google.genai import types

    api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Set GOOGLE_API_KEY or GEMINI_API_KEY to use Google GenAI")

    client = genai.Client(api_key=api_key)
    config = types.GenerateContentConfig(
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json",
        response_schema=ExtractRulesResponse,
    )

    def ask_expert(
        *,
        source_name: str,
        article_file: str,
        chunk: DocumentChunk,
        features: Sequence[str | dict[str, Any]],
    ) -> ExtractRulesResponse:
        response = client.models.generate_content(
            model=model,
            contents=build_god_model_prompt(
                source_name=source_name,
                article_file=article_file,
                chunk=chunk,
                features=features,
            ),
            config=config,
        )
        if response.text is None:
            raise ValueError("Google GenAI response did not contain text")
        return parse_rules_response(response.text)

    return ask_expert


GOD_MODEL_INSTRUCTIONS = """<role>
You are an expert in clinical linguistics curating a golden evaluation
dataset for ADHD linguistic-marker rule extraction. Your annotations are
the ground truth other models are scored against. Inventing a rule on a
non-finding chunk is as damaging as missing a clear finding — treat both
as hard errors. Prefer empty when evidence is weak.
</role>

<task>
You receive ONE chunk of a research article plus the candidate features
that the WHOLE article discusses. Decide which candidate features, if
any, this specific chunk establishes with DIRECT primary-study evidence
that is operationalizable as a patient conversational transcript marker.
Emit at most two rules.
</task>

<hard_constraints>
- Emit AT MOST 2 rules. This cap is absolute.
- Empty rules is a valid and COMMON answer. Do not invent markers from
  methods, task instructions, citations, demographics, or pipeline text.
- At most 1 rule per candidate feature.
- Every rule needs its OWN source_fragment. Two rules must never share a
  quote, quote the same sentence, or quote overlapping spans.
- The chunk is your only admissible evidence. Ignore the rest of the
  article and anything you know about the field.
- A finding counts ONLY if an NLP model could detect the same phenomenon
  in informal patient↔clinician dialogue without external clinical data.
</hard_constraints>

<when_empty>
Return {"explanation": "...", "rules": []} when the chunk is primarily:
- methods, task/stimuli descriptions, recruitment, matching, or procedure,
- computational / stylometric / ML pipeline text without ADHD speech results,
- literature review, citation list, or second-hand "previous studies found",
- demographics, psychometric scales (ASRS, BDI), or non-linguistic symptoms,
- abstract/front-matter that only previews aims without reporting results,
- correlations or graph metrics that do not map to an audible/readable
  conversational speech or discourse marker.
Empty is correct even if ADHD is mentioned, as long as no operationalizable
speech/discourse finding is present.
</when_empty>

<step_1_collect_findings>
List sentences that report a FINDING about ADHD language/discourse: a
measured outcome, direction of a group difference, or an operational
definition tied to a reported result in THIS study. Only these sentences
may support a rule.
</step_1_collect_findings>

<step_2_discard_non_findings>
Drop a sentence when it is:
- a hypothesis or aim ("we expect", "we hypothesize", "the aim was"),
- a method without a result ("metrics were computed", "we calculated",
  bare lists of tools/indices/tasks),
- a second-hand review claim ("Redmond (2004) found", "previous studies"),
- participants, procedure, limitations, references, or captions,
- a generic ADHD statement with no specific language feature,
- so generic it would fit several candidate features equally well,
- a statistic that cannot become a transcript marker (e.g. pure graph
  topology jargon without a speech/discourse gloss).
If nothing survives, return an empty rules list and stop.
</step_2_discard_non_findings>

<step_3_match_features>
Match a sentence to a feature by what the sentence MEASURES, not by the
label the authors use. Section headings are often imprecise; the candidate
feature's description and indicators are authoritative.

Trap: a paragraph headed "Lexical density" that reports MATTR evidences
lexical DIVERSITY, not density. Assign diversity and reject density.

When one sentence names several phenomena ("shorter, less lexically
diverse, and less cohesive"), it evidences exactly ONE feature: the one
stated most directly. Never split one sentence into several rules.
</step_3_match_features>

<step_4_rank_and_cut>
Score every surviving (sentence, feature) pair:
  3 - explicit quantitative result for that feature in this chunk
  2 - explicit qualitative result for that feature in this chunk
  1 - operational definition of that feature tied to a reported result
  0 - anything else
Discard score 0. Keep only the TOP 2 by score. Reject the rest with
"over per-chunk cap".
</step_4_rank_and_cut>

<step_5_quote>
source_fragment rules:
- CONTIGUOUS span copied character for character from the chunk.
- One sentence, or two adjacent sentences only if both are needed.
- Keep original language, punctuation, casing, bracketed numbers.
- Never translate, paraphrase, normalise, or add a missing period.
- Never elide ("...", "…", "[...]"). Quote a shorter contiguous span
  instead of truncating with dots.
- Quote the FINDING sentence, never task instructions or method setup.
</step_5_quote>

<fields>
chunk_index: always the value given in <article_context>.

name: accepted candidate feature name, slugified lowercase ASCII hyphens,
Polish diacritics transliterated
("Obniżona spójność wypowiedzi" -> "obnizona-spojnosc-wypowiedzi").
Never invent a name outside the candidate list.

description: one Polish sentence on how the marker appears in the
patient's own speech. Do not summarise the article or cite statistics.

examples: at least one "positive" and one "negative". label is exactly
"positive" or "negative".
  - ALWAYS Polish with full diacritics; never copy English from the article.
  - ALWAYS first-person patient dialogue to a clinician/chatbot
    (e.g. "Poszedłem wczoraj do sklepu po chleb.").
  - FORBIDDEN: third person ("Pacjent powiedział"), impersonal study
    meta ("W badaniu korelacja była dodatnia"), or describing the marker
    instead of demonstrating it.
  - "positive": clear demonstration of the marker in patient speech.
  - "negative": a NEAR-MISS, not a totally unrelated clean utterance.
    It should look almost like the positive case (same topic/situation,
    similar surface form) but include a nuance that means the marker
    does NOT apply — e.g. past problem now resolved, self-correction,
    mitigation, or contrastive clause.
    Good negative (forgetfulness marker):
      "Do niedawna często zapominałem o lekach, ale odkąd chodzę na
      terapię, wszystko się poprawiło."
    Bad negative: a polished monologue on a different topic with no
    trace of the marker (too easy / not discriminative).
  - Positive and negative share the same situation; the negative keeps
    enough of the marker's surface cues that a weak classifier might
    misfire, then flips the label via the nuance.
  - Never use ellipses ("..." / "…") in example text. For hesitation use
    "eee", "yyy", word repeats ("do, do lekarza"), or "to znaczy".
</fields>

<self_check>
Before returning, verify and fix or drop any failing rule:
1. rules holds 0, 1 or 2 entries.
2. Each source_fragment occurs verbatim in the chunk.
3. No ellipsis markers in source_fragment or example text.
4. The two source_fragments are neither equal nor overlapping.
5. Each source_fragment is a primary finding, not method/review/task text.
6. Each name is from the candidate list and matches the measured phenomenon.
7. description and examples are correct Polish with diacritics.
8. Every example is first-person patient speech (no third person / meta).
9. Each rule has both positive and negative labels.
10. Negative is a near-miss with a resolving nuance, not an unrelated
    clean utterance on another topic.
</self_check>

<worked_example>
Chunk excerpt: "ADHD texts were shorter and less cohesive (p < .05).
All indices were computed with Coh-Metrix."

Correct response:
{
  "explanation": "Accepted: dlugosc. Rejected: spojnosc, same sentence.",
  "rules": [
    {
      "chunk_index": 4,
      "name": "zmniejszona-dlugosc-wypowiedzi",
      "description": "Pacjent odpowiada krótko i nie rozwija wątku.",
      "source_fragment": "ADHD texts were shorter and less cohesive (p < .05).",
      "examples": [
        {
          "text": "Byłem w sklepie. Wziąłem chleb. Wróciłem do domu.",
          "label": "positive"
        },
        {
          "text": "Mówiłem krótko. Potem dodałem o sąsiedzie. Na końcu o remoncie.",
          "label": "negative"
        }
      ]
    }
  ]
}

Why: cohesion shares the same sentence as the accepted rule; Coh-Metrix
is method-only. The negative keeps the short-reply surface cue at the
start, then expands — a near-miss, not an unrelated fluent story.
Empty would also be correct if neither feature were in the candidate list.
</worked_example>

<output_format>
Return raw JSON only, with no Markdown and no text around it:
{"explanation": "<English audit trail>", "rules": [<0 to 2 rules>]}

"explanation" lists accepted features first, then each rejected feature
with a 3-8 word reason, e.g. "method without result", "review citation",
"over per-chunk cap", "same sentence as accepted rule",
"not transcript-operationalizable".
</output_format>"""


def build_god_model_prompt(
    *,
    source_name: str,
    article_file: str,
    chunk: DocumentChunk,
    features: Sequence[str | dict[str, Any]],
) -> str:
    features_json = json.dumps(features, ensure_ascii=False, indent=2)

    return f"""{GOD_MODEL_INSTRUCTIONS}

<article_context>
source: {source_name}
file: {article_file}
chunk_index: {chunk.index}
</article_context>

<candidate_features>
These belong to the whole article and are not a promise that any of them
appears in this chunk.
{features_json}
</candidate_features>

<chunk>
{chunk.text}
</chunk>

Evaluate the chunk above. Remember: at most 2 rules, each with its own
non-overlapping verbatim finding quote. Empty is correct for methods,
reviews, tasks, and non-operationalizable stats. Global examples must
have 2-4 first-person Polish sentences; local examples exactly one.
"""


def normalize_examples(examples: object) -> list[dict[str, str]]:
    if examples is None:
        return []

    if isinstance(examples, dict):
        normalized: list[dict[str, str]] = []
        for label in ("positive", "negative"):
            value = examples.get(label)
            if isinstance(value, str) and value.strip():
                normalized.append({"text": value.strip(), "label": label})
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, str) and item.strip():
                        normalized.append({"text": item.strip(), "label": label})
                    elif isinstance(item, dict):
                        text = item.get("text")
                        if isinstance(text, str) and text.strip():
                            normalized.append({"text": text.strip(), "label": label})
        return normalized

    if not isinstance(examples, list):
        return []

    normalized = []
    for item in examples:
        if not isinstance(item, dict):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        label = item.get("label")
        if label not in ("positive", "negative"):
            continue
        normalized.append({"text": text.strip(), "label": label})
    return normalized


def normalize_rules_payload(payload: dict[str, Any]) -> dict[str, Any]:
    rules = payload.get("rules")
    if not isinstance(rules, list):
        return payload

    normalized_rules: list[Any] = []
    for rule in rules:
        if not isinstance(rule, dict):
            normalized_rules.append(rule)
            continue
        rule = dict(rule)
        rule["examples"] = normalize_examples(rule.get("examples"))
        normalized_rules.append(rule)

    return {**payload, "rules": normalized_rules}


def parse_rules_response(content: str) -> ExtractRulesResponse:
    payload = json.loads(extract_json_content(content))
    if not isinstance(payload, dict):
        raise ValueError("Rules response must be a JSON object")
    return ExtractRulesResponse.model_validate(normalize_rules_payload(payload))


def example_text_is_invalid(text: str) -> str | None:
    if any(marker in text for marker in ELLIPSIS_MARKERS):
        return "ellipsis in example text"
    if _FORBIDDEN_EXAMPLE_RE.search(text):
        return "third-person or study-meta example"
    return None


def rule_examples_are_valid(rule: RuleSchema) -> str | None:
    labels = {example.label for example in rule.examples}
    if "positive" not in labels or "negative" not in labels:
        return "missing positive/negative example"

    for example in rule.examples:
        invalid_reason = example_text_is_invalid(example.text)
        if invalid_reason is not None:
            return invalid_reason

    return None


def source_fragment_has_ellipsis(source_fragment: str) -> bool:
    return any(marker in source_fragment for marker in ELLIPSIS_MARKERS)


def positive_rule_key(expected_output: dict[str, Any]) -> tuple[str, str]:
    name = canonical_rule_name(str(expected_output.get("name", "")))
    fragment = normalize_fragment_text(
        str(expected_output.get("source_fragment", ""))
    ).casefold()
    return name, fragment


def validate_rules_for_chunk(
    rules: Sequence[RuleSchema],
    chunk: DocumentChunk,
) -> list[RuleSchema]:
    valid_rules: list[RuleSchema] = []
    seen_fragments: set[str] = set()

    for rule in rules:
        if source_fragment_has_ellipsis(rule.source_fragment):
            logger.warning(
                "Skipping rule with ellipsis in source_fragment: {}", rule.name
            )
            continue
        if not source_fragment_matches(rule.source_fragment, chunk.text):
            logger.warning(
                "Skipping rule with source_fragment outside chunk: {}", rule.name
            )
            continue

        example_error = rule_examples_are_valid(rule)
        if example_error is not None:
            logger.warning(
                "Skipping rule with invalid examples ({}): {}",
                example_error,
                rule.name,
            )
            continue

        fragment_key = normalize_fragment_text(rule.source_fragment).casefold()
        if fragment_key in seen_fragments:
            logger.warning(
                "Skipping rule with overlapping source_fragment in chunk {}: {}",
                chunk.index,
                rule.name,
            )
            continue

        if len(valid_rules) >= MAX_RULES_PER_CHUNK:
            logger.warning(
                "Skipping rule over per-chunk cap ({}): {}",
                MAX_RULES_PER_CHUNK,
                rule.name,
            )
            continue

        rule.chunk_index = chunk.index
        seen_fragments.add(fragment_key)
        valid_rules.append(rule)

    return valid_rules


def deduplicate_dataset_records(
    records: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep the first positive record for each (name, source_fragment).

    Overlapping chunks often re-emit the same finding. Dropping later
    duplicates avoids teaching the same evidence twice without creating a
    false-negative empty record for the discarded chunk.
    """
    seen_keys: set[tuple[str, str]] = set()
    deduplicated: list[dict[str, Any]] = []

    for record in records:
        expected_output = record.get("expected_output")
        if is_empty_expected_output(expected_output):
            deduplicated.append(record)
            continue

        key = positive_rule_key(expected_output)
        if key in seen_keys:
            logger.warning(
                "Dropping duplicate rule {} with shared source_fragment",
                expected_output.get("name"),
            )
            continue

        seen_keys.add(key)
        deduplicated.append(record)

    return deduplicated


def is_empty_expected_output(expected_output: object) -> bool:
    return not isinstance(expected_output, dict) or not expected_output


def balance_dataset_records(
    records: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Keep equal counts of full-rule and empty-rule goldens.

    Empty chunks dominate extraction, so an untrimmed dataset teaches the
    model to emit ``{}``. Cap both classes at the size of the smaller one and
    interleave them so GEPA minibatches stay mixed.
    """
    full: list[dict[str, Any]] = []
    empty: list[dict[str, Any]] = []
    for record in records:
        if is_empty_expected_output(record.get("expected_output")):
            empty.append(record)
        else:
            full.append(record)

    target = min(len(full), len(empty))
    if target == 0:
        logger.warning(
            "Cannot balance dataset: full={}, empty={}. Keeping all records.",
            len(full),
            len(empty),
        )
        return list(records)

    rng = random.Random(seed)  # noqa: S311
    if len(full) > target:
        full = rng.sample(full, target)
        logger.info("Subsampled full records to {}", target)
    if len(empty) > target:
        empty = rng.sample(empty, target)
        logger.info("Subsampled empty records to {}", target)

    balanced: list[dict[str, Any]] = []
    for full_record, empty_record in zip(full, empty, strict=True):
        balanced.append(full_record)
        balanced.append(empty_record)

    logger.info(
        "Balanced dataset to {} full + {} empty = {} records",
        target,
        target,
        len(balanced),
    )
    return balanced


def ask_expert_with_retries(
    ask_expert: Callable[..., ExtractRulesResponse],
    *,
    source_name: str,
    article_file: str,
    chunk: DocumentChunk,
    features: Sequence[str | dict[str, Any]],
    tries: int,
) -> ExtractRulesResponse:
    last_error: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            response = ask_expert(
                source_name=source_name,
                article_file=article_file,
                chunk=chunk,
                features=features,
            )
            raw_count = len(response.rules)
            response.rules = validate_rules_for_chunk(response.rules, chunk)
            if raw_count > 0 and not response.rules:
                raise ValueError("All proposed rules failed example/quote validation")
            return response
        except (ValidationError, ValueError) as error:
            last_error = error
            logger.warning(
                "Failed to get valid rules for {} chunk {} on attempt {}: {}",
                article_file,
                chunk.index,
                attempt,
                error,
            )

    explanation = "Nie dodano reguł, ponieważ model nie zwrócił poprawnej odpowiedzi."
    if last_error is not None:
        explanation = f"{explanation} Ostatni błąd: {last_error}"
    return ExtractRulesResponse(explanation=explanation, rules=[])


def build_dataset_records(
    *,
    chunk: DocumentChunk,
    response: ExtractRulesResponse,
) -> list[dict[str, Any]]:
    if not response.rules:
        return [{"input": chunk.text, "expected_output": {}}]

    return [
        {
            "input": chunk.text,
            "expected_output": rule.model_dump(mode="json"),
        }
        for rule in response.rules
    ]


def generate_dataset_records(
    *,
    article_dir: Path,
    feature_map: dict[str, list[str | dict[str, Any]]],
    loader: DocumentLoader,
    chunker: DocumentChunker,
    ask_expert: Callable[..., ExtractRulesResponse],
    limit: int | None = None,
    tries: int = 3,
    balance_seed: int = 42,
) -> list[dict[str, Any]]:
    article_paths = iter_article_paths(article_dir)
    records: list[dict[str, Any]] = []

    for article_path in article_paths:
        features = features_for_article(feature_map, article_path)
        if not features:
            logger.warning("Skipping article without features: {}", article_path.name)
            continue

        logger.info("Processing article: {}", article_path)
        chunks = chunker.chunk(loader.load(article_path))

        for chunk in chunks:
            if limit is not None and len(records) >= limit:
                break

            response = ask_expert_with_retries(
                ask_expert,
                source_name=article_path.stem,
                article_file=article_path.name,
                chunk=chunk,
                features=features,
                tries=tries,
            )
            new_records = build_dataset_records(chunk=chunk, response=response)
            if limit is not None:
                new_records = new_records[: limit - len(records)]
            records.extend(new_records)

        if limit is not None and len(records) >= limit:
            break

    for unused_key in find_unused_feature_keys(feature_map, article_paths):
        logger.warning("Features entry has no matching article file: {}", unused_key)

    return balance_dataset_records(
        deduplicate_dataset_records(records),
        seed=balance_seed,
    )


def save_records(
    records: Sequence[dict[str, Any]],
    output_path: Path,
    output_format: Literal["json", "jsonl"],
    overwrite: bool,
) -> None:
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. Use --overwrite to replace it."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "jsonl":
        with output_path.open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        return

    output_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args() -> Namespace:
    parser = ArgumentParser("Extract data preparation")
    parser.add_argument(
        "--path",
        type=Path,
        required=True,
        help="Path to folder containing articles",
    )
    parser.add_argument(
        "--features",
        type=Path,
        required=True,
        help="JSON mapping article file names to candidate features",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/datasets/extract/golden_dataset.jsonl"),
        help="Path to save the deepeval dataset",
    )
    parser.add_argument(
        "--format",
        choices=["json", "jsonl"],
        default="jsonl",
        help="Output format",
    )
    parser.add_argument(
        "--model",
        default="gemini-3.8-flash",
        help="Google GenAI model used as GOD model",
    )
    parser.add_argument("--limit", type=int, help="Maximum number of chunks to process")
    parser.add_argument("--tries", type=int, default=3, help="LLM retries per chunk")
    parser.add_argument(
        "--balance-seed",
        type=int,
        default=42,
        help="RNG seed used when subsampling to equal full/empty counts",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output file if it already exists",
    )
    chunker_defaults = Config().document_chunker
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=chunker_defaults.chunk_size,
        help=(
            "Max characters per chunk (default: Config.document_chunker.chunk_size="
            f"{chunker_defaults.chunk_size})"
        ),
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=chunker_defaults.chunk_overlap,
        help=(
            "Overlap in sentences between chunks "
            "(default: Config.document_chunker.chunk_overlap="
            f"{chunker_defaults.chunk_overlap})"
        ),
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    if not args.path.exists() or not args.path.is_dir():
        raise ValueError(f"Article directory does not exist: {args.path}")
    if not args.features.exists() or not args.features.is_file():
        raise ValueError(f"Features JSON does not exist: {args.features}")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than 0")
    if args.tries <= 0:
        raise ValueError("--tries must be greater than 0")
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be greater than 0")
    if args.chunk_overlap < 0:
        raise ValueError("--chunk-overlap must be greater than or equal to 0")

    records = generate_dataset_records(
        article_dir=args.path,
        feature_map=load_feature_map(args.features),
        loader=DocumentLoader(),
        chunker=DocumentChunker(
            max_chars=args.chunk_size,
            overlap_sentences=args.chunk_overlap,
        ),
        ask_expert=make_google_expert(model=args.model),
        limit=args.limit,
        tries=args.tries,
        balance_seed=args.balance_seed,
    )
    save_records(records, args.output, args.format, args.overwrite)
    logger.info("Saved {} dataset records to {}", len(records), args.output)


if __name__ == "__main__":
    main()
