"""Prepare review queues and approved goldens for extract_rules.

Workflow:
  1. ``propose``  — chunk articles, call GOD model, write one review queue
     per article with provisional sequential ``existing_rules``.
  2. Human review — set ``status`` to approved/rejected and optionally
     ``reviewed_output`` on each record (edit the JSON queue files).
  3. ``refresh``  — after editing earlier chunks, recompute contexts and
     re-propose remaining pending/error records.
  4. ``export``   — emit approved goldens only, document-level train/holdout
     split, and balance empty-rule records against non-empty ones.
"""

import json
import os
import random
import re
from argparse import ArgumentParser, Namespace
from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from loguru import logger
from pydantic import BaseModel, Field, ValidationError

from adhd_screener.config import Config
from adhd_screener.pipelines.utils import extract_json_content, source_fragment_matches
from adhd_screener.schemas import ExtractRulesResponse, RuleSchema
from adhd_screener.services import DocumentChunk, DocumentChunker, DocumentLoader

SCHEMA_VERSION = 1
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

ReviewStatus = Literal["pending", "approved", "rejected", "error"]
SplitName = Literal["train", "holdout"]
RuleSummary = dict[str, str]


class ReviewRecord(BaseModel):
    chunk_index: int
    input: str
    existing_rules: list[RuleSummary] = Field(default_factory=list)
    proposed_output: ExtractRulesResponse | None = None
    reviewed_output: ExtractRulesResponse | None = None
    status: ReviewStatus = "pending"
    proposal_error: str | None = None
    reviewer_note: str | None = None
    proposed_at: str | None = None


class ArticleReviewQueue(BaseModel):
    schema_version: int = SCHEMA_VERSION
    article_id: str
    article_file: str
    model: str
    chunk_size: int
    chunk_overlap: int
    features: list[str | dict[str, Any]]
    records: list[ReviewRecord] = Field(default_factory=list)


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


def queue_path_for_article(queue_dir: Path, article_id: str) -> Path:
    safe_id = re.sub(r"[^\w.\-]+", "_", article_id, flags=re.UNICODE)
    return queue_dir / f"{safe_id}.json"


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


def rule_summaries(rules: Sequence[RuleSchema]) -> list[RuleSummary]:
    return [{"name": rule.name, "description": rule.description} for rule in rules]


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
        existing_rules: Sequence[RuleSummary],
    ) -> ExtractRulesResponse:
        response = client.models.generate_content(
            model=model,
            contents=build_god_model_prompt(
                source_name=source_name,
                article_file=article_file,
                chunk=chunk,
                features=features,
                existing_rules=existing_rules,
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
You receive ONE chunk of a research article, the candidate features that
the WHOLE article discusses, and Existing Rules already accepted earlier
in THIS article. Decide which NEW candidate features, if any, this chunk
establishes with DIRECT primary-study evidence that is operationalizable
as a patient conversational transcript marker.
</task>

<hard_constraints>
- Empty rules is a valid and COMMON answer. Do not invent markers from
  methods, task instructions, citations, demographics, or pipeline text.
- At most 1 rule per candidate feature.
- ATOMIC METRICS: if one sentence reports several distinct linguistic
  phenomena, emit a SEPARATE rule for each matched candidate feature.
- Deduplicate against Existing Rules: if a finding describes the same
  metric already covered there, do NOT emit it again.
- Every rule needs its OWN source_fragment (verbatim contiguous quote).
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
  conversational speech or discourse marker,
- OR every primary finding is already covered by Existing Rules.
Empty is correct even if ADHD is mentioned, as long as no NEW
operationalizable speech/discourse finding is present.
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
  topology jargon without a speech/discourse gloss),
- already covered by an Existing Rule for the same metric.
If nothing survives, return an empty rules list and stop.
</step_2_discard_non_findings>

<step_3_match_features>
Match a sentence to a feature by what the sentence MEASURES, not by the
label the authors use. Section headings are often imprecise; the candidate
feature's description and indicators are authoritative.

Trap: a paragraph headed "Lexical density" that reports MATTR evidences
lexical DIVERSITY, not density. Assign diversity and reject density.

When one sentence names several phenomena ("shorter, less lexically
diverse, and less cohesive"), emit ONE rule per matched candidate feature
that is not already in Existing Rules.
</step_3_match_features>

<step_4_quote>
source_fragment rules:
- CONTIGUOUS span copied character for character from the chunk.
- One sentence, or two adjacent sentences only if both are needed.
- Keep original language, punctuation, casing, bracketed numbers.
- Never translate, paraphrase, normalise, or add a missing period.
- Never elide ("...", "…", "[...]"). Quote a shorter contiguous span
  instead of truncating with dots.
- Quote the FINDING sentence, never task instructions or method setup.
</step_4_quote>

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
  - Never use ellipses ("..." / "…") in example text. For hesitation use
    "eee", "yyy", word repeats ("do, do lekarza"), or "to znaczy".
</fields>

<self_check>
Before returning, verify and fix or drop any failing rule:
1. Each source_fragment occurs verbatim in the chunk.
2. No ellipsis markers in source_fragment or example text.
3. Each source_fragment is a primary finding, not method/review/task text.
4. Each name is from the candidate list and matches the measured phenomenon.
5. No rule duplicates a metric already listed in Existing Rules.
6. description and examples are correct Polish with diacritics.
7. Every example is first-person patient speech (no third person / meta).
8. Each rule has both positive and negative labels.
9. Negative is a near-miss with a resolving nuance, not an unrelated
   clean utterance on another topic.
</self_check>

<worked_example>
Chunk: "ADHD texts were shorter and less cohesive (p < .05).
All indices were computed with Coh-Metrix."
Existing Rules: []

Correct (atomic split; Coh-Metrix rejected as method-only):
{
  "explanation": "Accepted: dlugosc, spojnosc. Rejected: Coh-Metrix method.",
  "rules": [
    {
      "chunk_index": 4,
      "name": "zmniejszona-dlugosc-wypowiedzi",
      "description": "Pacjent odpowiada krótko i nie rozwija wątku.",
      "source_fragment": "ADHD texts were shorter and less cohesive (p < .05).",
      "examples": [
        {
          "text": "Byłem w sklepie. Wziąłem chleb. Wróciłem.",
          "label": "positive"
        },
        {
          "text": "Mówiłem krótko. Potem dodałem o remoncie.",
          "label": "negative"
        }
      ]
    },
    {
      "chunk_index": 4,
      "name": "obnizona-spojnosc-wypowiedzi",
      "description": "Pacjent skacze między wątkami bez powiązań.",
      "source_fragment": "ADHD texts were shorter and less cohesive (p < .05).",
      "examples": [
        {
          "text": "Byłem w sklepie. Rower ma dziurę. Hałasuje ulica.",
          "label": "positive"
        },
        {
          "text": "Byłem w sklepie i wracałem rowerem mimo hałasu.",
          "label": "negative"
        }
      ]
    }
  ]
}
</worked_example>

<output_format>
Return raw JSON only, with no Markdown and no text around it:
{"explanation": "<English audit trail>", "rules": [<0 or more rules>]}

"explanation" lists accepted features first, then each rejected feature
with a 3-8 word reason, e.g. "method without result", "review citation",
"already in Existing Rules", "not transcript-operationalizable".
</output_format>"""


def build_god_model_prompt(
    *,
    source_name: str,
    article_file: str,
    chunk: DocumentChunk,
    features: Sequence[str | dict[str, Any]],
    existing_rules: Sequence[RuleSummary],
) -> str:
    features_json = json.dumps(features, ensure_ascii=False, indent=2)
    existing_json = json.dumps(list(existing_rules), ensure_ascii=False, indent=2)

    return f"""{GOD_MODEL_INSTRUCTIONS}

<article_context>
source: {source_name}
file: {article_file}
chunk_index: {chunk.index}
</article_context>

<existing_rules>
Rules already accepted earlier in THIS article only. Do not re-emit them.
{existing_json}
</existing_rules>

<candidate_features>
These belong to the whole article and are not a promise that any of them
appears in this chunk.
{features_json}
</candidate_features>

<chunk>
{chunk.text}
</chunk>

Evaluate the chunk above. Split multi-metric findings into atomic rules.
Empty is correct for methods, reviews, tasks, non-operationalizable stats,
and findings already covered by Existing Rules.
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
        rule.pop("type", None)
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


def validate_rules_for_chunk(
    rules: Sequence[RuleSchema],
    chunk: DocumentChunk,
) -> list[RuleSchema]:
    valid_rules: list[RuleSchema] = []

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

        rule.chunk_index = chunk.index
        valid_rules.append(rule)

    return valid_rules


def ask_expert_with_retries(
    ask_expert: Callable[..., ExtractRulesResponse],
    *,
    source_name: str,
    article_file: str,
    chunk: DocumentChunk,
    features: Sequence[str | dict[str, Any]],
    existing_rules: Sequence[RuleSummary],
    tries: int,
) -> tuple[ExtractRulesResponse | None, str | None]:
    """Return (response, error). Model failure is NOT converted to empty rules."""
    last_error: Exception | None = None
    for attempt in range(1, tries + 1):
        try:
            response = ask_expert(
                source_name=source_name,
                article_file=article_file,
                chunk=chunk,
                features=features,
                existing_rules=existing_rules,
            )
            raw_count = len(response.rules)
            response.rules = validate_rules_for_chunk(response.rules, chunk)
            if raw_count > 0 and not response.rules:
                raise ValueError("All proposed rules failed example/quote validation")
            return response, None
        except (ValidationError, ValueError) as error:
            last_error = error
            logger.warning(
                "Failed to get valid rules for {} chunk {} on attempt {}: {}",
                article_file,
                chunk.index,
                attempt,
                error,
            )

    message = "Model did not return a valid ExtractRulesResponse"
    if last_error is not None:
        message = f"{message}: {last_error}"
    return None, message


def effective_output(record: ReviewRecord) -> ExtractRulesResponse | None:
    if record.status != "approved":
        return None
    return record.reviewed_output or record.proposed_output


def is_empty_rules_response(expected_output: object) -> bool:
    if not isinstance(expected_output, dict):
        return True
    rules = expected_output.get("rules")
    return not isinstance(rules, list) or len(rules) == 0


def save_queue(queue: ArticleReviewQueue, path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Queue already exists: {path}. Use --overwrite to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        queue.model_dump_json(indent=2),
        encoding="utf-8",
    )


def load_queue(path: Path) -> ArticleReviewQueue:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Queue file must be a JSON object: {path}")
    queue = ArticleReviewQueue.model_validate(payload)
    if queue.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version={queue.schema_version} in {path} "
            f"(expected {SCHEMA_VERSION})"
        )
    return queue


def iter_queue_files(queue_dir: Path) -> list[Path]:
    if not queue_dir.exists() or not queue_dir.is_dir():
        raise ValueError(f"Queue directory does not exist: {queue_dir}")
    return sorted(queue_dir.glob("*.json"))


def recompute_existing_rules_from_resolved(
    queue: ArticleReviewQueue,
) -> list[RuleSummary]:
    """Build the running Existing Rules list from approved decisions only."""
    existing: list[RuleSummary] = []
    for record in sorted(queue.records, key=lambda item: item.chunk_index):
        record.existing_rules = deepcopy(existing)
        if record.status == "approved":
            output = effective_output(record)
            if output is None:
                raise ValueError(
                    f"{queue.article_id} chunk {record.chunk_index}: "
                    "approved record has no reviewed_output/proposed_output"
                )
            existing.extend(rule_summaries(output.rules))
        # rejected / pending / error leave the list unchanged for later chunks
    return existing


def propose_record(
    *,
    ask_expert: Callable[..., ExtractRulesResponse],
    source_name: str,
    article_file: str,
    chunk: DocumentChunk,
    features: Sequence[str | dict[str, Any]],
    existing_rules: Sequence[RuleSummary],
    tries: int,
) -> ReviewRecord:
    response, error = ask_expert_with_retries(
        ask_expert,
        source_name=source_name,
        article_file=article_file,
        chunk=chunk,
        features=features,
        existing_rules=existing_rules,
        tries=tries,
    )
    if error is not None or response is None:
        return ReviewRecord(
            chunk_index=chunk.index,
            input=chunk.text,
            existing_rules=deepcopy(list(existing_rules)),
            proposed_output=None,
            status="error",
            proposal_error=error or "Unknown proposal error",
            proposed_at=utc_now_iso(),
        )

    return ReviewRecord(
        chunk_index=chunk.index,
        input=chunk.text,
        existing_rules=deepcopy(list(existing_rules)),
        proposed_output=response,
        status="pending",
        proposal_error=None,
        proposed_at=utc_now_iso(),
    )


def generate_article_queue(
    *,
    article_path: Path,
    features: Sequence[str | dict[str, Any]],
    loader: DocumentLoader,
    chunker: DocumentChunker,
    ask_expert: Callable[..., ExtractRulesResponse],
    model: str,
    chunk_size: int,
    chunk_overlap: int,
    tries: int,
    limit_chunks: int | None = None,
) -> ArticleReviewQueue:
    chunks = chunker.chunk(loader.load(article_path))
    if limit_chunks is not None:
        chunks = chunks[:limit_chunks]

    records: list[ReviewRecord] = []
    existing: list[RuleSummary] = []

    for chunk in chunks:
        record = propose_record(
            ask_expert=ask_expert,
            source_name=article_path.stem,
            article_file=article_path.name,
            chunk=chunk,
            features=features,
            existing_rules=existing,
            tries=tries,
        )
        records.append(record)

        # Provisional chain for later chunks during propose only.
        # Human approval + refresh replace this with reviewed truth.
        if record.status == "pending" and record.proposed_output is not None:
            existing = existing + rule_summaries(record.proposed_output.rules)

    return ArticleReviewQueue(
        schema_version=SCHEMA_VERSION,
        article_id=article_path.stem,
        article_file=article_path.name,
        model=model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        features=list(features),
        records=records,
    )


def refresh_article_queue(
    queue: ArticleReviewQueue,
    *,
    ask_expert: Callable[..., ExtractRulesResponse],
    tries: int,
    from_chunk: int = 0,
    only_unresolved: bool = True,
) -> ArticleReviewQueue:
    """Recompute contexts from resolved decisions and re-propose later chunks."""
    records = sorted(queue.records, key=lambda item: item.chunk_index)
    existing: list[RuleSummary] = []

    for record in records:
        if record.chunk_index < from_chunk:
            record.existing_rules = deepcopy(existing)
            if record.status == "approved":
                output = effective_output(record)
                if output is None:
                    raise ValueError(
                        f"{queue.article_id} chunk {record.chunk_index}: "
                        "approved record missing output"
                    )
                existing.extend(rule_summaries(output.rules))
            continue

        should_repropose = (not only_unresolved) or record.status in {
            "pending",
            "error",
        }
        record.existing_rules = deepcopy(existing)

        if not should_repropose:
            if record.status == "approved":
                output = effective_output(record)
                if output is None:
                    raise ValueError(
                        f"{queue.article_id} chunk {record.chunk_index}: "
                        "approved record missing output"
                    )
                existing.extend(rule_summaries(output.rules))
            continue

        chunk = DocumentChunk(
            index=record.chunk_index,
            text=record.input,
            start_char=0,
            end_char=len(record.input),
            sentence_count=1,
        )
        refreshed = propose_record(
            ask_expert=ask_expert,
            source_name=queue.article_id,
            article_file=queue.article_file,
            chunk=chunk,
            features=queue.features,
            existing_rules=existing,
            tries=tries,
        )
        record.proposed_output = refreshed.proposed_output
        record.status = refreshed.status
        record.proposal_error = refreshed.proposal_error
        record.proposed_at = refreshed.proposed_at
        record.reviewed_output = None

        if record.status == "pending" and record.proposed_output is not None:
            existing = existing + rule_summaries(record.proposed_output.rules)

    queue.records = records
    return queue


def article_is_fully_resolved(queue: ArticleReviewQueue) -> bool:
    return all(record.status in {"approved", "rejected"} for record in queue.records)


def build_export_records(
    queue: ArticleReviewQueue,
) -> list[dict[str, Any]]:
    if not article_is_fully_resolved(queue):
        unresolved = [
            record.chunk_index
            for record in queue.records
            if record.status not in {"approved", "rejected"}
        ]
        raise ValueError(
            f"Article {queue.article_id} has unresolved chunks: {unresolved}"
        )

    recompute_existing_rules_from_resolved(queue)
    exported: list[dict[str, Any]] = []

    for record in sorted(queue.records, key=lambda item: item.chunk_index):
        if record.status != "approved":
            continue

        output = effective_output(record)
        if output is None:
            raise ValueError(
                f"{queue.article_id} chunk {record.chunk_index}: "
                "approved record missing output"
            )

        for rule in output.rules:
            if not source_fragment_matches(rule.source_fragment, record.input):
                raise ValueError(
                    f"{queue.article_id} chunk {record.chunk_index}: "
                    f"source_fragment for {rule.name!r} not found in input"
                )

        exported.append(
            {
                "article_id": queue.article_id,
                "article_file": queue.article_file,
                "chunk_index": record.chunk_index,
                "input": record.input,
                "existing_rules": deepcopy(record.existing_rules),
                "expected_output": output.model_dump(mode="json"),
            }
        )

    return exported


def assign_document_splits(
    article_ids: Sequence[str],
    *,
    holdout_ratio: float,
    seed: int,
) -> dict[str, SplitName]:
    ids = sorted(article_ids)
    if not ids:
        return {}

    rng = random.Random(seed)  # noqa: S311
    shuffled = list(ids)
    rng.shuffle(shuffled)

    holdout_count = int(round(len(shuffled) * holdout_ratio))
    if len(shuffled) > 1:
        holdout_count = min(max(holdout_count, 1), len(shuffled) - 1)
    else:
        holdout_count = 0

    holdout_ids = set(shuffled[:holdout_count])
    return {
        article_id: ("holdout" if article_id in holdout_ids else "train")
        for article_id in ids
    }


def balance_export_records(
    records: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Keep all non-empty-rule records; subsample empty-rule ones to match.

    Empty means ``expected_output.rules == []`` (model correctly found no rule).
    """
    full: list[dict[str, Any]] = []
    empty: list[dict[str, Any]] = []
    for record in records:
        if is_empty_rules_response(record.get("expected_output")):
            empty.append(record)
        else:
            full.append(record)

    if not full:
        logger.warning(
            "No non-empty-rule records to balance against; keeping {} empty records",
            len(empty),
        )
        return list(records)

    if len(empty) <= len(full):
        logger.info(
            "Empty-rule records ({}) already <= non-empty ({}); no subsampling",
            len(empty),
            len(full),
        )
        balanced = list(records)
    else:
        rng = random.Random(seed)  # noqa: S311
        empty = rng.sample(empty, len(full))
        logger.info(
            "Subsampled empty-rule records to {} (matching non-empty count)",
            len(full),
        )
        balanced = []
        # Interleave to keep GEPA-style minibatches mixed.
        for full_record, empty_record in zip(full, empty, strict=True):
            balanced.append(full_record)
            balanced.append(empty_record)
        if len(full) > len(empty):
            balanced.extend(full[len(empty) :])

    logger.info(
        "Balanced export: {} non-empty + {} empty = {} records",
        sum(
            1 for r in balanced if not is_empty_rules_response(r.get("expected_output"))
        ),
        sum(1 for r in balanced if is_empty_rules_response(r.get("expected_output"))),
        len(balanced),
    )
    return balanced


def save_jsonl(
    records: Sequence[dict[str, Any]], path: Path, *, overwrite: bool
) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {path}. Use --overwrite to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_manifest(manifest: dict[str, Any], path: Path, *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(
            f"Manifest already exists: {path}. Use --overwrite to replace it."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def cmd_propose(args: Namespace) -> None:
    if not args.path.exists() or not args.path.is_dir():
        raise ValueError(f"Article directory does not exist: {args.path}")
    if not args.features.exists() or not args.features.is_file():
        raise ValueError(f"Features JSON does not exist: {args.features}")
    if args.tries <= 0:
        raise ValueError("--tries must be greater than 0")
    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be greater than 0")
    if args.chunk_overlap < 0:
        raise ValueError("--chunk-overlap must be greater than or equal to 0")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than 0")

    feature_map = load_feature_map(args.features)
    article_paths = iter_article_paths(args.path)
    ask_expert = make_google_expert(model=args.model)
    loader = DocumentLoader()
    chunker = DocumentChunker(
        max_chars=args.chunk_size,
        overlap_sentences=args.chunk_overlap,
    )

    args.queue_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for article_path in article_paths:
        features = features_for_article(feature_map, article_path)
        if not features:
            logger.warning("Skipping article without features: {}", article_path.name)
            continue

        queue_path = queue_path_for_article(args.queue_dir, article_path.stem)
        logger.info("Proposing queue for {} -> {}", article_path.name, queue_path)
        queue = generate_article_queue(
            article_path=article_path,
            features=features,
            loader=loader,
            chunker=chunker,
            ask_expert=ask_expert,
            model=args.model,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            tries=args.tries,
            limit_chunks=args.limit,
        )
        save_queue(queue, queue_path, overwrite=args.overwrite)
        written += 1
        logger.info(
            "Wrote {} records for {} (pending={}, error={})",
            len(queue.records),
            queue.article_id,
            sum(1 for record in queue.records if record.status == "pending"),
            sum(1 for record in queue.records if record.status == "error"),
        )

    for unused_key in find_unused_feature_keys(feature_map, article_paths):
        logger.warning("Features entry has no matching article file: {}", unused_key)

    logger.info("Wrote {} article review queues under {}", written, args.queue_dir)


def cmd_refresh(args: Namespace) -> None:
    if args.tries <= 0:
        raise ValueError("--tries must be greater than 0")
    if args.from_chunk < 0:
        raise ValueError("--from-chunk must be >= 0")

    ask_expert = make_google_expert(model=args.model)
    queue_paths = (
        [args.queue] if args.queue is not None else iter_queue_files(args.queue_dir)
    )
    if not queue_paths:
        raise ValueError("No queue files to refresh")

    for path in queue_paths:
        queue = load_queue(path)
        if args.model:
            queue.model = args.model
        logger.info(
            "Refreshing {} from chunk {} (only_unresolved={})",
            path,
            args.from_chunk,
            not args.all_from_chunk,
        )
        queue = refresh_article_queue(
            queue,
            ask_expert=ask_expert,
            tries=args.tries,
            from_chunk=args.from_chunk,
            only_unresolved=not args.all_from_chunk,
        )
        save_queue(queue, path, overwrite=True)
        logger.info(
            "Refreshed {}: pending={}, error={}, approved={}, rejected={}",
            queue.article_id,
            sum(1 for record in queue.records if record.status == "pending"),
            sum(1 for record in queue.records if record.status == "error"),
            sum(1 for record in queue.records if record.status == "approved"),
            sum(1 for record in queue.records if record.status == "rejected"),
        )


def cmd_export(args: Namespace) -> None:
    if not 0.0 <= args.holdout_ratio < 1.0:
        raise ValueError("--holdout-ratio must be in [0, 1)")

    queue_paths = iter_queue_files(args.queue_dir)
    if not queue_paths:
        raise ValueError(f"No queue files found in {args.queue_dir}")

    exported: list[dict[str, Any]] = []
    skipped_articles: list[str] = []
    article_ids: list[str] = []

    for path in queue_paths:
        queue = load_queue(path)
        article_ids.append(queue.article_id)
        if not article_is_fully_resolved(queue):
            skipped_articles.append(queue.article_id)
            logger.warning(
                "Skipping incomplete article {} (set all records to approved/rejected)",
                queue.article_id,
            )
            continue
        article_records = build_export_records(queue)
        exported.extend(article_records)
        logger.info(
            "Exported {} approved records from {}",
            len(article_records),
            queue.article_id,
        )

    if not exported:
        raise ValueError(
            "No approved records to export. Finish review (approved/rejected) first."
        )

    split_map = assign_document_splits(
        article_ids,
        holdout_ratio=args.holdout_ratio,
        seed=args.split_seed,
    )

    for record in exported:
        record["split"] = split_map[record["article_id"]]

    balanced = balance_export_records(exported, seed=args.balance_seed)

    save_jsonl(balanced, args.output, overwrite=args.overwrite)

    train_articles = sorted(
        article_id for article_id, split in split_map.items() if split == "train"
    )
    holdout_articles = sorted(
        article_id for article_id, split in split_map.items() if split == "holdout"
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now_iso(),
        "queue_dir": str(args.queue_dir),
        "output": str(args.output),
        "holdout_ratio": args.holdout_ratio,
        "split_seed": args.split_seed,
        "balance_seed": args.balance_seed,
        "articles": {
            article_id: {"split": split_map[article_id]}
            for article_id in sorted(split_map)
        },
        "train_articles": train_articles,
        "holdout_articles": holdout_articles,
        "skipped_incomplete_articles": skipped_articles,
        "counts": {
            "exported_before_balance": len(exported),
            "exported_after_balance": len(balanced),
            "non_empty_rules": sum(
                1
                for record in balanced
                if not is_empty_rules_response(record.get("expected_output"))
            ),
            "empty_rules": sum(
                1
                for record in balanced
                if is_empty_rules_response(record.get("expected_output"))
            ),
            "train_records": sum(
                1 for record in balanced if record.get("split") == "train"
            ),
            "holdout_records": sum(
                1 for record in balanced if record.get("split") == "holdout"
            ),
        },
    }
    save_manifest(manifest, args.manifest, overwrite=args.overwrite)
    logger.info("Saved {} balanced goldens to {}", len(balanced), args.output)
    logger.info("Wrote manifest to {}", args.manifest)


def build_parser() -> ArgumentParser:
    chunker_defaults = Config().document_chunker
    parser = ArgumentParser(
        "Extract data preparation — review queues and approved goldens"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    propose = subparsers.add_parser(
        "propose",
        help="Generate one review queue JSON per article (pending proposals)",
    )
    propose.add_argument(
        "--path",
        type=Path,
        required=True,
        help="Directory with article files",
    )
    propose.add_argument(
        "--features",
        type=Path,
        required=True,
        help="JSON mapping article file names to candidate features",
    )
    propose.add_argument(
        "--queue-dir",
        type=Path,
        default=Path("data/datasets/extract/review"),
        help="Directory for per-article review queue files",
    )
    propose.add_argument(
        "--model",
        default="gemini-3.8-flash",
        help="Google GenAI model used as GOD model",
    )
    propose.add_argument(
        "--limit",
        type=int,
        help="Optional max chunks per article (for smoke runs)",
    )
    propose.add_argument("--tries", type=int, default=3, help="LLM retries per chunk")
    propose.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing queue files",
    )
    propose.add_argument(
        "--chunk-size",
        type=int,
        default=chunker_defaults.chunk_size,
        help=(
            "Max characters per chunk (default: Config.document_chunker.chunk_size="
            f"{chunker_defaults.chunk_size})"
        ),
    )
    propose.add_argument(
        "--chunk-overlap",
        type=int,
        default=chunker_defaults.chunk_overlap,
        help=(
            "Overlap in sentences between chunks "
            "(default: Config.document_chunker.chunk_overlap="
            f"{chunker_defaults.chunk_overlap})"
        ),
    )
    propose.set_defaults(func=cmd_propose)

    refresh = subparsers.add_parser(
        "refresh",
        help=(
            "Recompute existing_rules from approved/rejected decisions and "
            "re-propose later pending/error chunks"
        ),
    )
    refresh.add_argument(
        "--queue-dir",
        type=Path,
        default=Path("data/datasets/extract/review"),
        help="Directory with article review queues",
    )
    refresh.add_argument(
        "--queue",
        type=Path,
        help="Refresh a single queue file instead of the whole directory",
    )
    refresh.add_argument(
        "--from-chunk",
        type=int,
        default=0,
        help="First chunk index to refresh (earlier ones stay as reviewed)",
    )
    refresh.add_argument(
        "--all-from-chunk",
        action="store_true",
        help="Also re-propose approved/rejected records from --from-chunk onward",
    )
    refresh.add_argument(
        "--model",
        default="gemini-3.8-flash",
        help="Google GenAI model used when re-proposing",
    )
    refresh.add_argument("--tries", type=int, default=3, help="LLM retries per chunk")
    refresh.set_defaults(func=cmd_refresh)

    export = subparsers.add_parser(
        "export",
        help=(
            "Export approved goldens with document-level train/holdout split "
            "and empty-rule balancing"
        ),
    )
    export.add_argument(
        "--queue-dir",
        type=Path,
        default=Path("data/datasets/extract/review"),
        help="Directory with reviewed article queues",
    )
    export.add_argument(
        "--output",
        type=Path,
        default=Path("data/datasets/extract/golden_dataset.jsonl"),
        help="Path for exported golden JSONL",
    )
    export.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/datasets/extract/golden_manifest.json"),
        help="Path for provenance / split manifest JSON",
    )
    export.add_argument(
        "--holdout-ratio",
        type=float,
        default=0.25,
        help="Fraction of articles assigned to holdout (document-level)",
    )
    export.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="RNG seed for document train/holdout assignment",
    )
    export.add_argument(
        "--balance-seed",
        type=int,
        default=42,
        help="RNG seed for subsampling empty-rule records",
    )
    export.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output and manifest if they exist",
    )
    export.set_defaults(func=cmd_export)

    return parser


def main() -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
