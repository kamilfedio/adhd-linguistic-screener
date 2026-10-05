import asyncio
import json
import os
import re
import sys
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Literal

os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "600")

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate.configs import AsyncConfig
from deepeval.models import OpenAIModel
from deepeval.optimizer import PromptOptimizer
from deepeval.optimizer.algorithms import GEPA
from deepeval.prompt import Prompt
from dotenv import load_dotenv

from adhd_screener.clients import LLMClient
from adhd_screener.pipelines.extract import RuleSummary, build_extract_chunk_prompt
from adhd_screener.pipelines.utils import extract_json_content
from adhd_screener.services import DocumentChunk

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EVALS_DIR = _REPO_ROOT / "tests" / "evals"
if str(_EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(_EVALS_DIR))

from metrics import make_extract_rules_correctness  # noqa: E402

_DEFAULT_JUDGE_MODEL = "gpt-4o-mini"
_DEFAULT_DATASET = _REPO_ROOT / "data" / "datasets" / "extract" / "golden_dataset.jsonl"
_PLACEHOLDER_RE = re.compile(r"\{\{\s*input\s*\}\}|\{input\}")

SplitFilter = Literal["train", "holdout", "all"]


def _normalize_existing_rules(raw: object) -> list[RuleSummary]:
    if not isinstance(raw, list):
        return []

    rules: list[RuleSummary] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        description = item.get("description")
        if isinstance(name, str) and isinstance(description, str):
            rules.append({"name": name, "description": description})
    return rules


def _serialize_expected_output(expected: object) -> str | None:
    if expected is None:
        return None
    if isinstance(expected, str):
        return expected
    return json.dumps(expected, ensure_ascii=False)


def _load_dataset(
    path: Path,
    *,
    split: SplitFilter = "train",
) -> EvaluationDataset:
    """Load goldens exported by ``tools.extract_data_preparation export``.

    Expected record shape::

        {
          "input": <chunk text>,
          "existing_rules": [{"name": ..., "description": ...}, ...],
          "expected_output": ExtractRulesResponse,
          "article_id": ...,
          "chunk_index": ...,
          "split": "train" | "holdout"
        }
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    dataset = EvaluationDataset()
    kept = 0
    skipped_split = 0

    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} in {path}"
                ) from error

            if not isinstance(record, dict) or "input" not in record:
                raise ValueError(
                    f"Invalid golden record on line {line_number} in {path}: "
                    "expected object with 'input'"
                )

            record_split = record.get("split")
            if split != "all" and record_split != split:
                skipped_split += 1
                continue

            existing_rules = _normalize_existing_rules(record.get("existing_rules"))
            chunk_index = record.get("chunk_index")
            if not isinstance(chunk_index, int):
                chunk_index = 0

            metadata: dict[str, Any] = {
                "existing_rules": existing_rules,
                "chunk_index": chunk_index,
                "article_id": record.get("article_id"),
                "article_file": record.get("article_file"),
                "split": record_split,
            }

            dataset.add_golden(
                Golden(
                    input=record["input"],
                    expected_output=_serialize_expected_output(
                        record.get("expected_output")
                    ),
                    additional_metadata=metadata,
                    multimodal=False,
                )
            )
            kept += 1

    if kept == 0:
        raise ValueError(
            f"No goldens loaded from {path} with split={split!r} "
            f"(skipped_split={skipped_split}). Re-export or pass --split all."
        )

    print(  # noqa: T201
        f"Loaded {kept} goldens from {path} "
        f"(split={split}, skipped_other_split={skipped_split})"
    )
    return dataset


def _existing_rules_from_golden(golden: Golden) -> list[RuleSummary]:
    metadata = golden.additional_metadata or {}
    return _normalize_existing_rules(metadata.get("existing_rules"))


def _chunk_index_from_golden(golden: Golden) -> int:
    metadata = golden.additional_metadata or {}
    chunk_index = metadata.get("chunk_index")
    return chunk_index if isinstance(chunk_index, int) else 0


def _model_callback(max_tokens: int):
    llm = LLMClient()

    async def callback(prompt: Prompt, golden: Golden) -> str:
        system = _PLACEHOLDER_RE.sub("", prompt.text_template or "").strip()
        chunk = DocumentChunk(
            index=_chunk_index_from_golden(golden),
            text=golden.input,
            start_char=0,
            end_char=len(golden.input),
            sentence_count=1,
        )
        existing_rules = _existing_rules_from_golden(golden)
        return await asyncio.to_thread(
            lambda: extract_json_content(
                llm.ask(
                    prompt=build_extract_chunk_prompt(chunk, existing_rules),
                    system_prompt=system,
                    temperature=0.0,
                    max_completion_tokens=max_tokens,
                    disable_thinking=False,
                )
            )
        )

    return callback


def main() -> None:
    load_dotenv()
    parser = ArgumentParser(
        "Prompt optimization against exported extract goldens (GEPA)"
    )
    parser.add_argument(
        "--path",
        type=Path,
        default=_DEFAULT_DATASET,
        help=(
            f"JSONL from extract_data_preparation export (default: {_DEFAULT_DATASET})"
        ),
    )
    parser.add_argument(
        "--prompt_path",
        type=Path,
        default=_REPO_ROOT / "prompts" / "extract_rules.txt",
        help="System prompt to optimize",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--split",
        choices=["train", "holdout", "all"],
        default="train",
        help=(
            "Which document split to optimize on "
            "(default: train; holdout is reserved for later eval)"
        ),
    )
    parser.add_argument(
        "--model",
        default=_DEFAULT_JUDGE_MODEL,
        help=(
            "OpenAI model for GEPA judge / rewrite / mutation "
            f"(default: {_DEFAULT_JUDGE_MODEL})"
        ),
    )
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--minibatch_size", type=int, default=4)
    parser.add_argument("--pareto_size", type=int, default=8)
    parser.add_argument("--max_concurrent", type=int, default=2)
    parser.add_argument("--max_completion_tokens", type=int, default=8192)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--random_seed", type=int, default=7)
    args = parser.parse_args()

    if not args.prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {args.prompt_path}")

    prompt = Prompt(text_template=args.prompt_path.read_text(encoding="utf-8"))
    dataset = _load_dataset(args.path, split=args.split)
    model = OpenAIModel(
        model=args.model,
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0.0,
    )

    print(f"\nLoaded prompt from {args.prompt_path}")  # noqa: T201
    print(  # noqa: T201
        f"Judge model={args.model} Goldens={len(dataset.goldens)} "
        f"split={args.split} iterations={args.iterations} "
        f"minibatch={args.minibatch_size} pareto={args.pareto_size} "
        f"patience={args.patience} seed={args.random_seed} "
        f"max_tokens={args.max_completion_tokens} "
        f"concurrent={args.max_concurrent}"
    )
    print(prompt)  # noqa: T201

    optimizer = PromptOptimizer(
        metrics=[make_extract_rules_correctness(model)],
        model_callback=_model_callback(  # pyright: ignore[reportArgumentType]
            args.max_completion_tokens
        ),
        optimizer_model=model,
        algorithm=GEPA(
            iterations=args.iterations,
            minibatch_size=args.minibatch_size,
            pareto_size=args.pareto_size,
            patience=args.patience,
            random_seed=args.random_seed,
            reflection_model=model,
            mutation_model=model,
        ),
        async_config=AsyncConfig(max_concurrent=args.max_concurrent),
    )
    optimized = optimizer.optimize(prompt=prompt, goldens=dataset.goldens)
    text = optimized.text_template

    print("\n=== Optimized System Prompt ===")  # noqa: T201
    print(text)  # noqa: T201
    if args.output is not None and text:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"Wrote optimized system prompt to {args.output}")  # noqa: T201

    report = optimizer.optimization_report
    if report is not None:
        print("\n=== Optimization Report ===")  # noqa: T201
        print("Best config ID:", report.best_id)  # noqa: T201
        print("Accepted iterations:", report.accepted_iterations)  # noqa: T201


if __name__ == "__main__":
    main()
