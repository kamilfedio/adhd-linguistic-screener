import asyncio
import importlib.util
import json
import os
import re
import sys
from argparse import ArgumentParser
from pathlib import Path
from threading import Lock
from typing import Any

os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "300")
os.environ.setdefault("DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE", "600")

import deepeval.optimizer.rewriter.rewriter as rewriter_mod
import deepeval.optimizer.rewriter.schema as rewriter_schema_mod
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.evaluate.configs import AsyncConfig
from deepeval.models import GeminiModel
from deepeval.optimizer import PromptOptimizer
from deepeval.optimizer.algorithms import GEPA
from deepeval.optimizer.rewriter.rewriter import Rewriter
from deepeval.optimizer.scorer.scorer import Scorer
from deepeval.prompt import Prompt
from dotenv import load_dotenv
from pydantic import BaseModel

from adhd_screener.clients import LLMClient
from adhd_screener.pipelines.extract import build_extract_chunk_prompt
from adhd_screener.pipelines.utils import extract_json_content
from adhd_screener.services import DocumentChunk

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EVALS_DIR = _REPO_ROOT / "tests" / "evals"
if str(_EVALS_DIR) not in sys.path:
    sys.path.insert(0, str(_EVALS_DIR))

_metrics_spec = importlib.util.spec_from_file_location(
    "extract_eval_metrics",
    _EVALS_DIR / "metrics.py",
)
if _metrics_spec is None or _metrics_spec.loader is None:
    raise ImportError(f"Cannot load metrics from {_EVALS_DIR / 'metrics.py'}")
_metrics_mod = importlib.util.module_from_spec(_metrics_spec)
_metrics_spec.loader.exec_module(_metrics_mod)
make_extract_rules_correctness = _metrics_mod.make_extract_rules_correctness
make_empty_gate_accuracy = _metrics_mod.make_empty_gate_accuracy
make_example_completeness = _metrics_mod.make_example_completeness

_PLACEHOLDER_RE = re.compile(r"\{\{\s*input\s*\}\}|\{input\}")
_llm: LLMClient | None = None
_cache: dict[tuple[str, str], str] = {}
_lock = Lock()


def _patch_deepeval() -> None:
    def _accrue_tokens(
        self: Any, input_tokens: int | None, output_tokens: int | None
    ) -> None:
        if input_tokens is not None:
            current = getattr(self, "input_tokens", None) or 0
            self.input_tokens = current + input_tokens
        if output_tokens is not None:
            current = getattr(self, "output_tokens", None) or 0
            self.output_tokens = current + output_tokens

    for cls in (Scorer, Rewriter):
        if not hasattr(cls, "_accrue_tokens"):
            cls._accrue_tokens = _accrue_tokens  # type: ignore[attr-defined]

    if getattr(rewriter_schema_mod, "_adhd_screener_schema_patch", False):
        return

    class GeminiCompatibleRewriterSchema(BaseModel):
        thought_process: str
        revised_prompt: str

    rewriter_schema_mod.RewriterSchema = GeminiCompatibleRewriterSchema  # type: ignore[attr-defined]
    rewriter_mod.RewriterSchema = GeminiCompatibleRewriterSchema  # type: ignore[attr-defined]
    rewriter_schema_mod._adhd_screener_schema_patch = True  # type: ignore[attr-defined]


def _patch_minibatch_logging() -> None:
    """Log the real GEPA gate: child_mb vs parent_mb on the same minibatch.

    The GEPA summary table sets Before=parent pareto aggregate and After=child
    minibatch score, so its delta is not the acceptance criterion.
    """
    if getattr(Scorer, "_adhd_screener_minibatch_log", False):
        return

    original_pareto = Scorer.score_pareto
    original_minibatch = Scorer.score_minibatch
    original_a_pareto = Scorer.a_score_pareto
    original_a_minibatch = Scorer.a_score_minibatch
    scored_on_pareto: set[str] = set()
    pending_parent: list[tuple[str, float]] = []
    explained_skip = False

    def _log(config_id: str, score: float) -> None:
        nonlocal explained_skip
        is_child = config_id not in scored_on_pareto

        if is_child and pending_parent:
            parent_id, parent_score = pending_parent.pop()
            delta = score - parent_score
            gate = "beats parent" if score > parent_score else "SKIPPED"
            print(  # noqa: T201
                f"[minibatch] parent {parent_id[:8]}={parent_score:.4f} "
                f"child {config_id[:8]}={score:.4f} "
                f"delta={delta:+.4f} -> {gate}"
            )
            if gate == "SKIPPED" and not explained_skip:
                explained_skip = True
                print(  # noqa: T201
                    "[note] GEPA table Before/After mixes parent pareto "
                    "aggregate with child minibatch — trust [minibatch] above."
                )
        else:
            pending_parent.clear()
            pending_parent.append((config_id, score))

    def score_pareto(self: Any, prompt_configuration: Any, d_pareto: Any):
        scores = original_pareto(self, prompt_configuration, d_pareto)
        scored_on_pareto.add(prompt_configuration.id)
        return scores

    def score_minibatch(self: Any, prompt_configuration: Any, minibatch: Any) -> float:
        score = original_minibatch(self, prompt_configuration, minibatch)
        _log(prompt_configuration.id, score)
        return score

    async def a_score_pareto(self: Any, prompt_configuration: Any, d_pareto: Any):
        scores = await original_a_pareto(self, prompt_configuration, d_pareto)
        scored_on_pareto.add(prompt_configuration.id)
        return scores

    async def a_score_minibatch(
        self: Any, prompt_configuration: Any, minibatch: Any
    ) -> float:
        score = await original_a_minibatch(self, prompt_configuration, minibatch)
        _log(prompt_configuration.id, score)
        return score

    Scorer.score_pareto = score_pareto  # type: ignore[method-assign]
    Scorer.score_minibatch = score_minibatch  # type: ignore[method-assign]
    Scorer.a_score_pareto = a_score_pareto  # type: ignore[method-assign]
    Scorer.a_score_minibatch = a_score_minibatch  # type: ignore[method-assign]
    Scorer._adhd_screener_minibatch_log = True  # type: ignore[attr-defined]


def _build_metrics(model: GeminiModel) -> list[Any]:
    # JsonCorrectness stays in tests/evals; skip it here to cut Gemini calls.
    # EmptyGateAccuracy / ExampleCompleteness are free (no LLM) and keep GEPA
    # from trading gate/completeness for format.
    return [
        make_empty_gate_accuracy(),
        make_example_completeness(),
        make_extract_rules_correctness(model),
    ]


def _load_dataset(path: Path) -> EvaluationDataset:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    dataset = EvaluationDataset()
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

            expected = record.get("expected_output")
            if expected is not None and not isinstance(expected, str):
                expected = json.dumps(expected, ensure_ascii=False)

            dataset.add_golden(
                Golden(
                    input=record["input"],
                    expected_output=expected,
                    multimodal=False,
                )
            )
    return dataset


def _get_llm() -> LLMClient:
    global _llm
    with _lock:
        if _llm is None:
            _llm = LLMClient()
        return _llm


def _ask(system_prompt: str, chunk: str, max_tokens: int) -> str:
    key = (system_prompt, chunk)
    with _lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached

    content = extract_json_content(
        _get_llm().ask(
            prompt=build_extract_chunk_prompt(
                DocumentChunk(
                    index=0,
                    text=chunk,
                    start_char=0,
                    end_char=len(chunk),
                    sentence_count=1,
                ),
                rules=[],
            ),
            system_prompt=system_prompt,
            temperature=0.0,
            max_completion_tokens=max_tokens,
            disable_thinking=False,
        )
    )
    with _lock:
        _cache[key] = content
    return content


def _model_callback(max_tokens: int):
    async def callback(prompt: Prompt, golden: Golden) -> str:
        system = _PLACEHOLDER_RE.sub("", prompt.text_template or "").strip()
        return await asyncio.to_thread(_ask, system, golden.input, max_tokens)

    return callback


def main() -> None:
    load_dotenv()
    parser = ArgumentParser("Prompt optimization")
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--prompt_path", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--minibatch_size", type=int, default=4)
    parser.add_argument("--pareto_size", type=int, default=8)
    parser.add_argument("--max_concurrent", type=int, default=2)
    parser.add_argument("--max_completion_tokens", type=int, default=8192)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--random_seed", type=int, default=7)
    args = parser.parse_args()

    _patch_deepeval()
    _patch_minibatch_logging()

    if not args.prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {args.prompt_path}")

    prompt = Prompt(text_template=args.prompt_path.read_text(encoding="utf-8"))
    dataset = _load_dataset(args.path)
    model = GeminiModel(
        model="gemini-3.8-flash",
        api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        temperature=0.0,
    )

    print(f"\nLoaded prompt from {args.prompt_path}")  # noqa: T201
    print(  # noqa: T201
        f"Goldens={len(dataset.goldens)} iterations={args.iterations} "
        f"minibatch={args.minibatch_size} pareto={args.pareto_size} "
        f"patience={args.patience} seed={args.random_seed} "
        f"max_tokens={args.max_completion_tokens} concurrent={args.max_concurrent}"
    )
    print(prompt)  # noqa: T201

    optimizer = PromptOptimizer(
        metrics=_build_metrics(model),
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
