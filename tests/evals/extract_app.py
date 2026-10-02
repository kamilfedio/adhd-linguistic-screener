"""Traced single-chunk extract entry point for DeepEval evals.

Scaffold only — future evals may pass existing_rules / multi-chunk context.
"""

import os
from pathlib import Path

from deepeval.tracing import observe, update_current_trace

from adhd_screener.clients import LLMClient
from adhd_screener.pipelines.extract import ExtractRulesStep
from adhd_screener.pipelines.utils import SupportsLLMAsk
from adhd_screener.services import DocumentChunk


def _default_system_prompt_path() -> Path:
    return Path(os.getenv("EXTRACT_RULES_PROMPT", "./prompts/extract_rules.txt"))


@observe(type="agent", name="extract_rules")
def run_traced_extract_rules(
    chunk_text: str,
    *,
    llm: SupportsLLMAsk | None = None,
    system_prompt_path: Path | None = None,
    temperature: float = 0.0,
    max_completion_tokens: int = 4096,
    disable_thinking: bool = False,
) -> str:
    prompt_path = system_prompt_path or _default_system_prompt_path()
    update_current_trace(input=chunk_text, name="extract_rules")
    client = llm or LLMClient()
    step = ExtractRulesStep(
        llm=client,
        system_prompt_path=prompt_path,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        disable_thinking=disable_thinking,
    )
    chunk = DocumentChunk(
        index=0,
        text=chunk_text,
        start_char=0,
        end_char=len(chunk_text),
        sentence_count=1,
    )
    output = step.extract_chunk_response(chunk)
    update_current_trace(output=output)
    return output
