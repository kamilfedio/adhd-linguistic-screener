import platform
import statistics
import subprocess
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from adhd_screener.config import Config
from adhd_screener.llm import PROMPTS_DIR


def _run(*cmd: str) -> str:
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
    return out.stdout.strip()


def meta(config: Config) -> dict[str, Any]:
    tools = _run("uv", "tool", "list").splitlines()
    return {
        "started": datetime.now().isoformat(timespec="seconds"),
        "model": config.open_ai.model,
        "url": config.open_ai.url,
        "thinking": {
            "extraction": not config.extract_rules_step.disable_thinking,
            "chat": not config.chat.disable_thinking,
            "judge": True,
        },
        "server": next((t for t in tools if t.startswith("mlx-lm")), None),
        "chip": _run("sysctl", "-n", "machdep.cpu.brand_string"),
        "ram_gb": int(_run("sysctl", "-n", "hw.memsize") or 0) // 2**30,
        "python": platform.python_version(),
        "git": _run("git", "rev-parse", "--short", "HEAD"),
        "dirty": bool(_run("git", "status", "--porcelain", "src", "prompts")),
    }


def _stage(system: str) -> str:
    for path in sorted(PROMPTS_DIR.glob("*.txt")):
        if system and path.read_text()[:60] == system:
            return path.stem
    return "other"


def summarise(calls: Sequence[dict[str, Any]]) -> dict[str, Any]:
    stages: dict[str, list[dict[str, Any]]] = {}
    for call in calls:
        stages.setdefault(_stage(call["system"]), []).append(call)
    out: dict[str, Any] = {}
    for name, rows in [("all", list(calls)), *stages.items()]:
        if not rows:
            continue
        seconds = [r["seconds"] for r in rows]
        total = sum(seconds)
        completion = sum(r["completion_tokens"] or 0 for r in rows)
        out[name] = {
            "calls": len(rows),
            "seconds_total": round(total, 1),
            "seconds_median": round(statistics.median(seconds), 1),
            "seconds_max": round(max(seconds), 1),
            "prompt_tokens": sum(r["prompt_tokens"] or 0 for r in rows),
            "completion_tokens": completion,
            "tokens_per_s": round(completion / sum(seconds), 1)
            if sum(seconds)
            else None,
            "truncated": sum(r["finish_reason"] == "length" for r in rows),
        }
    return out
