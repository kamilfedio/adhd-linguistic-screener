"""End-to-end flow on the configured model: a few synthetic patients chat
HF_HUB_OFFLINE=1 uv run python tools/eval_flow.py [--db PATH] [--output PATH]
"""

import json
import re
import sys
import time
from argparse import ArgumentParser
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from adhd_screener.api.patient import GREETING
from adhd_screener.app.analysis import run_analysis, run_judge
from adhd_screener.app.bootstrap import Services, build
from adhd_screener.app.eval_meta import meta, summarise
from adhd_screener.app.panel import create_link
from adhd_screener.config import ROOT, Config
from adhd_screener.contracts import AnalysisReport, Example
from adhd_screener.knowledge.seed import review_cards, seed

CHAT = ROOT / "data/datasets/synthetic_chat/texts.jsonl"
PAIRS = ROOT / "data/datasets/flashcard_examples/examples.jsonl"
LABELS = ROOT / "data/datasets/span_labels/candidates.jsonl"
REVIEWED = ROOT / "docs/flashcards_review.csv"
PAIR_IDS = ("repetitions-1-present", "disfluencies-1-present")
SENTENCE = re.compile(r"(?<=[.!?…])\s+")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]


def patients() -> list[tuple[str, str, str]]:
    """(code, kind, text): two typical and two scattered chats, two pair texts."""
    chat = read_jsonl(CHAT)
    out = [
        (r["id"], variant, r["text"])
        for variant in ("typical", "scattered")
        for r in [r for r in chat if r["variant"] == variant][:2]
    ]
    pairs = {r["id"]: r for r in read_jsonl(PAIRS)}
    return out + [(i, pairs[i]["measure"], pairs[i]["text"]) for i in PAIR_IDS]


def turns(text: str, n: int = 3) -> list[str]:
    sentences = SENTENCE.split(text.strip())
    size = -(-len(sentences) // n)
    return [" ".join(sentences[i : i + size]) for i in range(0, len(sentences), size)]


def knowledge(services: Services) -> dict[str, int]:
    repo = services.cards
    cards, _ = seed(repo, services.documents, review_cards(REVIEWED))
    services.index.reindex_all()
    examples = 0
    for row in read_jsonl(LABELS):
        if row["status"] != "accepted":
            continue
        example = Example(
            id=row["id"],
            metric_key=row["metric_key"],
            text=row["sentence"],
            label=row["label"],
            status="accepted",
        )
        services.examples.add(example)
        services.example_index.index(example)
        examples += 1
    return {"cards": cards, "examples": examples}


def summary(report: AnalysisReport) -> dict[str, Any]:
    items = [(s, i) for s, i in zip(report.card_snapshots, report.items, strict=True)]
    return {
        "n_words": report.n_words,
        "n_deviating": report.n_deviating,
        "items": [
            {
                "measure": card.measure,
                "method": item.method,
                "status": item.status,
                "reason": item.reason,
                "judge": item.judge,
                "note": item.note,
            }
            for card, item in items
            if item.status == "deviation" or item.judge or item.method == "llm"
        ],
    }


def chat_check(answer: str) -> dict[str, Any]:
    words = len(answer.split())
    return {"words": words, "questions": answer.count("?"), "ok": words <= 25}


def session(
    services: Services, code: str, kind: str, text: str, pages: Path
) -> dict[str, Any]:
    llm_calls: list[dict[str, Any]] = getattr(services.llm, "timings", [])
    patient, _ = create_link(services, code, "adult", 1)
    services.sessions.consent(patient.id)
    services.sessions.add_turn(patient.id, "assistant", GREETING)
    answers = []
    for turn in turns(text):
        start = time.perf_counter()
        answer = services.chatbot.reply(patient.id, turn)
        answers.append(
            chat_check(answer)
            | {"seconds": round(time.perf_counter() - start, 2), "answer": answer}
        )
    services.chatbot.close(patient.id)
    start = time.perf_counter()
    rev1 = run_analysis(services, patient.id)
    analysis_s = time.perf_counter() - start
    before = len(llm_calls)
    start = time.perf_counter()
    rev2 = run_judge(services, patient.id, rev1)
    judge_s = time.perf_counter() - start
    reports = {rev: services.reports.get(patient.id, rev) for rev in (rev1, rev2)}
    for rev, report in reports.items():
        page = pages / f"{code}_rev{rev}.html"
        page.write_text(services.renderer.render(report), encoding="utf-8")
    return {
        "code": code,
        "kind": kind,
        "chat": answers,
        "analysis_s": round(analysis_s, 2),
        "judge_s": round(judge_s, 1),
        "judge_calls": len(llm_calls) - before,
        "rev1": summary(reports[rev1]),
        "rev2": summary(reports[rev2]),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description="End-to-end flow on the configured model.")
    parser.add_argument("--db", type=Path, default=ROOT / "data/eval/flow.db")
    parser.add_argument("--output", type=Path, default=ROOT / "data/eval/flow.json")
    args = parser.parse_args(argv)
    if args.db.exists():
        sys.exit(f"{args.db} exists; remove it or pass another --db")
    args.db.parent.mkdir(parents=True, exist_ok=True)
    config = Config()
    config = config.model_copy(
        update={"storage": config.storage.model_copy(update={"db_path": args.db})}
    )
    services = build(config)
    pages = args.output.with_suffix("")
    pages.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {"run": meta(config), "knowledge": knowledge(services)}
    record["sessions"] = []
    for code, kind, text in patients():
        record["sessions"].append(session(services, code, kind, text, pages))
        sys.stderr.write(f"{code}: done\n")
        args.output.write_text(json.dumps(record, ensure_ascii=False, indent=1))
    record["llm"] = summarise(getattr(services.llm, "timings", []))
    args.output.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
