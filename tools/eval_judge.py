import json
import sys
import tempfile
from argparse import ArgumentParser
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from adhd_screener.app.bootstrap import JUDGED_KEYS, build
from adhd_screener.app.eval_meta import meta, summarise
from adhd_screener.config import Config
from adhd_screener.contracts import ExampleSnippet
from adhd_screener.contracts.screening import CardResult, EvidenceSpan
from adhd_screener.judge.candidates import CandidateJudge, build_candidates
from adhd_screener.llm import LLM, extract_json_content, quote_position

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABELS = ROOT / "data/datasets/span_labels/candidates.jsonl"
LABEL_OK = frozenset({"present", "absent"})
WANT = {"present": "confirm", "absent": "reject"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line]


def accepted(rows: Sequence[dict]) -> list[dict]:
    return [
        r for r in rows if r.get("status") == "accepted" and r.get("label") in LABEL_OK
    ]


class LeaveOneOut:
    def __init__(self, rows: Sequence[dict], exclude_id: str) -> None:
        self._rows = rows
        self._exclude = exclude_id

    def snippets(self, text, *, metric_key=None, card=None, k=3):
        out = [
            ExampleSnippet(id=r["id"], text=r["sentence"], label=r["label"])
            for r in self._rows
            if r["id"] != self._exclude and r["metric_key"] == metric_key
        ]
        return out[:k]


def card_item(row: dict) -> CardResult:
    spans = row.get("spans") or row.get("span") or []
    key = row["metric_key"]
    evidence = tuple(
        EvidenceSpan(start=int(s[0]), end=int(s[1]), kind=str(s[2]), metric_key=key)
        for s in spans
    )
    n = len(evidence)
    return CardResult(
        card_id="eval",
        card_version=1,
        metric_key=key,
        status="deviation",
        basis="count",
        cutoff=float(n),
        evidence=evidence,
    )


def candidate_verdicts(
    raw: str | None, sentence: str, evidence: tuple[EvidenceSpan, ...]
) -> list[str]:
    n = len(evidence)
    if not raw:
        return ["abstain"] * n
    by_id = {c["id"]: c for c in build_candidates(sentence, evidence)}
    ordered: list[str] = []
    for entry in json.loads(extract_json_content(raw)).get("candidates", []):
        row = by_id.get(str(entry.get("id", "")))
        if row is None:
            continue
        quote = str(entry.get("quote", ""))
        verdict = entry.get("verdict")
        if quote_position(quote, row["sentence"]) is None:
            ordered.append("abstain")
        elif verdict == "confirm":
            ordered.append("confirm")
        elif verdict == "reject":
            ordered.append("reject")
        else:
            ordered.append("abstain")
    ordered.extend(["abstain"] * (n - len(ordered)))
    return ordered[:n]


def eval_rows(
    llm: LLM, judged: frozenset[str], rows: Sequence[dict], runs: int
) -> dict[str, object]:
    agree = scored = abstain = total = 0
    history: dict[tuple[str, int], list[str]] = {}
    for _ in range(runs):
        for row in rows:
            sentence = row["sentence"]
            item = card_item(row)
            label = row["label"]
            out = CandidateJudge(llm, LeaveOneOut(rows, row["id"]), judged).judge(
                sentence, item
            )
            for i, verdict in enumerate(
                candidate_verdicts(out.judge_raw, sentence, item.evidence)
            ):
                history.setdefault((row["id"], i), []).append(verdict)
                total += 1
                if verdict == "abstain":
                    abstain += 1
                else:
                    scored += 1
                    if verdict == WANT[label]:
                        agree += 1
    keys = len(history)
    unstable = sum(1 for vs in history.values() if len(set(vs)) > 1)
    return {
        "date": date.today().isoformat(),
        "runs": runs,
        "rows": len(rows),
        "candidates": keys,
        "agreement": [agree, scored],
        "abstain": [abstain, total],
        "variance": [unstable, keys],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = ArgumentParser(description="Judge eval on accepted span labels.")
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "data/eval/judge.json")
    parser.add_argument(
        "--db",
        type=Path,
        help="database file; default: a temporary one, not data/app.db",
    )
    args = parser.parse_args(argv)
    if not args.labels.is_file():
        sys.exit(f"file not found: {args.labels}")
    rows = accepted(read_jsonl(args.labels))
    if not rows:
        sys.exit("no accepted span labels; review candidates.jsonl first")
    with tempfile.TemporaryDirectory() as tmp:
        config = Config()
        db_path = args.db or Path(tmp) / "eval.db"
        storage = config.storage.model_copy(update={"db_path": db_path})
        llm = build(config.model_copy(update={"storage": storage})).llm
        record = eval_rows(llm, JUDGED_KEYS, rows, args.runs)
        record["run"] = meta(config)
        record["llm"] = summarise(getattr(llm, "timings", []))
    text = json.dumps(record, ensure_ascii=False, indent=1) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    agree, scored = record["agreement"]
    abstain, total = record["abstain"]
    unstable, keys = record["variance"]
    sys.stdout.write(
        f"judge: agreement {agree}/{scored}, abstain {abstain}/{total}, "
        f"variance {unstable}/{keys}, rows {record['rows']}, runs {record['runs']}\n"
    )


if __name__ == "__main__":
    main()
