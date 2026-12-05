import json

from adhd_screener.contracts.screening import CardResult, EvidenceSpan
from adhd_screener.llm import LLM, extract_json_content, load_prompt, quote_position

from .ports import ExampleSource

CANDIDATE_KINDS = frozenset({"repeat", "repair"})
SYSTEM = load_prompt("judge_candidates")


def sentence(text: str, at: int) -> str:
    left = at
    while left > 0 and text[left - 1] not in ".!?\n":
        left -= 1
    right = at
    while right < len(text) and text[right] not in ".!?\n":
        right += 1
    return text[left:right].strip()


def merge_runs(evidence: tuple[EvidenceSpan, ...]) -> list[tuple[EvidenceSpan, int]]:
    """Candidate spans with the number of code spans each stands for.

    The code counts "ha ha ha" as two repeats (two overlapping spans), but it is
    one fragment to judge; the weight keeps the judge comparable with the count.
    The count itself is not changed: it is part of the norm definition."""
    merged: list[tuple[EvidenceSpan, int]] = []
    last: dict[str, int] = {}
    for span in sorted(evidence, key=lambda s: (s.start, s.end)):
        if span.kind not in CANDIDATE_KINDS:
            continue
        at = last.get(span.kind)
        if at is not None and span.start < merged[at][0].end:
            head, weight = merged[at]
            merged[at] = (
                head.model_copy(update={"end": max(head.end, span.end)}),
                weight + 1,
            )
        else:
            last[span.kind] = len(merged)
            merged.append((span, 1))
    return merged


def build_candidates(
    text: str, evidence: tuple[EvidenceSpan, ...]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for span, _ in merge_runs(evidence):
        cid = str(len(rows) + 1)
        sent = sentence(text, span.start)
        rows.append(
            {
                "id": cid,
                "sentence": sent,
                "fragment": text[span.start : span.end],
            }
        )
    return rows


class CandidateJudge:
    def __init__(
        self, llm: LLM, examples: ExampleSource, judged: frozenset[str]
    ) -> None:
        self._llm = llm
        self._examples = examples
        self._judged = judged

    def judge(self, report_text: str, item: CardResult) -> CardResult:
        if (
            item.status != "deviation"
            or item.metric_key is None
            or item.metric_key not in self._judged
        ):
            return item
        candidates = build_candidates(report_text, item.evidence)
        if not candidates:
            return item
        snippets = self._examples.snippets(report_text, metric_key=item.metric_key, k=3)
        if not snippets:
            return item.model_copy(update={"judge": "abstained"})
        examples = [{"id": s.id, "label": s.label, "text": s.text} for s in snippets]
        listing = json.dumps(candidates, ensure_ascii=False, indent=1)
        prompt = (
            f"<examples>\n{json.dumps(examples, ensure_ascii=False, indent=1)}"
            f"\n</examples>\n\n<candidates>\n{listing}\n</candidates>"
        )
        raw = self._llm.ask(prompt, SYSTEM, disable_thinking=False)
        payload = json.loads(extract_json_content(raw))
        by_id = {c["id"]: c for c in candidates}
        weights = {
            c["id"]: w
            for c, (_, w) in zip(candidates, merge_runs(item.evidence), strict=True)
        }
        confirmed = abstained = 0
        for entry in payload.get("candidates", []):
            cid = str(entry.get("id", ""))
            row = by_id.get(cid)
            if row is None:
                continue
            quote = str(entry.get("quote", ""))
            verdict = entry.get("verdict")
            weight = weights[cid]
            if quote_position(quote, row["sentence"]) is None:
                abstained += weight
            elif verdict == "confirm":
                confirmed += weight
            elif verdict == "abstain":
                abstained += weight
        cutoff = item.cutoff if item.cutoff is not None else 0.0
        if confirmed > cutoff:
            judge = "confirmed"
        elif confirmed + abstained <= cutoff:
            judge = "rejected"
        else:
            judge = "abstained"
        return item.model_copy(
            update={
                "judge": judge,
                "judge_examples": tuple(s.id for s in snippets),
                "judge_raw": raw,
            }
        )
