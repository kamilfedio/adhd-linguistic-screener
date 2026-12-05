import json
import re
from collections.abc import Sequence
from typing import NamedTuple

from adhd_screener.contracts import Flashcard
from adhd_screener.contracts.screening import (
    CardResult,
    EvidenceSpan,
    ResultStatus,
)
from adhd_screener.llm import LLM, extract_json_content, load_prompt, quote_span

from .ports import CardSource, ExampleSource
from .windows import MIN_WINDOW_WORDS, pack_windows

SINGLE_SYSTEM = load_prompt("judge_card_single")
RETRIEVED_K = 3  # cards assessed per window
OVERFETCH = 10  # hits searched per window; most are norm cards
NEUTRAL_NOTE = "opis pominięty: ocena modelu"
DIAGNOSTIC_RE = re.compile(
    r"adhd|diagnoz|rozpozna|charakterystyczn\w* dla|wskazuj\w* na|świadcz\w* o",
    re.IGNORECASE,
)


class VerdictRow(NamedTuple):
    verdict: str
    reason: str
    span: EvidenceSpan | None
    raw: str


def span_for_quote(
    window_text: str, window_start: int, quote: str, metric_key: str
) -> EvidenceSpan | None:
    found = quote_span(quote, window_text)
    if found is None:
        return None
    return EvidenceSpan(
        start=found[0] + window_start,
        end=found[1] + window_start,
        kind="llm",
        metric_key=metric_key,
    )


def _item(
    card: Flashcard,
    status: ResultStatus,
    *,
    evidence: tuple[EvidenceSpan, ...] = (),
    show: bool = False,
    note: str | None = None,
    judge_raw: str | None = None,
) -> CardResult:
    return CardResult(
        card_id=card.id,
        card_version=card.version,
        metric_name=card.measure,
        status=status,
        method="llm",
        evidence=evidence,
        show=show,
        note=note or None,
        judge_raw=judge_raw,
    )


def _quoted(evidence: str, window_text: str) -> bool:
    """A verbatim quote of at most 20 words."""
    return (
        bool(evidence)
        and len(evidence.split()) <= 20
        and quote_span(evidence, window_text) is not None
    )


class CardAssessor:
    def __init__(self, llm: LLM, examples: ExampleSource) -> None:
        self._llm = llm
        self._examples = examples

    def assess_retrieved(
        self,
        turns: tuple[str, ...],
        cards: Sequence[Flashcard],
        source: CardSource,
    ) -> dict[str, CardResult]:
        by_id = {c.id: c for c in cards}
        rows: dict[str, list[VerdictRow]] = {}
        best: dict[str, float] = {}
        for window_text, wstart in pack_windows(turns):
            if len(window_text.split()) < MIN_WINDOW_WORDS:
                continue
            hits = [
                (by_id[hit.id], score)
                for hit, score in source.search(window_text, k=OVERFETCH)
                if hit.id in by_id
            ][:RETRIEVED_K]
            for card, score in hits:
                best[card.id] = max(score, best.get(card.id, score))
                row = self._call_single(window_text, wstart, card)
                rows.setdefault(card.id, []).append(row)
        out: dict[str, CardResult] = {}
        for cid, card_rows in rows.items():
            item = self._one_card(by_id[cid], card_rows)
            note = f"fiszka wybrana przez wyszukiwanie (podobieństwo {best[cid]:.2f})"
            if item.note:
                note = f"{item.note} ({note})"
            out[cid] = item.model_copy(update={"note": note})
        return out

    def _call_single(
        self, window_text: str, window_start: int, card: Flashcard
    ) -> VerdictRow:
        entry: dict[str, object] = {
            "feature": card.feature,
            "measure": card.measure,
            "direction": card.direction,
            "description": card.description,
            "source_quotes": [q for q in card.quotes if q.strip()][:2],
        }
        snippets = self._examples.snippets(window_text, card=card, k=3)
        if snippets:
            entry["examples"] = [{"label": s.label, "text": s.text} for s in snippets]
        prompt = (
            f"<flashcard>\n{json.dumps(entry, ensure_ascii=False, indent=1)}\n"
            f"</flashcard>\n\n<text>\n{window_text}\n</text>"
        )
        raw = self._llm.ask(prompt, SINGLE_SYSTEM, disable_thinking=False)
        payload = json.loads(extract_json_content(raw))
        evidence = str(payload.get("evidence", ""))
        reason = str(payload.get("reason", ""))
        if DIAGNOSTIC_RE.search(reason):
            reason = NEUTRAL_NOTE
        if payload.get("verdict") == "present" and _quoted(evidence, window_text):
            span = span_for_quote(
                window_text, window_start, evidence, card.metric_id or ""
            )
            return VerdictRow("present", reason, span, raw)
        return VerdictRow("absent", reason, None, raw)

    def _one_card(self, card: Flashcard, rows: list[VerdictRow]) -> CardResult:
        presents = [r for r in rows if r.verdict == "present"]
        if presents:
            spans = tuple(s for r in presents if (s := r.span) is not None)
            first = presents[0]
            return _item(
                card,
                "deviation",
                evidence=spans,
                show=True,
                note=first.reason,
                judge_raw=first.raw,
            )
        return _item(card, "in_range", note=rows[0].reason)
