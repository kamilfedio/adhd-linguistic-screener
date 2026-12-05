import json
import re

from adhd_screener.contracts import Flashcard
from adhd_screener.contracts.screening import CardResult
from adhd_screener.llm import LLM, extract_json_content, load_prompt, quote_span

SYSTEM = load_prompt("judge_explain")
MAX_FRAGMENTS = 5
DIAGNOSTIC_RE = re.compile(
    r"diagnoz|rozpozna|świadcz\w* o|wskazuj\w* na adhd|pacjent\w* (ma|cierpi)"
    r"|autor\w* (ma|cierpi)",
    re.IGNORECASE,
)


class Explainer:
    """A clinician-facing note on a code deviation, grounded in the card's source
    quotes; the status is never changed."""

    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    def explain(self, text: str, item: CardResult, card: Flashcard) -> str | None:
        quotes = [q for q in card.quotes if q.strip()]
        if not quotes:
            return None
        entry = {
            "feature": card.feature,
            "measure": card.measure,
            "direction": card.direction,
            "description": card.description,
            "source_quotes": quotes[:3],
        }
        fragments = [text[s.start : s.end] for s in item.evidence][:MAX_FRAGMENTS]
        prompt = (
            f"<flashcard>\n{json.dumps(entry, ensure_ascii=False, indent=1)}\n"
            f"</flashcard>\n\n<fragments>\n"
            f"{json.dumps(fragments, ensure_ascii=False)}\n</fragments>"
        )
        raw = self._llm.ask(prompt, SYSTEM, disable_thinking=False)
        payload = json.loads(extract_json_content(raw))
        explanation = str(payload.get("explanation", "")).strip()
        quote = str(payload.get("quote", "")).strip()
        grounded = quote and any(quote_span(quote, q) is not None for q in quotes)
        if not explanation or not grounded or DIAGNOSTIC_RE.search(explanation):
            return None  # an ungrounded or diagnostic note is dropped
        return f"{explanation} Źródło: „{quote}”"
