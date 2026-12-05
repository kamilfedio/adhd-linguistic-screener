"""A small article and the scripted LLM answers that extract flashcards from it."""

from adhd_screener.llm import load_prompt
from tests.fakes import ScriptedLLM
from tests.unit.screening.test_analysis import filler

ARTICLE = """## Introduction

Previous studies found more pauses in ADHD (Smith, 2010).

## Results

Mean length of utterance (MLU) was higher in the ADHD group.
MLU was positively correlated with ADHD symptoms.
MLU was lower in ADHD participants during the second task.
Pauses may be longer in ADHD.
Utterance length in words was higher in the ADHD group.
"""


def statement(quote: str, effect: str, metric_id: str) -> dict[str, str]:
    return {
        "quote": quote,
        "statement_type": "result",
        "effect": effect,
        "scope": "clinical_group",
        "population": "adults",
        "metric_id": metric_id,
    }


INTERVIEW_REPLY = "Dziękuję. Proszę opowiedzieć, jak wygląda Pana zwykły dzień?"
GLOSSARY = {
    "metrics": [
        {
            "id": "MLU",
            "aliases": ["mean length of utterance"],
            "name_pl": "średnia długość wypowiedzi",
            "what_pl": "średnią liczbę słów w wypowiedzi",
            "phenomenon_pl": "długość wypowiedzi",
        },
        {
            "id": "ULW",
            "aliases": ["utterance length in words"],
            "name_pl": "długość wypowiedzi w słowach",
            "what_pl": "liczbę słów",
            "phenomenon_pl": "długość wypowiedzi",
        },
        {
            "id": "pause",
            "aliases": ["pauses"],
            "name_pl": "pauzy",
            "what_pl": "pauzy",
            "phenomenon_pl": "przerwy",
        },
    ]
}
LABELS = {
    "statements": [
        statement(
            "Previous studies found more pauses in ADHD (Smith, 2010).",
            "increased",
            "pause",
        ),
        statement(
            "Mean length of utterance (MLU) was higher in the ADHD group.",
            "increased",
            "MLU",
        ),
        statement(
            "MLU was positively correlated with ADHD symptoms.", "increased", "MLU"
        ),
        statement(
            "MLU was lower in ADHD participants during the second task.",
            "decreased",
            "MLU",
        ),
        statement("Pauses may be longer in ADHD.", "increased", "pause"),
        statement(
            "Utterance length in words was higher in the ADHD group.",
            "increased",
            "ULW",
        ),
        {
            "quote": "A sentence the model made up.",
            "statement_type": "result",
            "effect": "increased",
            "metric_id": "MLU",
        },
    ]
}


def scripted_llm(
    dedup_groups: list[list[int]] | None = None,
    *,
    fail_first: int = 0,
) -> ScriptedLLM:
    """Answers by system prompt, so the test does not depend on call order."""
    return ScriptedLLM(
        {
            load_prompt("flashcards_glossary"): GLOSSARY,
            load_prompt("flashcards_label"): LABELS,
            load_prompt("chat_interview"): INTERVIEW_REPLY,
            load_prompt("flashcards_dedup"): {
                "explanation": "",
                "groups": dedup_groups or [],
            },
            load_prompt("examples_generate"): lambda p: {"text": filler(70)},
        },
        fail_first=fail_first,
    )
