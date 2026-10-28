"""One-off batch: extract flashcards from 5 main articles + write review MD."""

from __future__ import annotations

import json
import traceback
from datetime import date
from pathlib import Path

from loguru import logger

from adhd_screener.clients import LLMClient
from adhd_screener.config import Config
from adhd_screener.pipelines.extract import FlashcardPipeline
from adhd_screener.schemas import FlashcardSchema
from adhd_screener.services import DocumentChunker, DocumentLoader

ARTICLES = [
    ("coelho_et_al_2018", "Coelho et al. 2018", Path("data/raw/coelho_et_al_2018.md")),
    ("coelho_et_al_2021", "Coelho et al. 2021", Path("data/raw/coelho_et_al_2021.md")),
    (
        "engelhardt_et_al_2011",
        "Engelhardt et al. 2011",
        Path("data/raw/engelhardt_et_al_2011.md"),
    ),
    ("frontiers_2025", "Frontiers 2025", Path("data/raw/frontiers_2025.md")),
    ("hill_et_al_2025", "Hill et al. 2025", Path("data/raw/hill_et_al_2025.md")),
]

OUT_DIR = Path("data/runs/extraction/review_2026-10-14")
REVIEW_MD = Path("docs/flashcards_review.md")

DIRECTION_PL = {"more": "więcej", "less": "mniej"}


def build_pipeline() -> FlashcardPipeline:
    config = Config()
    return FlashcardPipeline(
        llm=LLMClient(
            url=config.open_ai.url,
            api_key=config.open_ai.api_key.get_secret_value(),
            model=config.open_ai.model,
        ),
        loader=DocumentLoader(
            save_path=config.document_loader.save_path,
            save_raw_path=config.document_loader.raw_path,
        ),
        chunker=DocumentChunker(
            max_chars=config.document_chunker.chunk_size,
            overlap_sentences=config.document_chunker.chunk_overlap,
        ),
        disable_thinking=config.extract_rules_step.disable_thinking,
    )


def format_card(n: int, card: FlashcardSchema) -> str:
    direction = card.direction
    direction_pl = DIRECTION_PL.get(direction, direction)
    attention = "tak" if card.attention_required else "nie"
    quotes = "\n".join(f'  {i}. "{q}"' for i, q in enumerate(card.quotes, 1))
    if not quotes:
        quotes = "  _(brak)_"
    return (
        f"### Fiszka {n}: {card.measure}\n"
        f"- **Cecha (feature):** {card.feature}\n"
        f"- **Kierunek:** {direction} (po polsku: {direction_pl})\n"
        f"- **Populacja:** {card.population}\n"
        f"- **Zakres (scope):** {card.scope}\n"
        f"- **Wymaga uwagi:** {attention}\n"
        f"- **Opis:** {card.description}\n"
        f"- **Fragment źródłowy:** {card.source_fragment}\n"
        f"- **Cytaty z artykułu:**\n"
        f"{quotes}\n"
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = build_pipeline()

    results: list[tuple[str, str, Path, list[FlashcardSchema], str | None]] = []

    for slug, title, path in ARTICLES:
        logger.info("=== Starting {} ({}) ===", title, path)
        out_jsonl = OUT_DIR / f"{slug}.jsonl"
        try:
            cards = pipeline.run(path).flashcards
            lines = [c.model_dump_json() for c in cards]
            out_jsonl.write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
            )
            # also dump a small status sidecar
            (OUT_DIR / f"{slug}.status.json").write_text(
                json.dumps(
                    {"ok": True, "count": len(cards), "error": None},
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            results.append((slug, title, path, cards, None))
            logger.info("=== Done {} -> {} flashcards ===", title, len(cards))
        except Exception as exc:  # noqa: BLE001 — continue other articles
            err = f"{type(exc).__name__}: {exc}"
            logger.exception("=== FAILED {} ===", title)
            (OUT_DIR / f"{slug}.status.json").write_text(
                json.dumps(
                    {
                        "ok": False,
                        "count": 0,
                        "error": err,
                        "traceback": traceback.format_exc(),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            results.append((slug, title, path, [], err))

    today = date.today().isoformat()
    parts: list[str] = [
        "# Przegląd wyekstrahowanych fiszek\n",
        "Ten plik zawiera fiszki wiedzy wygenerowane automatycznie przez pipeline "
        "`adhd_screener.pipelines.extract` (FlashcardPipeline) na podstawie pięciu "
        f"głównych artykułów z `data/raw/`. Data uruchomienia: **{today}**. "
        "Model: ustawiony w `.env` (OPEN_AI__). "
        "Celem jest weryfikacja poprawności wyekstrahowanej wiedzy przez osobę "
        "niemerytorycznie-techniczną — proszę sprawdzić, czy opisy, kierunki i cytaty "
        "odpowiadają treści artykułów.\n",
    ]

    for i, (_slug, title, path, cards, err) in enumerate(results, 1):
        parts.append(f"## {i}. {title}\n")
        parts.append(f"Plik źródłowy: `{path.as_posix()}`\n")
        if err:
            parts.append("Liczba fiszek: 0\n")
            parts.append(f"**Błąd ekstrakcji:** {err}\n")
            continue
        parts.append(f"Liczba fiszek: {len(cards)}\n")
        if not cards:
            parts.append(
                "Artykuł nie zwrócił żadnych fiszek. "
                "Może to być przegląd literatury (review) — pipeline filtruje wtedy "
                "wyniki jako niebędące własnymi wynikami empirycznymi — albo "
                "żadne stwierdzenie nie przeszło filtrów jakości.\n"
            )
            continue
        for n, card in enumerate(cards, 1):
            parts.append(format_card(n, card))

    REVIEW_MD.parent.mkdir(parents=True, exist_ok=True)
    REVIEW_MD.write_text("\n".join(parts).rstrip() + "\n", encoding="utf-8")
    logger.info("Wrote review: {}", REVIEW_MD.resolve())

    summary = {
        "review_md": str(REVIEW_MD.resolve()),
        "articles": [
            {
                "slug": slug,
                "title": title,
                "path": path.as_posix(),
                "count": len(cards),
                "error": err,
            }
            for slug, title, path, cards, err in results
        ],
    }
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
