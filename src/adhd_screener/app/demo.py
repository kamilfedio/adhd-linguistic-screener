import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from adhd_screener.app.bootstrap import Services, build
from adhd_screener.app.sessions import close_session
from adhd_screener.app.worker import run_once
from adhd_screener.config import ROOT, Config
from adhd_screener.contracts import (
    Example,
    ExampleLabel,
    Flashcard,
    Population,
)
from adhd_screener.knowledge import Embedder
from adhd_screener.knowledge.seed import SEED_PROVENANCE, review_cards, seed
from adhd_screener.llm import extract_json_content, load_prompt
from adhd_screener.screening.matching import card_key

CSV = ROOT / "docs" / "flashcards_review.csv"
MODEL = "demo-scripted"
ACTOR = "seed"
GREETING = "Dzień dobry. Jak wyglądał Twój ostatni weekend? Chętnie posłucham."
QUESTIONS = (
    "Dziękuję. Jak wygląda Twój zwykły dzień, od rana do wieczora?",
    "A co najczęściej sprawia Ci trudność w ciągu dnia?",
    "Rozumiem. Czy chcesz dodać coś jeszcze, zanim skończymy?",
)


@dataclass(frozen=True)
class Chat:
    code: str
    population: Population
    turns: tuple[str, ...]


CLOSED = (
    Chat(
        "DEMO-001",
        "adult",
        (
            "Zwykle wstaję około szóstej, robię kawę i przeglądam wiadomości, zanim "
            "ktokolwiek inny w domu się obudzi. Potem odprowadzam córkę do szkoły i "
            "jadę tramwajem do biura, gdzie zajmuję się głównie rozliczeniami oraz "
            "korespondencją z klientami z różnych miast.",
            "W pracy najbardziej lubię poranki, kiedy w biurze panuje cisza i mogę "
            "spokojnie dokończyć zaległe faktury. Po południu zaczynają się spotkania, "
            "które często ciągną się dłużej, niż zakładaliśmy w kalendarzu, więc "
            "wracam do domu dopiero pod wieczór.",
            "Wieczorem gotuję kolację, pomagam w lekcjach i próbuję wygospodarować "
            "chwilę na książkę. Najtrudniej jest mi utrzymać plan, bo niemal każdego "
            "dnia pojawia się jakaś nieprzewidziana sprawa, która przesuwa wszystko "
            "o godzinę albo dwie.",
        ),
    ),
    Chat(
        "DEMO-002",
        "adult",
        (
            "No wiesz, ja, ja zawsze mam problem z tym, że zaczynam jedną rzecz i, i "
            "zaraz biorę się za drugą. Wczoraj miałem posprzątać biurko, biurko, ale "
            "najpierw odpisałem na maile, no, na maile, a potem zacząłem szukać "
            "dokumentu, dokumentu, którego i tak nie znalazłem.",
            "To znaczy, w pracy jest podobnie, podobnie jak w domu. Znaczy, "
            "umawiam się na spotkanie, spotkanie, a potem zapominam, że w ogóle "
            "je zaplanowałem, i dopiero kolega, kolega z działu mi przypomina, że "
            "wszyscy już czekają w sali.",
            "Wieczorem chcę odpocząć, ale ciągle wracam myślami do rzeczy, "
            "których nie skończyłem. Ciągle, ciągle coś mi wypada z głowy, więc "
            "zapisuję sobie wszystko na karteczkach, a karteczek jest tyle, że "
            "sam się w nich gubię.",
        ),
    ),
    Chat(
        "DEMO-003",
        "kids",
        (
            "Lubię grać w piłkę z kolegami po lekcjach. W szkole najbardziej lubię "
            "wychowanie fizyczne i plastykę, ale matematyka jest nudna.",
            "Czasem nie słyszę, co mówi pani, bo patrzę przez okno. Potem nie "
            "wiem, co jest do zrobienia, i muszę pytać kolegę z ławki.",
            "W domu mam psa. Chodzę z nim na spacer, a potem gram na komputerze, "
            "dopóki mama nie zawoła mnie na kolację.",
        ),
    ),
)
IN_PROGRESS = Chat(
    "DEMO-004",
    "adult",
    (
        "Mam trzydzieści kilka lat i od jakiegoś czasu trudno mi skupić się na "
        "jednym zadaniu, więc namówiono mnie na tę rozmowę.",
        "Najczęściej gubię wątek podczas długich spotkań, kiedy ktoś mówi dłużej "
        "niż kilka minut, a ja zaczynam myśleć o czymś zupełnie innym.",
    ),
)
STUCK = Chat(
    "DEMO-007",
    "adult",
    ("Zaczęłam tę rozmowę, ale musiałam ją przerwać i już do niej nie wróciłam.",),
)

EXAMPLES: tuple[tuple[str, ExampleLabel, str], ...] = (
    (
        "repetitions_per100",
        "present",
        "No wiesz, ja ja ciągle zapominam, że że miałem zadzwonić do lekarza.",
    ),
    (
        "repetitions_per100",
        "present",
        "Poszliśmy do sklepu, do sklepu, bo bo nie było już chleba w domu.",
    ),
    (
        "repetitions_per100",
        "absent",
        "Wczoraj zapomniałem zadzwonić do lekarza, więc zrobiłem to dzisiaj rano.",
    ),
    (
        "repetitions_per100",
        "absent",
        "Tak, tak, oczywiście, że przyjdę na spotkanie w poniedziałek.",
    ),
    (
        "disfluencies_per100",
        "present",
        "Pojechałem do, to znaczy poszedłem do urzędu załatwić tę sprawę.",
    ),
    (
        "disfluencies_per100",
        "present",
        "Napisałem do niej, znaczy zadzwoniłem do niej, ale nie odebrała.",
    ),
    (
        "disfluencies_per100",
        "absent",
        "Pojechałem do urzędu, żeby załatwić sprawę przed końcem miesiąca.",
    ),
    (
        "disfluencies_per100",
        "absent",
        "Zadzwoniłem do niej wczoraj wieczorem, ale nie odebrała telefonu.",
    ),
)
PROPOSED_EXAMPLES: tuple[tuple[ExampleLabel, str], ...] = (
    (
        "present",
        "Musiałem, musiałem jeszcze dziś oddać raport, raport dla szefa, ale "
        "najpierw, no, najpierw zacząłem sprzątać biurko i i nie wiem, kiedy "
        "minęły dwie godziny. Potem znów, znów wróciłem do tego samego tematu.",
    ),
    (
        "absent",
        "Musiałem jeszcze dziś oddać raport dla szefa, więc od razu usiadłem do "
        "pracy i skończyłem go przed obiadem. Potem posprzątałem biurko, zjadłem "
        "obiad i wróciłem do bieżących spraw, które czekały od poniedziałku.",
    ),
)

PROPOSED_CARDS: tuple[Flashcard, ...] = (
    Flashcard(
        id="tangentiality",
        measure="dygresyjność wypowiedzi (tangentiality)",
        feature="zbaczanie z tematu",
        direction="more",
        population="adult",
        description=(
            "Mierzono, jak często wypowiedź odbiega od zadanego tematu. "
            "Wartość była wyższa w grupie z ADHD niż w grupie kontrolnej."
        ),
        quotes=("Karta demonstracyjna.",),
        provenance=SEED_PROVENANCE,
    ),
    Flashcard(
        id="sentence_length",
        measure="średnia długość zdania (mean_sentence_length)",
        feature="długość zdań",
        direction="less",
        population="kids",
        description=(
            "Mierzono średnią liczbę słów w zdaniu. "
            "Wartość była niższa w grupie z ADHD niż w grupie kontrolnej."
        ),
        quotes=("Karta demonstracyjna.",),
        provenance=SEED_PROVENANCE,
    ),
)


class DemoLLM:
    """The only model of the seed: fixed answers, no network, no tokens."""

    def __init__(self) -> None:
        self.chat = load_prompt("chat_interview")
        self.candidates = load_prompt("judge_candidates")
        self.single = load_prompt("judge_card_single")
        self.explain = load_prompt("judge_explain")

    def ask(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.0,
        model: str | None = None,
        max_completion_tokens: int | None = None,
        disable_thinking: bool = True,
    ) -> str:
        if system_prompt == self.chat:
            asked = sum(line.startswith("Pacjent:") for line in prompt.splitlines())
            return QUESTIONS[min(asked, len(QUESTIONS)) - 1]
        if system_prompt == self.candidates:
            listing = _between(prompt, "candidates")
            return json.dumps(
                {
                    "candidates": [
                        {"id": c["id"], "quote": c["fragment"], "verdict": "confirm"}
                        for c in listing
                    ]
                }
            )
        if system_prompt == self.single:
            reason = "Demo: skryptowy model oceniający, bez prawdziwego modelu."
            return json.dumps({"evidence": "", "reason": reason, "verdict": "absent"})
        if system_prompt == self.explain:
            card = json.loads(prompt.split("<flashcard>")[1].split("</flashcard>")[0])
            return json.dumps(
                {
                    "explanation": "Demo: objaśnienie skryptowe, bez modelu.",
                    "quote": card["source_quotes"][0],
                }
            )
        raise KeyError("DemoLLM answers the chat and the judge only")


def _between(prompt: str, tag: str) -> list[dict[str, str]]:
    body = prompt.split(f"<{tag}>")[1].split(f"</{tag}>")[0]
    return json.loads(extract_json_content(body))


@dataclass(frozen=True)
class DemoSummary:
    accepted_cards: int
    proposed_cards: int
    documents: int
    examples: int
    proposed_examples: int
    sessions: int
    reports: int
    judge_waiting: int
    active_link: str  # `/p#t=<token>`, shown once


def demo_config(db_path: Path) -> Config:
    config = Config()
    # The demo is SQLite with sqlite-vec; the regex anonymiser is enough for
    # invented text and loads no NER model.
    adapters = config.adapters.model_copy(
        update={
            "repo": "sqlite",
            "vector_store": "sqlite_vec",
            "anonymiser": "regex",
            "ingestor": "plain_text",
        }
    )
    storage = config.storage.model_copy(update={"db_path": db_path})
    return config.model_copy(update={"adapters": adapters, "storage": storage})


def _files(db_path: Path) -> list[Path]:
    return [Path(f"{db_path}{suffix}") for suffix in ("", "-wal", "-shm")]


def _seed_knowledge(services: Services, csv_path: Path) -> None:
    seed(services.cards, services.documents, review_cards(csv_path))
    services.index.reindex_all()
    document = services.documents.list()[0]
    for card in PROPOSED_CARDS:
        services.cards.add(card, actor=ACTOR, document=document)


def _seed_examples(services: Services) -> None:
    for n, (key, label, text) in enumerate(EXAMPLES):
        example = Example(
            id=f"demo-{n}", metric_key=key, text=text, label=label, status="accepted"
        )
        services.examples.add(example)
        services.example_index.index(example)
    card = next(
        c for c in services.cards.list("accepted") if c.metric_id == "repetitions"
    )
    for label, text in PROPOSED_EXAMPLES:
        services.examples.add(
            Example(
                id=f"demo-{card.id}-{label}",
                card_id=card.id,
                card_version=card.version,
                metric_key=card_key(card),
                text=text,
                label=label,
            )
        )


def _consented(services: Services, chat: Chat, expires_at: datetime) -> str:
    session, _ = services.sessions.create(chat.code, chat.population, expires_at)
    services.sessions.consent(session.id)
    services.sessions.add_turn(session.id, "assistant", GREETING)
    for text in chat.turns:
        services.chatbot.reply(session.id, text)
    return session.id


def _drain(services: Services, jobs: int) -> None:
    for _ in range(jobs):
        if not run_once(services):
            raise RuntimeError("the demo expected a queued job")


def _seed_sessions(services: Services, now: datetime) -> str:
    soon = now + timedelta(days=3)
    # Closed and judged: analyse (rev 1), then judge (rev 2).
    for chat in CLOSED[:-1]:
        close_session(services, _consented(services, chat, soon))
        _drain(services, 2)
    # The last one stays waiting for the judge: its job is queued, not run.
    close_session(services, _consented(services, CLOSED[-1], soon))
    _drain(services, 1)
    _consented(services, IN_PROGRESS, soon)
    _consented(services, STUCK, now - timedelta(days=1))
    services.sessions.create("DEMO-006", "adult", now - timedelta(days=2))
    _, token = services.sessions.create(
        "DEMO-005", "adult", soon, note="Link demonstracyjny, jeszcze nieużyty."
    )
    return f"/p#t={token}"


def summarise(services: Services, active_link: str = "") -> DemoSummary:
    sessions = services.sessions.list()
    revisions = {s.id: services.reports.list(s.id) for s in sessions}
    judged = sum(
        services.reports.get(sid, revs[-1]).provenance.judge_pass is not None
        for sid, revs in revisions.items()
        if revs
    )
    examples = services.examples.list()
    return DemoSummary(
        accepted_cards=len(services.cards.list("accepted")),
        proposed_cards=len(services.cards.list("proposed")),
        documents=len(services.documents.list()),
        examples=sum(e.status == "accepted" for e in examples),
        proposed_examples=sum(e.status == "proposed" for e in examples),
        sessions=len(sessions),
        reports=sum(len(revs) for revs in revisions.values()),
        judge_waiting=sum(1 for revs in revisions.values() if revs) - judged,
        active_link=active_link,
    )


def seed_demo(
    db_path: Path,
    *,
    csv_path: Path = CSV,
    embedder: Embedder | None = None,
    force: bool = False,
    now: datetime | None = None,
) -> DemoSummary:

    db_path = Path(db_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"{csv_path} is missing (docs/ is local only); pass --csv with the "
            "reviewed cards"
        )
    if force:
        for path in _files(db_path):
            path.unlink(missing_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    services = build(
        demo_config(db_path), llm=DemoLLM(), llm_name=MODEL, embedder=embedder
    )
    if services.documents.list() or services.cards.list() or services.sessions.list():
        raise FileExistsError(f"{db_path} already holds data; pass --force")
    _seed_knowledge(services, csv_path)
    _seed_examples(services)
    link = _seed_sessions(services, now or datetime.now(UTC))
    return summarise(services, link)
