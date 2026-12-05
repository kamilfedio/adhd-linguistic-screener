from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property
from pathlib import Path

import numpy as np

from adhd_screener.config import Config
from adhd_screener.contracts import (
    AnalysisInput,
    AnalysisProvenance,
    AnalysisReport,
    Flashcard,
    utc_now,
)
from adhd_screener.conversation import Anonymiser, Chatbot
from adhd_screener.infra.anonymiser import NerAnonymiser, RegexAnonymiser
from adhd_screener.infra.embeddings import SentenceTransformerEmbedder, model_id
from adhd_screener.infra.llm import LLMClient
from adhd_screener.infra.sqlite import Database
from adhd_screener.infra.sqlite_examples import SqliteExamples
from adhd_screener.infra.sqlite_jobs import SqliteJobQueue
from adhd_screener.infra.sqlite_repo import SqliteKnowledgeRepo
from adhd_screener.infra.sqlite_reports import SqliteReports
from adhd_screener.infra.sqlite_sessions import SqliteSessions
from adhd_screener.infra.sqlite_vec import SqliteVecStore
from adhd_screener.judge import (
    CandidateJudge,
    CardAssessor,
    Explainer,
    JudgedAnalyzer,
)
from adhd_screener.knowledge import (
    CardIndex,
    DoclingIngestor,
    DocumentRepo,
    Embedder,
    ExampleIndex,
    Extractor,
    FlashcardRepo,
    Ingestor,
    LabelingExtractor,
    PlainTextIngestor,
    Retriever,
)
from adhd_screener.llm import LLM, load_prompt
from adhd_screener.screening import (
    Analyzer,
    HtmlReportRenderer,
    NormAnalyzer,
    ReportRenderer,
    load_norm,
    load_null,
)
from adhd_screener.screening.metrics import METRICS, disfluency_spans
from adhd_screener.services import DocumentChunker, DocumentLoader

MAX_COMPLETION_TOKENS = 8192


@dataclass(frozen=True)
class Services:
    llm: LLM
    ingestor: Ingestor
    extractor: Extractor
    analyzer: Analyzer
    renderer: ReportRenderer
    cards: FlashcardRepo
    documents: DocumentRepo
    index: CardIndex
    config: Config
    jobs: SqliteJobQueue
    anonymiser: Anonymiser
    sessions: SqliteSessions
    chatbot: Chatbot
    reports: SqliteReports
    examples: SqliteExamples
    example_index: ExampleIndex
    judge: JudgedAnalyzer
    disable_thinking: bool = False


def count_candidates(sentence: str) -> int:
    """The code candidates (repeats, repairs) `ExampleStore` stores per sentence."""
    return len(disfluency_spans(sentence))


def _openai_llm(config: Config) -> LLM:
    return LLMClient(
        url=config.open_ai.url,
        api_key=config.open_ai.api_key.get_secret_value(),
        model=config.open_ai.model,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
    )


def _docling_ingestor(config: Config) -> Ingestor:
    return DoclingIngestor(DocumentLoader())


def _plain_text_ingestor(config: Config) -> Ingestor:
    return PlainTextIngestor()


def _labeling_extractor(config: Config, llm: LLM, model: str) -> Extractor:
    return LabelingExtractor(
        llm,
        DocumentChunker(
            max_chars=config.document_chunker.chunk_size,
            overlap_sentences=config.document_chunker.chunk_overlap,
        ),
        model=model,
        disable_thinking=config.extract_rules_step.disable_thinking,
    )


def norm_analyzer(config: Config) -> NormAnalyzer:
    for name, path in (
        ("SCREENING__NORM_PATH", config.screening.norm_path),
        ("SCREENING__NULL_PATH", config.screening.null_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"norm file not found: {path} (set {name})")
    norm = load_norm(config.screening.norm_path)
    null = load_null(config.screening.null_path)
    return NormAnalyzer(METRICS, norm, null)


class LazyNormAnalyzer:
    """Loads the norm files on first use, so extraction never needs them."""

    def __init__(self, config: Config) -> None:
        self._config = config

    @cached_property
    def _analyzer(self) -> NormAnalyzer:
        return norm_analyzer(self._config)

    @property
    def provenance(self) -> AnalysisProvenance:
        return self._analyzer.provenance

    def analyze(
        self, request: AnalysisInput, cards: Sequence[Flashcard]
    ) -> AnalysisReport:
        return self._analyzer.analyze(request, cards)

    def recount(self, report: AnalysisReport) -> AnalysisReport:
        return self._analyzer.recount(report)


def sqlite_repo(
    db_path: Path | str,
    *,
    clock: Callable[[], datetime] = utc_now,
    database: Database | None = None,
) -> SqliteKnowledgeRepo:
    """The SQLite repository.

    `database` (shared with the vector store) replaces opening `db_path`.
    `Database` opens (and creates) the file on the first repo call, not here.
    """
    return SqliteKnowledgeRepo(database or Database(db_path), clock=clock)


class LazyEmbedder:
    """Loads the model on first `embed` or `dim`; `model_id` needs no model."""

    def __init__(self, model_id: str, factory: Callable[[], Embedder]) -> None:
        self._model_id = model_id
        self._factory = factory
        self._embedder: Embedder | None = None

    def _get(self) -> Embedder:
        if self._embedder is None:
            self._embedder = self._factory()
        return self._embedder

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dim(self) -> int:
        return self._get().dim

    def embed(self, texts: Sequence[str], *, query: bool = False) -> np.ndarray:
        return self._get().embed(texts, query=query)


def default_embedder(config: Config) -> Embedder:
    name, prompts = config.embedding.model, config.embedding.prompts
    return LazyEmbedder(
        model_id(name), lambda: SentenceTransformerEmbedder(name, prompts)
    )


INGESTORS: dict[str, Callable[[Config], Ingestor]] = {
    "docling": _docling_ingestor,
    "plain_text": _plain_text_ingestor,
}

ANONYMISERS: dict[str, Callable[[Config], Anonymiser]] = {
    "regex": lambda config: RegexAnonymiser(),
    "ner": lambda config: NerAnonymiser(),
}
JUDGED_KEYS = frozenset(k for k, s in METRICS.items() if s.judged)


def _pick[F](kind: str, adapters: Mapping[str, F], key: str) -> F:
    if key not in adapters:
        raise ValueError(f"Unknown {kind} adapter {key!r}; known: {sorted(adapters)}")
    return adapters[key]


def build(
    config: Config | None = None,
    *,
    llm: LLM | None = None,
    llm_name: str | None = None,
    embedder: Embedder | None = None,
) -> Services:
    """Wire the services from config.

    `llm` replaces the configured model (tests, experiments); provenance then
    names it `llm_name`, or its class name, never the configured model.
    `embedder` replaces the configured one. The repository and the sqlite-vec
    store share one `Database`, opened on first use.
    """
    config = config or Config()
    keys = config.adapters
    if llm is None:
        llm = _openai_llm(config)
        model = config.open_ai.model
    else:
        model = llm_name or type(llm).__name__
    database = Database(config.storage.db_path)
    repo = sqlite_repo(config.storage.db_path, database=database)
    embedder = embedder or default_embedder(config)
    anonymiser = _pick("anonymiser", ANONYMISERS, keys.anonymiser)(config)
    sessions = SqliteSessions(database)
    retriever = Retriever(embedder, SqliteVecStore(database))
    examples = SqliteExamples(database)
    example_index = ExampleIndex(retriever, examples)
    assessor = CardAssessor(llm, example_index)
    inner = LazyNormAnalyzer(config)
    index = CardIndex(retriever, repo)
    judge = JudgedAnalyzer(
        inner,
        CandidateJudge(llm, example_index, JUDGED_KEYS),
        assessor,
        model,
        cards=index,
        explainer=Explainer(llm),
    )
    return Services(
        llm=llm,
        ingestor=_pick("ingestor", INGESTORS, keys.ingestor)(config),
        extractor=_labeling_extractor(config, llm, model),
        analyzer=inner,
        renderer=HtmlReportRenderer(),
        cards=repo,
        documents=repo.documents,
        index=index,
        config=config,
        jobs=SqliteJobQueue(database),
        anonymiser=anonymiser,
        sessions=sessions,
        chatbot=Chatbot(
            llm,
            anonymiser,
            sessions,
            load_prompt("chat_interview"),
            disable_thinking=config.chat.disable_thinking,
        ),
        reports=SqliteReports(database),
        examples=examples,
        example_index=example_index,
        judge=judge,
        disable_thinking=config.extract_rules_step.disable_thinking,
    )
