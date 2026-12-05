from pathlib import Path

import pytest

from adhd_screener.app import bootstrap
from adhd_screener.app.bootstrap import (
    LazyEmbedder,
    Services,
    build,
    norm_analyzer,
)
from adhd_screener.config import (
    AdaptersConfig,
    Config,
    StorageConfig,
)
from adhd_screener.contracts import AnalysisInput
from adhd_screener.infra.llm import LLMClient
from adhd_screener.infra.sqlite_repo import SqliteKnowledgeRepo
from adhd_screener.infra.sqlite_vec import SqliteVecStore
from adhd_screener.knowledge import (
    DoclingIngestor,
    LabelingExtractor,
    PlainTextIngestor,
)
from adhd_screener.screening import NormAnalyzer
from adhd_screener.services import DocumentLoader, document_loader
from adhd_screener.ui.backend import Backend
from tests.extraction_script import ARTICLE, scripted_llm

# the autouse `no_real_embedder` fixture replaces `default_embedder`; keep the real one
REAL_DEFAULT_EMBEDDER = bootstrap.default_embedder

pytestmark = pytest.mark.unit


class FakeConverter:
    def __init__(self, **_kwargs: object) -> None:
        pass


@pytest.fixture(autouse=True)
def no_real_docling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(DocumentLoader, "_get_format_options", staticmethod(lambda: {}))
    monkeypatch.setattr(document_loader, "DocumentConverter", FakeConverter)


@pytest.fixture
def config(clean_env: None, tmp_path: Path) -> Config:
    """Defaults only: no `.env`, no developer environment."""
    return Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        storage=StorageConfig(db_path=tmp_path / "app.db"),
    )


@pytest.fixture
def article(tmp_path: Path) -> Path:
    path = tmp_path / "article.txt"
    path.write_text(ARTICLE, encoding="utf-8")
    return path


def test_build_wires_the_default_adapters(config: Config) -> None:
    services = build(config)

    assert isinstance(services.llm, LLMClient)  # constructed, never called
    assert isinstance(services.ingestor, DoclingIngestor)
    assert isinstance(services.extractor, LabelingExtractor)
    assert services.extractor.provenance.model == "mlx-community/gemma-4-e4b-it-4bit"
    assert isinstance(services.cards, SqliteKnowledgeRepo)
    assert services.documents is services.cards.documents
    assert services.disable_thinking is False


def test_the_sqlite_repo_creates_no_file_until_first_use(
    config: Config, tmp_path: Path
) -> None:
    path = tmp_path / "nested" / "app.db"
    config = config.model_copy(
        update={
            "adapters": AdaptersConfig(),
            "storage": StorageConfig(db_path=path),
        }
    )
    services = build(config, llm=scripted_llm())
    assert not path.parent.exists()
    assert services.cards.list() == []
    assert path.is_file()


def test_an_injected_llm_is_named_in_provenance_not_the_config_model(
    config: Config,
) -> None:
    assert build(config, llm=scripted_llm()).extractor.provenance.model == (
        "ScriptedLLM"
    )
    named = build(config, llm=scripted_llm(), llm_name="gemma4:12b")
    assert named.extractor.provenance.model == "gemma4:12b"


def test_build_picks_adapters_by_config_key(config: Config) -> None:
    config = config.model_copy(
        update={"adapters": AdaptersConfig(ingestor="plain_text")}
    )
    assert isinstance(build(config, llm=scripted_llm()).ingestor, PlainTextIngestor)


@pytest.mark.parametrize("port", ["ingestor", "anonymiser"])
def test_unknown_adapter_key_names_the_options(config: Config, port: str) -> None:
    config = config.model_copy(
        update={"adapters": AdaptersConfig.model_validate({port: "nope"})}
    )
    with pytest.raises(ValueError, match=f"Unknown {port} adapter 'nope'"):
        build(config)


def test_backend_saves_extracted_cards_under_their_contract_ids(
    config: Config, article: Path
) -> None:
    services: Services = build(config, llm=scripted_llm())
    backend = Backend(services)

    result = backend.extract(article)

    assert result.error is None
    expected = build(config, llm=scripted_llm())
    cards = expected.extractor.extract(expected.ingestor.ingest(article))
    assert [c.id for c in result.flashcards] == [c.id for c in cards]
    assert [c.measure for c in result.flashcards] == [c.measure for c in cards]
    assert {c.status for c in result.flashcards} == {"staged"}
    assert backend.cards() == result.flashcards


def test_build_wires_the_norm_analyzer_and_the_norm_files_exist(
    config: Config,
) -> None:
    assert config.screening.norm_path.is_file()
    assert config.screening.null_path.is_file()
    analyzer = build(config, llm=scripted_llm()).analyzer
    assert analyzer.provenance == norm_analyzer(config).provenance
    assert isinstance(norm_analyzer(config), NormAnalyzer)


def test_the_analyzer_is_built_on_first_use(config: Config, tmp_path: Path) -> None:
    missing = config.screening.model_copy(update={"norm_path": tmp_path / "no.json"})
    services = build(
        config.model_copy(update={"screening": missing}), llm=scripted_llm()
    )
    request = AnalysisInput(patient_turns=("tekst",))
    with pytest.raises(FileNotFoundError, match="SCREENING__NORM_PATH"):
        services.analyzer.analyze(request, [])


def test_the_default_index_loads_no_model_and_opens_no_file(
    config: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[str] = []

    class NoModel:  # records a model load instead of loading one
        def __init__(self, model: str, prompts: object = None) -> None:
            built.append(model)

        @property
        def dim(self) -> int:
            return 2

    monkeypatch.setattr(bootstrap, "default_embedder", REAL_DEFAULT_EMBEDDER)
    monkeypatch.setattr(bootstrap, "SentenceTransformerEmbedder", NoModel)
    adapters = config.adapters.model_copy(update={"repo": "sqlite"})  # the default
    services = build(
        config.model_copy(update={"adapters": adapters}), llm=scripted_llm()
    )

    embedder = services.index.retriever.embedder
    assert isinstance(embedder, LazyEmbedder)
    assert embedder.model_id.startswith("OPI-PIB/PolDense-400M@")
    assert isinstance(services.index.retriever.store, SqliteVecStore)
    assert built == []
    assert not (tmp_path / "app.db").exists()
    assert embedder.dim == 2  # the first use builds it
    assert built == ["OPI-PIB/PolDense-400M"]
