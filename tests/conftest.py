import os
from collections.abc import Callable
from pathlib import Path

import pytest

from adhd_screener.app import bootstrap
from tests.fakes import HashEmbedder
from tests.fakes import deterministic_embedding as _deterministic_embedding

EmbeddingFn = Callable[[str], list[float]]


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    slow_skip = pytest.mark.skip(reason="set RUN_SLOW_TESTS=1 to run slow tests")

    run_slow = os.getenv("RUN_SLOW_TESTS") == "1"

    for item in items:
        if "slow" in item.keywords and not run_slow:
            item.add_marker(slow_skip)


@pytest.fixture
def deterministic_embedding() -> EmbeddingFn:
    return _deterministic_embedding


CONFIG_ENV_PREFIXES = (
    "OPEN_AI__",
    "EMBEDDING__",
    "DOCUMENT_CHUNKER__",
    "EXTRACT_RULES_STEP__",
    "ADAPTERS__",
    "SCREENING__",
    "STORAGE__",
    "API__",
)


def _test_storage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # Tests never open `data/app.db`: every test gets its own tmp file.
    monkeypatch.setenv("STORAGE__DB_PATH", str(tmp_path / "app.db"))


@pytest.fixture(autouse=True)
def test_storage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _test_storage(monkeypatch, tmp_path)


@pytest.fixture(autouse=True)
def no_real_embedder(monkeypatch: pytest.MonkeyPatch) -> None:
    """No test loads PolDense: the configured embedder is the hash fake (the
    sqlite-vec store then writes to the tmp `STORAGE__DB_PATH`)."""
    monkeypatch.setattr(bootstrap, "default_embedder", lambda config: HashEmbedder())


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Remove every variable `Config` reads, so a test sees only what it sets.

    The test storage defaults are set again.
    """
    for key in list(os.environ):
        if key.startswith(CONFIG_ENV_PREFIXES):
            monkeypatch.delenv(key)
    _test_storage(monkeypatch, tmp_path)


@pytest.fixture(autouse=True)
def no_real_anonymiser(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(bootstrap.ANONYMISERS, "ner", bootstrap.ANONYMISERS["regex"])
