from pathlib import Path

import pytest

from adhd_screener.config import Config

pytestmark = pytest.mark.unit


def config() -> Config:
    return Config(_env_file=None)  # pyright: ignore[reportCallIssue]


def test_bare_variables_do_not_pick_adapters_or_models(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key, value in {
        "INGESTOR": "plain_text",
        "MODEL": "bare-model",
        "URL": "http://bare",
        "CHUNK_SIZE": "1",
        "DISABLE_THINKING": "true",
    }.items():
        monkeypatch.setenv(key, value)

    loaded = config()

    assert loaded.adapters.ingestor == "docling"
    assert loaded.open_ai.model == "mlx-community/gemma-4-e4b-it-4bit"
    assert loaded.open_ai.url == "http://127.0.0.1:8080/"
    assert loaded.embedding.model == "OPI-PIB/PolDense-400M"
    assert loaded.document_chunker.chunk_size == 3000
    assert loaded.extract_rules_step.disable_thinking is False


def test_prefixed_variables_set_values(
    clean_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ADAPTERS__INGESTOR", "plain_text")
    monkeypatch.setenv("OPEN_AI__MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPEN_AI__API_KEY", "sk-test")
    monkeypatch.setenv("EXTRACT_RULES_STEP__DISABLE_THINKING", "true")

    loaded = config()

    assert loaded.adapters.ingestor == "plain_text"
    assert loaded.adapters.anonymiser == "ner"  # other fields keep their defaults
    assert loaded.open_ai.model == "gpt-4o-mini"
    assert loaded.open_ai.api_key.get_secret_value() == "sk-test"
    assert loaded.open_ai.url == "http://127.0.0.1:8080/"
    assert loaded.extract_rules_step.disable_thinking is True


def test_dotenv_uses_the_same_prefixes(clean_env: None, tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("INGESTOR=plain_text\nADAPTERS__ANONYMISER=regex\n")

    loaded = Config(_env_file=env)  # pyright: ignore[reportCallIssue]

    assert loaded.adapters.ingestor == "docling"
    assert loaded.adapters.anonymiser == "regex"


def test_the_env_file_is_read_from_the_repository_root_not_the_cwd() -> None:
    from adhd_screener.config import ROOT

    assert Config.model_config.get("env_file") == ROOT / ".env"
    assert (ROOT / "pyproject.toml").is_file()
