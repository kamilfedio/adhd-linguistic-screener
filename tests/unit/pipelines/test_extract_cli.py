from pathlib import Path

import pytest

from adhd_screener.app import extract_cli
from adhd_screener.config import Config, StorageConfig
from tests.fakes import ScriptedLLM

pytestmark = pytest.mark.unit


def test_the_output_folder_is_created_before_any_llm_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = Config(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        storage=StorageConfig(db_path=tmp_path / "app.db"),
    )
    monkeypatch.setattr(extract_cli, "Config", lambda: config)
    article = tmp_path / "a.md"
    article.write_text("## Results\n\nMLU was higher in ADHD.\n")
    output = tmp_path / "missing" / "dir" / "cards.jsonl"
    llm = ScriptedLLM()  # any ask raises KeyError: the run fails before the file

    with pytest.raises(KeyError):
        extract_cli.main(["--path", str(article), "--output", str(output)], llm=llm)

    assert llm.ask_count == 1
    assert output.parent.is_dir()
