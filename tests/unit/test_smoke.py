import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("module", ["extract_cli", "load_document_cli"])
def test_cli_modules_answer_help_without_side_effects(
    module: str, tmp_path: Path
) -> None:
    out = subprocess.run(  # noqa: S603 (fixed argv, our own module)
        [sys.executable, "-m", f"adhd_screener.app.{module}", "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
        env={**os.environ, "STORAGE__DB_PATH": str(tmp_path / "x.db")},
    )
    assert out.returncode == 0, out.stderr
    assert "usage" in out.stdout
    assert not (tmp_path / "x.db").exists()
