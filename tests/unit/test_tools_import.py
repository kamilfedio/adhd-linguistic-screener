"""The tools import from the real module paths (the shims are gone).

Modules with a `__main__` guard are imported for real, in a subprocess, so a
broken import fails the test without running the tool.
"""

import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
MODULES = sorted(TOOLS.glob("*.py"))
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.py"))


def has_main_guard(path: Path) -> bool:
    return "\nif __name__ == " in path.read_text()


def package_imports(path: Path) -> list[tuple[str, str | None]]:
    out: list[tuple[str, str | None]] = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith("adhd_screener"):
                out += [(node.module, a.name) for a in node.names]
        elif isinstance(node, ast.Import):
            out += [(a.name, None) for a in node.names if a.name.startswith("adhd")]
    return out


def test_package_imports_of_every_tool_and_notebook_resolve() -> None:
    broken: list[str] = []
    for path in [*MODULES, *NOTEBOOKS]:
        for module, name in package_imports(path):
            try:
                imported = importlib.import_module(module)
                if name is not None and not hasattr(imported, name):
                    importlib.import_module(f"{module}.{name}")
            except ImportError as e:
                broken.append(f"{path.name}: {e}")
    assert broken == []


def test_guarded_tools_import_without_running_main() -> None:
    guarded = [p for p in MODULES if has_main_guard(p)]
    dirs = sorted({str(p.parent) for p in guarded})
    code = (
        "import importlib, sys\n"
        f"sys.path[:0] = {dirs!r}\n"
        f"for name in {[p.stem for p in guarded]!r}:\n"
        "    importlib.import_module(name)\n"
    )
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout == ""
