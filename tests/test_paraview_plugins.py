"""Run the checks of the ParaView plugins with ParaView's ``pvpython``.

The plugins import ParaView modules, so they are checked by scripts in
``tests/paraview`` that run under ``pvpython``, one process per script. The tests are
skipped when no ``pvpython`` is found: set ``PVPYTHON`` to its path, put it on the
``PATH``, or install ParaView in ``/Applications`` on macOS.
"""

from __future__ import annotations

import ast
import glob
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).parent / "paraview"
ROOT = Path(__file__).parents[1]


def _pvpython() -> str | None:
    found = os.environ.get("PVPYTHON") or shutil.which("pvpython")
    if found:
        return found
    apps = sorted(glob.glob("/Applications/ParaView*.app/Contents/bin/pvpython"))
    return apps[-1] if apps else None


PVPYTHON = _pvpython()


def _checks(script: str) -> list[str]:
    """Names of the functions of *script* marked ``@check``."""
    tree = ast.parse((SCRIPTS / script).read_text())
    return [
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and any(
            isinstance(d, ast.Name) and d.id == "check" for d in node.decorator_list
        )
    ]


_RESULTS: dict[str, dict[str, str]] = {}


def _results(script: str, tmp_path_factory: pytest.TempPathFactory) -> dict[str, str]:
    """Run every check of *script* once, and return the result of each."""
    if script not in _RESULTS:
        out = tmp_path_factory.mktemp(Path(script).stem)
        env = {**os.environ, "TECIO_PYTHONPATH": str(ROOT)}
        proc = subprocess.run(
            [PVPYTHON, str(SCRIPTS / script), str(out)],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
            check=False,
        )
        lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULTS ")]
        if not lines:
            pytest.fail(
                f"{script} exited with {proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
            )
        _RESULTS[script] = json.loads(lines[-1].removeprefix("RESULTS "))
    return _RESULTS[script]


pytestmark = pytest.mark.skipif(PVPYTHON is None, reason="pvpython not found")


@pytest.mark.parametrize("name", _checks("writer_checks.py"))
def test_writer(name: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    result = _results("writer_checks.py", tmp_path_factory)[name]
    assert result == "ok", result


@pytest.mark.parametrize("name", _checks("reader_checks.py"))
def test_reader(name: str, tmp_path_factory: pytest.TempPathFactory) -> None:
    result = _results("reader_checks.py", tmp_path_factory)[name]
    assert result == "ok", result
