"""Checks that the `slow` marker splits the suite as intended (block 013).

Each test only asks pytest to *collect* tests (no test runs, nothing is compiled), so these
are fast and belong in the quick check themselves.
"""
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def collect(*args) -> list[str]:
    """Test ids pytest would run with these extra arguments, e.g. ("-m", "not slow")."""
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *args],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout
    return [line for line in out.splitlines() if "::" in line]


def test_slow_marker_is_registered_and_strict():
    options = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]
    assert any(m.startswith("slow:") for m in options["markers"])
    assert "--strict-markers" in options["addopts"]


def test_quick_run_keeps_tests_from_every_file():
    quick_files = {test_id.split("::")[0] for test_id in collect("-m", "not slow")}
    all_files = {f"tests/{p.name}" for p in (ROOT / "tests").glob("test_*.py")}
    assert quick_files == all_files, f"no quick tests left in {sorted(all_files - quick_files)}"


def test_default_run_still_includes_slow_tests():
    everything, quick = collect(), collect("-m", "not slow")
    assert len(everything) > len(quick)
    assert "tests/test_biped.py::test_each_action_moves_its_own_joint" in everything
    assert "tests/test_biped.py::test_each_action_moves_its_own_joint" not in quick
