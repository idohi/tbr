"""Contract tests for the code-quality tool configuration.

Contributors, tox, pre-commit and CI must apply the same checks, otherwise a
change can pass one and fail another. That covers the Ruff version, because
rule sets differ between versions, and the files Black formats.
"""

import re
import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _read(relative_path: str) -> str:
    """Read a repository file, skipping when it is not part of this checkout."""
    path = REPOSITORY_ROOT / relative_path
    if not path.is_file():
        pytest.skip(f"{relative_path} is not part of this checkout")
    return path.read_text(encoding="utf-8")


def _ruff_pins() -> dict[str, str]:
    """Return the Ruff version declared by each place that installs Ruff."""
    dev_extra = tomllib.loads(_read("pyproject.toml"))["project"][
        "optional-dependencies"
    ]["dev"]
    (pyproject_pin,) = [
        requirement for requirement in dev_extra if requirement.startswith("ruff")
    ]
    (tox_pin,) = re.findall(r"^\s*(ruff\S*)\s*$", _read("tox.ini"), flags=re.MULTILINE)
    (precommit_rev,) = re.findall(
        r"astral-sh/ruff-pre-commit\s*\n\s*rev:\s*v(\S+)",
        _read(".pre-commit-config.yaml"),
    )
    return {
        "pyproject.toml": pyproject_pin,
        "tox.ini": tox_pin,
        ".pre-commit-config.yaml": f"ruff=={precommit_rev}",
    }


def test_ruff_is_pinned_to_one_exact_version_everywhere() -> None:
    """Install the same exact Ruff version from every declaration."""
    pins = _ruff_pins()

    assert all(re.fullmatch(r"ruff==\d+\.\d+\.\d+", pin) for pin in pins.values()), pins
    assert len(set(pins.values())) == 1, pins


def test_black_formats_the_tests_directory() -> None:
    """Format tests like source, so every entry point checks the same files."""
    excluded = tomllib.loads(_read("pyproject.toml"))["tool"]["black"]["extend-exclude"]
    entries = [
        line.split("#", 1)[0].strip(" \t|")
        for line in excluded.splitlines()
        if line.split("#", 1)[0].strip(" \t|")
    ]

    assert "tests" not in entries, entries


def test_tox_build_checks_only_freshly_built_distributions() -> None:
    """Clear ``dist/`` before building, so old files are never validated."""
    tox = _read("tox.ini")
    (section,) = re.findall(
        r"^\[testenv:build\]\n(.*?)(?=^\[|\Z)", tox, flags=re.MULTILINE | re.DOTALL
    )
    commands = [
        line.strip()
        for line in section.split("commands =", 1)[1].splitlines()
        if line.strip()
    ]
    clean = [i for i, c in enumerate(commands) if "rmtree" in c and "dist" in c]
    build = [i for i, c in enumerate(commands) if c.startswith("python -m build")]

    assert clean and build and clean[0] < build[0], commands


def test_pytest_is_configured_only_in_pyproject() -> None:
    """Keep one source of truth, because pytest ignores a ``[pytest]`` in tox.ini."""
    tox = _read("tox.ini")

    assert not re.search(r"^\[(?:tool:)?pytest\]", tox, flags=re.MULTILINE)


def _mypy_targets_in_makefile() -> list[str]:
    """Return the paths ``make type-check`` passes to mypy, variables expanded."""
    makefile = _read("Makefile")
    variables = dict(re.findall(r"^(\w+)\s*:?=\s*(\S+)\s*$", makefile, re.MULTILINE))
    (recipe,) = re.findall(
        r"^type-check:.*\n((?:\t.*\n)+)", makefile, flags=re.MULTILINE
    )
    (command,) = re.findall(r"^\t@?mypy (.+)$", recipe, flags=re.MULTILINE)
    return re.sub(r"\$\((\w+)\)", lambda m: variables[m.group(1)], command).split()


def test_make_type_check_runs_the_same_gate_as_tox_and_ci() -> None:
    """Type-check the package and the typing contracts from every entry point."""
    tox = _read("tox.ini")
    (tox_command,) = re.findall(r"^\s*mypy (.+)$", tox, flags=re.MULTILINE)

    assert (
        _mypy_targets_in_makefile()
        == tox_command.split()
        == [
            "src/tbr",
            "tests/typing",
        ]
    )


def test_ci_type_check_job_runs_the_tox_gate() -> None:
    """Run CI type checking through tox, so CI cannot drift from the gate."""
    workflow = _read(".github/workflows/ci.yml")

    assert re.search(r"^\s*tox -e type-check\s*$", workflow, flags=re.MULTILINE)
    assert not re.search(r"^\s*mypy\s", workflow, flags=re.MULTILINE)
