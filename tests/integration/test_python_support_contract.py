"""Contract tests for the declared Python support range.

Every place that names the supported Python versions must describe the same
range. ``SUPPORTED_VERSIONS`` is the single statement of that policy: change it
together with every declaration checked below.
"""

import re
import tomllib
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_VERSIONS = ("3.11", "3.12")
MINIMUM_VERSION = SUPPORTED_VERSIONS[0]
MAXIMUM_VERSION = SUPPORTED_VERSIONS[-1]
SUPPORTED_RANGE = f"{MINIMUM_VERSION}-{MAXIMUM_VERSION}"

WORKFLOWS = (".github/workflows/ci.yml", ".github/workflows/release.yml")


def _version_key(version: str) -> tuple[int, int]:
    """Return a comparable ``(major, minor)`` pair for a ``"X.Y"`` string."""
    major, minor = version.split(".")
    return int(major), int(minor)


def _read(relative_path: str) -> str:
    """Read a repository file, skipping when it is not part of this checkout."""
    path = REPOSITORY_ROOT / relative_path
    if not path.is_file():
        pytest.skip(f"{relative_path} is not part of this checkout")
    return path.read_text(encoding="utf-8")


def _pyproject() -> dict[str, Any]:
    """Return the parsed ``pyproject.toml``."""
    return tomllib.loads(_read("pyproject.toml"))


def _squash(text: str) -> str:
    """Collapse whitespace so assertions ignore line wrapping."""
    return " ".join(text.split())


def test_requires_python_declares_the_minimum_version() -> None:
    """Declare the minimum Python version as the installation requirement."""
    assert _pyproject()["project"]["requires-python"] == f">={MINIMUM_VERSION}"


def test_classifiers_list_exactly_the_supported_versions() -> None:
    """List one Python classifier per supported version and no others."""
    classifiers = _pyproject()["project"]["classifiers"]
    declared = sorted(
        match.group(1)
        for classifier in classifiers
        if (
            match := re.fullmatch(
                r"Programming Language :: Python :: (\d+\.\d+)", classifier
            )
        )
    )

    assert declared == sorted(SUPPORTED_VERSIONS)


def test_mypy_checks_against_the_minimum_version() -> None:
    """Type check against the oldest supported Python version."""
    assert _pyproject()["tool"]["mypy"]["python_version"] == MINIMUM_VERSION


def _target_version(version: str) -> str:
    """Return the Black and Ruff spelling of a ``"X.Y"`` version (``"pyXY"``)."""
    return "py" + version.replace(".", "")


def test_black_targets_exactly_the_supported_versions() -> None:
    """Format for exactly the supported versions, so syntax may use them all."""
    black = _pyproject()["tool"]["black"]

    assert black["target-version"] == [
        _target_version(version) for version in SUPPORTED_VERSIONS
    ]


def test_ruff_targets_the_minimum_version() -> None:
    """Lint against the oldest supported version, which sets the syntax floor."""
    ruff = _pyproject()["tool"]["ruff"]

    assert ruff["target-version"] == _target_version(MINIMUM_VERSION)


def test_dependency_markers_do_not_name_unsupported_versions() -> None:
    """Keep environment markers only for versions above the minimum.

    A marker that compares against the minimum or an older version is always
    true or always false, so it describes an environment that cannot occur.
    """
    project = _pyproject()["project"]
    requirements = list(project["dependencies"])
    for extra in project["optional-dependencies"].values():
        requirements.extend(extra)

    redundant = sorted(
        requirement
        for requirement in requirements
        for version in re.findall(
            r"python_version\s*[<>=!~]+\s*['\"](\d+\.\d+)['\"]", requirement
        )
        if _version_key(version) <= _version_key(MINIMUM_VERSION)
    )

    assert not redundant, "\n".join(redundant)


def test_tox_environments_cover_exactly_the_supported_versions() -> None:
    """Run the Tox test environments for exactly the supported versions."""
    tox = _read("tox.ini")
    (envlist,) = re.findall(r"^envlist\s*=\s*(.+)$", tox, flags=re.MULTILINE)
    environments = [
        f"{match.group(1)}.{match.group(2)}"
        for name in envlist.split(",")
        if (match := re.fullmatch(r"py(3)(\d+)", name.strip()))
    ]
    (extras_factors,) = re.findall(
        r"^\s*((?:py\d+,?)+):\s*examples\s*$", tox, flags=re.MULTILINE
    )
    extras_versions = [
        f"{match.group(1)}.{match.group(2)}"
        for name in extras_factors.split(",")
        if (match := re.fullmatch(r"py(3)(\d+)", name))
    ]

    assert environments == list(SUPPORTED_VERSIONS)
    assert extras_versions == list(SUPPORTED_VERSIONS)


@pytest.mark.parametrize("workflow", WORKFLOWS)
def test_workflow_matrix_covers_exactly_the_supported_versions(workflow: str) -> None:
    """Test every supported version, and nothing older, in each workflow."""
    text = _read(workflow)
    (matrix,) = re.findall(r"python-version:\s*\[([^\]]*)\]", text)
    scalars = re.findall(r"python-version:\s*['\"](\d+\.\d+)['\"]", text)

    assert re.findall(r"\d+\.\d+", matrix) == list(SUPPORTED_VERSIONS)
    unsupported = [
        version
        for version in scalars
        if _version_key(version) < _version_key(MINIMUM_VERSION)
    ]
    assert not unsupported, unsupported


def test_readme_states_the_supported_range() -> None:
    """Show the same range in the badge, the feature list and compatibility."""
    readme = _read("README.md")

    assert (
        f"[![Python {SUPPORTED_RANGE}]"
        f"(https://img.shields.io/badge/python-{MINIMUM_VERSION}--{MAXIMUM_VERSION}"
        "-blue.svg)]" in readme
    )
    assert f"- Cross-platform support (Python {SUPPORTED_RANGE})" in readme
    assert f"- **Python**: {SUPPORTED_RANGE}" in readme


def test_contributing_states_the_supported_runtime_versions() -> None:
    """Tell contributors which Python versions the package supports."""
    contributing = _squash(_read("CONTRIBUTING.md"))

    assert (
        f"the package runtime supports Python {MINIMUM_VERSION} and {MAXIMUM_VERSION}."
        in contributing
    )


def test_changelog_announces_the_breaking_python_requirement() -> None:
    """Record the dropped Python versions as a breaking change."""
    changelog = _read("CHANGELOG.md")
    unreleased = changelog.split("## [Unreleased]", 1)[1].split("\n## [", 1)[0]

    assert (
        f"**Breaking:** Python {MINIMUM_VERSION} or newer is now required. "
        "Python 3.8, 3.9 and 3.10 are no longer supported because they have "
        "reached end of life." in _squash(unreleased)
    )
