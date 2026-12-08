"""Contract tests for the files packaged in the source distribution."""

import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import List, Set, Tuple

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("TBR_VALIDATE_SDIST") != "1",
        reason="source distribution contract runs in the package build environment",
    ),
]

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
UNTRACKED_FILES = (
    "docs/to_do/untracked_plan.md",
    "docs/api/generated/untracked_page.rst",
    "docs/auto_examples/untracked_example.py",
    "docs/untracked_note.md",
    "examples/untracked_example.py",
)
GENERATED_METADATA_PREFIXES = ("PKG-INFO", "setup.cfg", "src/tbr.egg-info/")
REQUIRED_TOP_LEVEL_FILES = {"LICENSE", "README.md", "pyproject.toml"}


def _git(*args: str, cwd: Path) -> str:
    """Run a git command and return its standard output."""
    completed = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return completed.stdout


def _tracked_files() -> List[str]:
    """Return repository files tracked by git."""
    return [
        path for path in _git("ls-files", "-z", cwd=REPOSITORY_ROOT).split("\0") if path
    ]


@pytest.fixture(scope="module")
def sdist_contents(
    tmp_path_factory: pytest.TempPathFactory,
) -> Tuple[Set[str], Set[str]]:
    """Build an sdist from a checkout that also contains untracked files."""
    if shutil.which("git") is None or not (REPOSITORY_ROOT / ".git").exists():
        pytest.fail("building the sdist requires a git checkout")

    checkout = tmp_path_factory.mktemp("checkout")
    tracked = set()
    for relative_path in _tracked_files():
        source = REPOSITORY_ROOT / relative_path
        if not source.is_file():
            continue
        destination = checkout / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        tracked.add(relative_path)

    _git("init", "-q", cwd=checkout)
    _git("add", "--all", "--force", cwd=checkout)
    _git(
        "-c",
        "user.name=tbr tests",
        "-c",
        "user.email=tests@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "--no-verify",
        "-m",
        "Tracked files",
        cwd=checkout,
    )
    for relative_path in UNTRACKED_FILES:
        untracked = checkout / relative_path
        untracked.parent.mkdir(parents=True, exist_ok=True)
        untracked.write_text("Untracked file.\n", encoding="utf-8")

    output_directory = tmp_path_factory.mktemp("dist")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--sdist",
            "--outdir",
            str(output_directory),
            str(checkout),
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ, SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0"),
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr

    (sdist,) = output_directory.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        packaged = {
            member.name.split("/", 1)[1]
            for member in archive.getmembers()
            if member.isfile() and "/" in member.name
        }
    return tracked, packaged


def test_sdist_contains_only_tracked_files(
    sdist_contents: Tuple[Set[str], Set[str]],
) -> None:
    """Exclude untracked local files such as notes and generated documentation."""
    tracked, packaged = sdist_contents
    untracked = sorted(
        path
        for path in packaged
        if path not in tracked and not path.startswith(GENERATED_METADATA_PREFIXES)
    )

    assert not untracked, "\n".join(untracked)


def test_sdist_contains_tracked_sources_documentation_and_examples(
    sdist_contents: Tuple[Set[str], Set[str]],
) -> None:
    """Keep every tracked package source, documentation source and example in the sdist."""
    tracked, packaged = sdist_contents
    expected = REQUIRED_TOP_LEVEL_FILES | {
        path for path in tracked if path.startswith(("docs/", "examples/", "src/"))
    }

    missing = sorted(expected - packaged)

    assert not missing, "\n".join(missing)
