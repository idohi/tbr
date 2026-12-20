"""Contract tests for the files and license metadata in built distributions."""

import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from email.message import Message
from email.parser import HeaderParser
from pathlib import Path
from typing import NamedTuple

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.slow,
    pytest.mark.skipif(
        os.environ.get("TBR_VALIDATE_SDIST") != "1",
        reason="built distribution contract runs in the package build environment",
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
WHEEL_LICENSE_PATH = re.compile(r"[^/]+\.dist-info/licenses/LICENSE")
LICENSE_TABLE_DEPRECATION = "`project.license` as a TOML table is deprecated"


class BuiltDistributions(NamedTuple):
    """Sdist and wheel built from the tracked files in this checkout."""

    tracked: set[str]
    packaged: set[str]
    sdist_metadata: str
    wheel_files: set[str]
    wheel_metadata: str
    build_output: str


def _sdist_metadata(archive: tarfile.TarFile) -> str:
    """Return the distribution ``PKG-INFO``, not a copy inside ``egg-info``."""
    names = [
        name
        for name in archive.getnames()
        if name.count("/") == 1 and name.endswith("/PKG-INFO")
    ]
    (name,) = names
    reader = archive.extractfile(name)
    assert reader is not None
    return reader.read().decode()


def _headers(metadata: str) -> Message:
    """Parse the metadata headers, leaving out the README body that follows them."""
    return HeaderParser().parsestr(metadata)


def _git(*args: str, cwd: Path) -> str:
    """Run a git command and return its standard output."""
    completed = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return completed.stdout


def _tracked_files() -> list[str]:
    """Return repository files tracked by git."""
    return [
        path for path in _git("ls-files", "-z", cwd=REPOSITORY_ROOT).split("\0") if path
    ]


@pytest.fixture(scope="module")
def built_distributions(
    tmp_path_factory: pytest.TempPathFactory,
) -> BuiltDistributions:
    """Build an sdist and wheel from a checkout that also contains untracked files."""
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
            "--outdir",
            str(output_directory),
            str(checkout),
        ],
        capture_output=True,
        text=True,
        env=dict(os.environ, SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0"),
    )
    build_output = completed.stdout + completed.stderr
    assert completed.returncode == 0, build_output

    (sdist,) = output_directory.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        packaged = {
            member.name.split("/", 1)[1]
            for member in archive.getmembers()
            if member.isfile() and "/" in member.name
        }
        sdist_metadata = _sdist_metadata(archive)
    (wheel,) = output_directory.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        wheel_files = set(archive.namelist())
        (wheel_metadata_name,) = [
            name for name in wheel_files if name.endswith(".dist-info/METADATA")
        ]
        wheel_metadata = archive.read(wheel_metadata_name).decode()
    return BuiltDistributions(
        tracked,
        packaged,
        sdist_metadata,
        wheel_files,
        wheel_metadata,
        build_output,
    )


def test_sdist_contains_only_tracked_files(
    built_distributions: BuiltDistributions,
) -> None:
    """Exclude untracked local files such as notes and generated documentation."""
    tracked, packaged = built_distributions.tracked, built_distributions.packaged
    untracked = sorted(
        path
        for path in packaged
        if path not in tracked and not path.startswith(GENERATED_METADATA_PREFIXES)
    )

    assert not untracked, "\n".join(untracked)


def test_sdist_contains_tracked_sources_documentation_and_examples(
    built_distributions: BuiltDistributions,
) -> None:
    """Keep every tracked package source, documentation source and example in the sdist."""
    tracked, packaged = built_distributions.tracked, built_distributions.packaged
    expected = REQUIRED_TOP_LEVEL_FILES | {
        path for path in tracked if path.startswith(("docs/", "examples/", "src/"))
    }

    missing = sorted(expected - packaged)

    assert not missing, "\n".join(missing)


def test_metadata_declares_the_bsd_3_clause_license_expression(
    built_distributions: BuiltDistributions,
) -> None:
    """Declare exactly BSD-3-Clause, as the PEP 639 expression and not the old field."""
    for metadata in (
        built_distributions.sdist_metadata,
        built_distributions.wheel_metadata,
    ):
        headers = _headers(metadata)

        assert headers.get_all("License-Expression") == ["BSD-3-Clause"]
        assert headers.get("License") is None


def test_distributions_ship_the_license_file(
    built_distributions: BuiltDistributions,
) -> None:
    """List LICENSE in both metadata files and store it at the PEP 639 wheel path."""
    wheel_license_files = sorted(
        path
        for path in built_distributions.wheel_files
        if WHEEL_LICENSE_PATH.fullmatch(path)
    )

    assert len(wheel_license_files) == 1, sorted(built_distributions.wheel_files)
    for metadata in (
        built_distributions.sdist_metadata,
        built_distributions.wheel_metadata,
    ):
        assert _headers(metadata).get_all("License-File") == ["LICENSE"]


def test_build_output_has_no_license_table_deprecation(
    built_distributions: BuiltDistributions,
) -> None:
    """Build without the deprecated ``project.license`` table warning."""
    assert LICENSE_TABLE_DEPRECATION not in built_distributions.build_output
