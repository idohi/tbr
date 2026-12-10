"""Contract test for the type spelling used in the package documentation.

Annotations use the built-in generics and ``|`` unions that Python 3.11
supports. Docstrings and comments that name types must spell them the same way,
so the published documentation does not show two different notations for one
type.
"""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / "tbr"

# ``typing`` spellings that have a built-in or ``|`` replacement.
SUBSCRIPTED_TYPING_NAMES = re.compile(
    r"\b(?:Optional|Union|List|Dict|Tuple|Set|FrozenSet|Type)\["
)
_NAMES = r"(?:Dict|List|Tuple|Set|FrozenSet)"
# The same names used bare, in three situations:
# 1. inside a type expression, followed by ``,``, ``]`` or ``|``
#    (``dict[str, Dict | list]``);
# 2. as a whole numpydoc type field or Returns line, optionally with
#    ``, optional`` (``x : Dict`` or ``Dict``);
# 3. as a literal in prose (``Dict`` in double backticks).
# A capitalized English word that merely ends a sentence is not flagged.
BARE_TYPING_NAMES = re.compile(
    rf"\b{_NAMES}\b(?=\s*[,\]|])"
    rf"|^\s*(?:\w+\s*:\s*)?{_NAMES}\s*(?:,\s*optional)?\s*$"
    rf"|``{_NAMES}``"
)


@pytest.mark.parametrize(
    "line",
    [
        "    outliers : Dict",
        "    Dict",
        "dict[str, Dict | list]",
        "x: Tuple, y",
        "its value is a ``Dict``",
        "    data : Dict, optional",
    ],
)
def test_bare_typing_names_are_detected_as_types(line: str) -> None:
    """Flag a bare ``typing`` name wherever it stands for a type."""
    assert BARE_TYPING_NAMES.search(line)


@pytest.mark.parametrize(
    "line",
    [
        "    Values are computed on the Training Set",
        "    Results are returned as a List",
        "    List of recommendations",
        "    the returned List",
    ],
)
def test_english_prose_is_not_flagged_as_a_bare_typing_name(line: str) -> None:
    """Leave ordinary English words alone, even when they end a line."""
    assert not BARE_TYPING_NAMES.search(line)


def test_package_text_uses_builtin_generics_and_pipe_unions() -> None:
    """Spell types in docstrings and comments like the annotations do."""
    if not PACKAGE_ROOT.is_dir():
        pytest.skip("src/tbr is not part of this checkout")

    offenders = [
        f"{path.relative_to(PACKAGE_ROOT.parents[1])}:{number}: {line.strip()}"
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if SUBSCRIPTED_TYPING_NAMES.search(line) or BARE_TYPING_NAMES.search(line)
    ]

    assert not offenders, "\n".join(offenders)
