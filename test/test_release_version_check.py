"""Tests for the release changelog version check."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/scripts/check_release_version.py"


@pytest.mark.parametrize(
    ("version", "changelog", "expected", "message"),
    [
        ("VERSION = '0.4.0'\n", "## [0.4.0] - 2026-12-29\n", 0, "match"),
        ("VERSION = '0.4.0'\n", "## [Unreleased]\n## [0.4.0]\n", 0, "match"),
        (
            "VERSION = '0.3.0'\n",
            "## [0.4.0]\n## [0.3.0]\n",
            1,
            "does not match latest changelog version",
        ),
        ("VERSION = '0.4.0'\n", "# Changelog\n", 1, "no version heading"),
        ("NAME = 'electricpy'\n", "## [0.4.0]\n", 1, "nonempty VERSION"),
        ("VERSION = ''\n", "## [0.4.0]\n", 1, "nonempty VERSION"),
    ],
)
def test_release_version_check(
    tmp_path: Path, version: str, changelog: str, expected: int, message: str
) -> None:
    """Check latest-version matching and invalid release inputs."""
    (tmp_path / "electricpy").mkdir()
    (tmp_path / "electricpy/version.py").write_text(version, encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(changelog, encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == expected
    assert message in result.stdout + result.stderr


@pytest.mark.parametrize("missing", ["electricpy/version.py", "CHANGELOG.md"])
def test_release_version_check_missing_file(tmp_path: Path, missing: str) -> None:
    """Fail when a required release file is missing."""
    (tmp_path / "electricpy").mkdir()
    if missing != "electricpy/version.py":
        (tmp_path / "electricpy/version.py").write_text(
            "VERSION = '0.4.0'\n", encoding="utf-8"
        )
    if missing != "CHANGELOG.md":
        (tmp_path / "CHANGELOG.md").write_text("## [0.4.0]\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert missing in result.stderr
