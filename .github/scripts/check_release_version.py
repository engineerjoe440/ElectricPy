"""Verify that the current package version matches the latest changelog entry."""

import re
import runpy
from pathlib import Path


def _main() -> None:
    version_path = Path("electricpy/version.py")
    changelog_path = Path("CHANGELOG.md")

    version = runpy.run_path(str(version_path)).get("VERSION")
    if not isinstance(version, str) or not version.strip():
        raise SystemExit(f"{version_path} must define a nonempty VERSION string")

    changelog = changelog_path.read_text(encoding="utf-8")
    match = re.search(r"^##\s+\[(\d[^\]]*)\](?:\s|$)", changelog, re.MULTILINE)
    if match is None:
        raise SystemExit(f"{changelog_path} has no version heading")

    changelog_version = match.group(1)
    if version != changelog_version:
        raise SystemExit(
            f"Package version {version} does not match latest changelog "
            f"version {changelog_version}"
        )
    print(f"Package and changelog versions match: {version}")


if __name__ == "__main__":
    _main()
