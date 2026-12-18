"""Run mdformat on the Markdown files selected by pre-commit."""

# Part of the LLZK Project, under the Apache License v2.0.
# See LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0

import re
import sys
from pathlib import Path

import mdformat

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
DOC_DIR = ROOT / "doc"
with (ROOT / ".mdformat.toml").open("rb") as config:
    OPTIONS = tomllib.load(config)

# Protect consecutive includes as a block so unwrapping keeps one per line.
# Hide the space in [text](\ref target) so mdformat recognizes it as a link.
DOXYGEN = re.compile(
    r"^\\include\b.*(?:\n\\include\b.*)*"
    r"|(?<=\]\()[\\@](?:ref|subpage)[ \t]+[^)\n]+(?=\))"
    r"|\\+[A-Za-z]+",
    re.MULTILINE,
)


def format_markdown(source: str, *, doxygen: bool) -> str:
    """Format GitHub Markdown, preserving Doxygen syntax in documentation files."""
    commands = {}

    def protect(match: re.Match[str]) -> str:
        """Use a plain-text marker that is also a valid Markdown link target."""
        marker = f"mdformatdoxygen{len(commands)}x"
        while marker in source:
            marker += "x"
        commands[marker] = match[0]
        return marker

    masked = DOXYGEN.sub(protect, source) if doxygen else source
    formatted = mdformat.text(masked, extensions=["gfm", "gfm_alerts"], options=OPTIONS)
    for marker, command in commands.items():
        if formatted.count(marker) != 1:
            raise ValueError(f"Could not safely restore Doxygen command {command!r}")
        formatted = formatted.replace(marker, command)
    return formatted


if __name__ == "__main__":
    for path in map(Path, sys.argv[1:]):
        if path.is_symlink():
            sys.exit(f"Refusing to format symlink {path}")
        original = path.read_bytes().decode("utf-8")
        result = format_markdown(original, doxygen=path.resolve().is_relative_to(DOC_DIR))
        if result != original:
            path.write_bytes(result.encode("utf-8"))
