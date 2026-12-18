"""Format selected Markdown files locally and check committed Markdown on push."""

# Part of the LLZK Project, under the Apache License v2.0.
# See LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0

import os
import re
import subprocess
import sys
from collections.abc import Iterator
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

# Match entire literal blocks before individual commands inside them.
# Protect consecutive includes as a block so unwrapping keeps one per line.
# Hide the space in [text](\ref target) so mdformat recognizes it as a link.
DOXYGEN = re.compile(
    r"^(?P<block>[ \t]*[\\@](?:start)?"
    r"(?P<kind>verbatim|code|dot|msc|uml|(?:html|latex|man|rtf|xml|docbook)only)\b"
    r"[\s\S]*?^[ \t]*[\\@]end(?P=kind)\b.*"
    r"|[\\@]include\b.*(?:\n[\\@]include\b.*)*)"
    r"|(?<=\]\()[\\@](?:ref|subpage)[ \t]+[^)\n]+(?=\))"
    r"|\\+[A-Za-z]+",
    re.MULTILINE,
)


def format_markdown(source: str, *, doxygen: bool) -> str:
    """Format GitHub Markdown, preserving Doxygen syntax in documentation files."""
    commands = {}

    def protect(match: re.Match[str]) -> str:
        """Keep block markers on their own lines and inline markers valid in URLs."""
        marker = f"mdformatdoxygen{len(commands)}x"
        while marker in source:
            marker += "x"
        if match["block"]:
            marker = f"<!--{marker}-->"
        commands[marker] = match[0]
        return marker

    masked = DOXYGEN.sub(protect, source) if doxygen else source
    formatted = mdformat.text(masked, extensions=["gfm", "gfm_alerts"], options=OPTIONS)
    for marker, command in commands.items():
        if formatted.count(marker) != 1:
            raise ValueError(f"Could not safely restore Doxygen command {command!r}")
        formatted = formatted.replace(marker, command)
    return formatted


def git(*args: str) -> bytes:
    """Read Git output without decoding paths or normalizing line endings."""
    return subprocess.check_output(["git", *args])


def markdown_files(ref: str | None) -> Iterator[tuple[Path, bytes]]:
    """Read selected local files for manual runs, or changed blobs for pushes."""
    if not ref:
        for path in map(Path, sys.argv[1:]):
            if path.is_symlink():
                sys.exit(f"Refusing to format symlink {path}")
            yield path, path.read_bytes()
        return

    base = os.getenv("PRE_COMMIT_FROM_REF")
    if base:
        # Match pre-commit's three-dot diff, falling back to the old tip for unrelated histories.
        try:
            base = git("merge-base", base, ref).decode().strip()
        except subprocess.CalledProcessError as error:
            if error.returncode != 1:
                raise
    else:
        # A first push including the root commit compares against the empty tree.
        base = git("hash-object", "-t", "tree", os.devnull).decode().strip()

    # pre-commit filters out paths absent from the checkout. Read the new mode
    # and blob ID directly, with one NUL-delimited path per raw diff record.
    records = git(
        "diff", "--raw", "-z", "--no-abbrev", "--no-renames", base, ref, "--",
        ":(icase)*.md", ":(icase)*.markdown",
        *(f":(exclude){pattern}" for pattern in OPTIONS.get("exclude", [])),
    ).split(b"\0")
    for header, name in zip(records[::2], records[1::2]):
        _, mode, _, blob, _ = header.split()
        if mode.startswith(b"100"):  # Regular files only, excluding deletions and symlinks.
            yield Path(os.fsdecode(name)), git("cat-file", "blob", blob.decode())


def main() -> int:
    """Reject unformatted commits even if a fix is already staged."""
    ref = os.getenv("PRE_COMMIT_TO_REF") or os.getenv("PRE_COMMIT_LOCAL_BRANCH")
    on_head = bool(ref) and git("rev-parse", ref) == git("rev-parse", "HEAD")
    failed = False
    for path, original in markdown_files(ref):
        doxygen = path.absolute().is_relative_to(DOC_DIR)
        result = format_markdown(original.decode("utf-8"), doxygen=doxygen).encode("utf-8")
        if result == original:
            continue
        if not ref or (
            on_head
            and path.is_file()
            and path.resolve() == path.absolute()
            and path.read_bytes() == original
        ):
            path.write_bytes(result)
        if ref:
            print(f"Commit the formatting fixes for {path} before pushing.", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
