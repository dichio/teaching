"""
Writing data files and text reports, shared by every example.

    write_text_if_changed()  writes a generated data file (e.g. a CSV) only
                             if that does not silently replace different
                             data: an identical file is left alone
                             ("Unchanged"), a different one is replaced only
                             with overwrite=True (each data script's
                             OVERWRITE_DATA flag);
    file_sha256()            the sha256 of a file, to check a data file
                             against the version used for the slides;
    Report                   a text report: lines printed as they come and
                             written to a .txt file at the end; blocks() for
                             the report blocks of a list of fits (the one
                             report interface of the scripts).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import hashlib
from pathlib import Path


def write_text_if_changed(text: str, path: Path, overwrite: bool, description: str) -> str:
    """
    Write text to path unless that would silently replace different data.
    description says what the file holds, for the console (e.g. "12 train +
    88 test points"). Returns the outcome: "written", "unchanged" or
    "not written".
    """
    path = Path(path)
    if path.exists():
        if path.read_text() == text:
            print(f"Unchanged: {path} already holds exactly these {description} (not rewritten)")
            return "unchanged"
        if not overwrite:
            print(f"NOT written: {path} exists and differs from the generated data; "
                  f"set OVERWRITE_DATA = True to replace it")
            return "not written"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"Wrote {description} to {path}")
    return "written"


def file_sha256(path: Path) -> str:
    """Hex sha256 of a file's bytes, read in 1 MB blocks (the data files reach 109 MB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Report:
    """
    A text report: lines printed as they come (log(line), log.rule(title))
    and written to a .txt file at the end (log.write(path)). For the reports
    of a list of fits, log.blocks(texts) adds each block followed by a blank
    line; write() drops trailing blank lines, so the file ends with exactly
    one newline.
    """

    def __init__(self):
        self.lines = []

    def __call__(self, line: str = "") -> None:
        print(line)
        self.lines.extend(str(line).split("\n"))

    def rule(self, title: str, char: str = "=") -> None:
        """A title between two rules of 70 characters."""
        self(char * 70)
        self(title)
        self(char * 70)

    def blocks(self, texts) -> None:
        """Each text (e.g. one fit's report block), followed by a blank line."""
        for text in texts:
            self(text)
            self()

    def write(self, path: Path) -> None:
        lines = list(self.lines)
        while lines and not lines[-1]:
            lines.pop()
        Path(path).write_text("\n".join(lines) + "\n")
        print(f"Saved report to {path}")
