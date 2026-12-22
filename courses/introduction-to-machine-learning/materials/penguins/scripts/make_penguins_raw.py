"""
Data generator: download the upstream Palmer Penguins CSV and save it as the raw snapshot
data/penguins_raw.csv, read by the Lecture 5 and 6 scripts
(penguins/src/data.py).

The upstream file can change, so the snapshot is what makes the figures
reproducible: once written, it is never overwritten unless OVERWRITE_DATA
is set to True below. A download identical to the snapshot reports
"Unchanged". The source URL, download date and sha256 of the snapshot used
for the slides are recorded in ../README.md.

Only the standard library is used for the download (urllib); the
palmerpenguins pip package is not needed.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

# Make materials/ importable (for penguins/src/), whatever the working
# directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penguins.src.data import RAW_PATH, RAW_SHA256, RAW_SOURCE_URL  # noqa: E402

# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
SOURCE_URL = RAW_SOURCE_URL
OUT_PATH = RAW_PATH
# Set to True to replace an existing snapshot whose content differs from
# the download (the figures will then no longer match the slides).
OVERWRITE_DATA = False
TIMEOUT_S = 30


def main() -> None:
    print(f"Downloading {SOURCE_URL}")
    with urllib.request.urlopen(SOURCE_URL, timeout=TIMEOUT_S) as response:
        content = response.read()
    sha = hashlib.sha256(content).hexdigest()
    n_lines = content.count(b"\n")
    print(f"  {len(content)} bytes, {n_lines} lines, sha256 {sha}")
    if sha != RAW_SHA256:
        print(f"  note: differs from the recorded sha256 {RAW_SHA256}")

    if OUT_PATH.exists():
        if OUT_PATH.read_bytes() == content:
            print(f"Unchanged: {OUT_PATH}")
            return
        if not OVERWRITE_DATA:
            sys.exit(
                f"Not written: {OUT_PATH} exists with different content. "
                "Set OVERWRITE_DATA = True to replace it."
            )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_bytes(content)
    print(f"Saved snapshot to {OUT_PATH}")


if __name__ == "__main__":
    main()
