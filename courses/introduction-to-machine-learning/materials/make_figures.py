"""
Rebuild the slide figures of selected lectures, or check that the code
still reproduces them.

figures_manifest.csv (next to this script, tracked) lists every figure used
on a slide: lecture, slides, output file (path under materials/),
the script that writes it, the entry of the script's default figure list
that makes it (variant), its sha256 as written by that script with its
default config under the Agg backend, notes (e.g. how the slide version
differs) and the matplotlib version. A figure reused in several lectures
has one row per lecture. tools/figure_index.py renders the manifest as the
figure index of README.md. Every figure
script has a CONFIG (dataclass with an out_dir field) whose defaults write
exactly its slide figures, and a main(cfg).

Two modes (CONFIG block below, no command-line arguments):
    CHECK = False  run every script that writes a figure of LECTURES, as is
                   (outputs to its usual results/ folder, MPLBACKEND=Agg),
                   then confirm that every manifest figure was written and
                   say whether its sha256 matches the manifest.
    CHECK = True   run the same scripts with out_dir set to a temporary
                   folder (results/ untouched), compare every manifest
                   figure's sha256 with the manifest, and compare every text
                   report and table (.txt, .csv, .md) the script writes with the
                   copy in its results/ folder, byte for byte; also run the
                   checks in CHECK_SCRIPTS (scripts with a CONFIG and a
                   main(cfg); a check may exit with code 1 on failure) the same way,
                   comparing their reports too (tools/template_script.py is
                   run as a smoke test; it has no results/ to compare with),
                   and check that the figure index of README.md is up to date
                   (tools/figure_index.py), and run the data generators of
                   DATA_SCRIPTS in a temporary copy of common/ and their
                   example: each must report every data file "Unchanged",
                   and the copy's data/ and results/ text files must equal
                   the repository's. Prints one line per file and
                   exits with code 1 if anything differs or fails.
The reference: the sha256 of the manifest and the reports in results/ come
from the conda-forge environment of materials/README.md (OpenBLAS) on macOS.
With pip, another operating system or other versions, the figures look the
same but can differ in bytes, and reports in their last digits: check mode
lists those files as different, and rebuild mode says that they differ from
the reference, which is expected there.

Run: python materials/make_figures.py (from any working directory), after
editing LECTURES and CHECK. The figure scripts run with MPLBACKEND=Agg, so
no plot window opens.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
LECTURES = []          # e.g. [5] or [1, 2, 3]; empty = every lecture in the manifest
CHECK = False          # True: temporary outputs, compare with the manifest and results/
# Checks run in CHECK mode, for any lecture selection (paths under materials/).
CHECK_SCRIPTS = ["runner/checks/L8_check_selection.py", "runner/checks/L9_check_basis.py",
                 "penguins/checks/L5_check_assumptions.py", "penguins/checks/L10_check_pca.py",
                 "penguins/checks/L11_check_clusters.py", "tools/template_script.py"]
# Data generators run in CHECK mode, in a temporary copy (they must report "Unchanged"). The penguins
# generators download from the network and are left out.
DATA_SCRIPTS = ["runner/scripts/make_runner.py", "runner/scripts/make_runner_age.py",
                "ai_detector/scripts/make_essays.py"]

MATERIALS = Path(__file__).resolve().parent
MANIFEST = MATERIALS / "figures_manifest.csv"
# Runs a script's main() with its CONFIG, out_dir replaced (check mode).
RUNNER = ("import dataclasses, pathlib, runpy, sys; script, out = sys.argv[1], sys.argv[2]; sys.argv = [script]; "
          "g = runpy.run_path(script, run_name='make_figures'); "
          "g['main'](dataclasses.replace(g['CONFIG'], out_dir=pathlib.Path(out)))")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest() -> list:
    with open(MANIFEST, newline="") as f:
        return list(csv.DictReader(f))


def run(cmd: list) -> tuple:
    """(exit code, seconds, last stderr line) of a subprocess run under the Agg backend."""
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=MATERIALS, env=env, capture_output=True, text=True)
    errors = [line for line in proc.stderr.splitlines() if line.strip() and "non-interactive" not in line]
    return proc.returncode, time.time() - t0, errors[-1] if errors and proc.returncode else ""


def check_data_script(script: str, tmp_root: Path) -> list:
    """
    Run a data generator in a temporary copy of common/ and its example (figures and downloads left out);
    return the problems: a non-zero exit, a data file not reported "Unchanged", or a text file of the copy's
    data/ or results/ that differs from the repository's.
    """
    example = script.split("/")[0]
    copy = tmp_root / f"data__{Path(script).stem}" / "materials"     # one copy per generator (an example may have two)
    skip = shutil.ignore_patterns("__pycache__", "*.pdf", "*.png", "*.json")
    for folder in ("common", example):
        shutil.copytree(MATERIALS / folder, copy / folder, ignore=skip)
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, str(copy / script)], env=env, capture_output=True, text=True)
    problems = [f"exit code {proc.returncode}"] if proc.returncode else []
    if "Unchanged:" not in proc.stdout or "Wrote " in proc.stdout or "NOT written" in proc.stdout:
        problems.append("a data file was not reported Unchanged")
    for path in sorted(p for sub in ("data", "results") for p in (copy / example / sub).glob("*")
                       if p.suffix in (".csv", ".txt", ".md")):
        if path.read_bytes() != (MATERIALS / example / path.parent.name / path.name).read_bytes():
            problems.append(f"{example}/{path.parent.name}/{path.name} differs")
    return problems


def main() -> int:
    rows = read_manifest()
    lectures = sorted({int(r["lecture"]) for r in rows}) if not LECTURES else sorted(LECTURES)
    rows = [r for r in rows if int(r["lecture"]) in lectures]
    scripts = list(dict.fromkeys(r["script"] for r in rows))
    print(f"Lectures {lectures}: {len(scripts)} scripts, {len(rows)} slide figures "
          f"({'check' if CHECK else 'rebuild'} mode, matplotlib {matplotlib.__version__})")
    failures = 0
    tmp_root = Path(tempfile.mkdtemp(prefix="make_figures_")) if CHECK else None
    out_dirs = {}
    for script in scripts + (CHECK_SCRIPTS if CHECK else []):
        if CHECK:
            out_dirs[script] = tmp_root / script.replace("/", "__")
            cmd = [sys.executable, "-c", RUNNER, str(MATERIALS / script), str(out_dirs[script])]
        else:
            cmd = [sys.executable, str(MATERIALS / script)]
        code, seconds, error = run(cmd)
        failures += code != 0
        kind = "check " if script in CHECK_SCRIPTS else ""
        print(f"  {'ok ' if code == 0 else 'FAIL'} {kind}{script} ({seconds:.1f} s){'  ' + error if error else ''}")

    print("Figures:")
    for r in rows:
        output = MATERIALS / r["output"]
        path = out_dirs[r["script"]] / output.name if CHECK else output
        if not path.exists():
            status, failures = "MISSING", failures + 1
        elif sha256(path) == r["sha256"]:
            status = "ok"
        else:
            status = "DIFFERS" if CHECK else "written (differs in bytes from the reference: expected outside the reference environment)"
            failures += CHECK
        print(f"  L{r['lecture']} slides {r['slides']:<12} {status:<8} {r['output']}")

    if CHECK:
        print("Reports and tables (compared with the copies in results/):")
        for script, out_dir in out_dirs.items():
            results = (MATERIALS / script).parents[1] / "results"
            if script.startswith("tools/"):
                print(f"  -        {script}: smoke test, outputs not compared")
                continue
            for path in sorted(p for p in out_dir.glob("*") if p.suffix in (".txt", ".csv", ".md")):
                reference = results / path.name
                if not reference.exists():
                    print(f"  new      {script}: {path.name} (no copy in results/)")
                elif reference.read_bytes() == path.read_bytes():
                    print(f"  ok       {reference.relative_to(MATERIALS)}")
                else:
                    failures += 1
                    print(f"  DIFFERS  {reference.relative_to(MATERIALS)}")
        print("Data generators (in a temporary copy):")
        for script in DATA_SCRIPTS:
            problems = check_data_script(script, tmp_root)
            failures += bool(problems)
            print(f"  {'ok ' if not problems else 'FAIL'} {script}{'  ' + '; '.join(problems) if problems else ''}")
        sys.path.insert(0, str(MATERIALS))
        from tools.figure_index import index_is_current
        current = index_is_current()
        failures += not current
        print(f"Figure index of README.md: {'ok' if current else 'OUT OF DATE (run tools/figure_index.py)'}")
        print(f"Temporary outputs: {tmp_root}")
    print("All good." if failures == 0 else f"{failures} problem(s).")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
