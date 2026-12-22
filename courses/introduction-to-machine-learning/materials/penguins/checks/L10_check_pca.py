"""
Check (Lecture 10): the principal component analysis of common/pca.py
(fit_pca), used by penguins/scripts/L10_penguin_pca.py, on the penguin
data. No figures.

Checks, for each data set below (each PASS or FAIL in the report; the
script exits with code 1 if any check fails):
    1. V is orthonormal: max |V V^T - I| < 1e-12 (V the p x p matrix whose
       rows are the loadings v_1, ..., v_p);
    2. V^T S V is diagonal, diag(lambda_1, ..., lambda_p): S = (1/(n -
       ddof)) Xc^T Xc computed directly from the centred (and, if
       standardised, scaled) data, not from the SVD; max |V S V^T -
       diag(lambda)| <= 1e-10 lambda_1; the eigenvalues are decreasing;
    3. the eigenvalues sum to the total variance: |sum_k lambda_k -
       trace(S)| <= 1e-10 trace(S);
    4. agreement with sklearn.decomposition.PCA up to sign
       (common/pca.py compare_with_sklearn, verdict_only=True: PVE within
       1e-10, eigenvalues within 1e-9 lambda_1 after rescaling sklearn's
       divisor n - 1, loadings within 1e-6 up to sign);
    5. the PVE sums to 1: |sum_k PVE_k - 1| < 1e-12.
Data sets (the cleaned snapshot, penguins/src/data.py load_penguins(), n =
342, the three species pooled; the course's covariance divisor n, ddof =
0):
    bill length and flipper length (mm), centred: the geometry of the L10
        scatter figures;
    flipper length (mm) and body mass (g), raw and standardised: the two
        panels of L10_penguin_pca_raw_vs_standardised;
    the four body measurements, standardised (p = 4), a case beyond the
        slides' p = 2.
The report prints the settings, the PVE (2 decimals, in %) and the
verdicts, not the round-off values, which depend on the BLAS/LAPACK under
numpy.

Output: results/L10_pca_checks.txt (penguins/results/, tracked).

A check, not a figure script: materials/make_figures.py runs it in check
mode (CHECK_SCRIPTS), with out_dir set to a temporary folder, and compares
its report with the copy in results/. No randomness.
Run: python materials/penguins/checks/L10_check_pca.py (from any working
directory).

Notation (docs/notations.md, the Lecture 10 slides): X the n x p data
matrix, S the empirical covariance matrix, v_k the principal component
directions (rows of V in code: loadings), lambda_k the eigenvalues, PVE_k =
lambda_k / sum_j lambda_j.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Make materials/ importable (for common/ and penguins/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.pca import DEFAULT_DDOF, compare_with_sklearn, fit_pca  # noqa: E402
from penguins.src.data import MEASUREMENT_COLS, RESULTS_DIR, load_penguins  # noqa: E402

STEM = "L10_pca_checks"


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    ddof: int = DEFAULT_DDOF                 # covariance divisor n - ddof (0: the course's 1/n)
    orthonormal_tolerance: float = 1e-12     # max |V V^T - I|
    relative_tolerance: float = 1e-10        # diagonalisation (times lambda_1) and trace (times trace(S))
    pve_tolerance: float = 1e-12             # |sum PVE - 1|
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# (name, features, standardise): the fits of L10_penguin_pca.py, and p = 4.
DATA_SETS = [
    ("bill length and flipper length, centred", ("bill_length_mm", "flipper_length_mm"), False),
    ("flipper length and body mass, raw (mm, g)", ("flipper_length_mm", "body_mass_g"), False),
    ("flipper length and body mass, standardised", ("flipper_length_mm", "body_mass_g"), True),
    ("the four body measurements, standardised (p = 4)", tuple(MEASUREMENT_COLS), True),
]


def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def check_data_set(name: str, features: tuple, X: np.ndarray, standardise: bool, cfg: Config) -> tuple:
    """(ok, report lines) of the five checks for one data matrix."""
    n, p = X.shape
    pca = fit_pca(X, standardise=standardise, ddof=cfg.ddof)
    Xc = (X - X.mean(axis=0)) / (X.std(axis=0, ddof=cfg.ddof) if standardise else 1.0)
    S = Xc.T @ Xc / (n - cfg.ddof)                         # computed directly, not from the SVD
    V, lam = pca.loadings, pca.eigenvalues                 # rows of V: v_1, ..., v_p
    orthonormal = float(np.abs(V @ V.T - np.eye(p)).max()) < cfg.orthonormal_tolerance
    diagonal = float(np.abs(V @ S @ V.T - np.diag(lam)).max()) <= cfg.relative_tolerance * lam[0]
    decreasing = bool(np.all(np.diff(lam) <= 0))
    trace = abs(float(lam.sum() - np.trace(S))) <= cfg.relative_tolerance * float(np.trace(S))
    sklearn_lines = compare_with_sklearn(X, pca, verdict_only=True)
    sklearn_ok = "PASS" in sklearn_lines[0]
    pve = abs(float(pca.pve.sum()) - 1.0) < cfg.pve_tolerance
    ok = orthonormal and diagonal and decreasing and trace and sklearn_ok and pve
    lines = [
        f"--- {name}: {verdict(ok)} ---",
        "  features       : " + ", ".join(f"x_{j + 1} = {f}" for j, f in enumerate(features)),
        f"  n = {n}, p = {p}; {'standardised' if standardise else 'centred, not standardised'}; covariance divisor "
        f"n - {cfg.ddof}; PVE " + ", ".join(f"{100 * v:.2f} %" for v in pca.pve),
        f"  1. V orthonormal, max |V V^T - I| < {cfg.orthonormal_tolerance:g}: {verdict(orthonormal)}",
        f"  2. V^T S V = diag(lambda), max |difference| <= {cfg.relative_tolerance:g} lambda_1 (S from the data, not "
        f"the SVD): {verdict(diagonal)}; eigenvalues decreasing: {verdict(decreasing)}",
        f"  3. sum of the eigenvalues = trace(S), within {cfg.relative_tolerance:g} trace(S): {verdict(trace)}",
        "  4." + sklearn_lines[0][1:],
        f"  5. PVE sums to 1, within {cfg.pve_tolerance:g}: {verdict(pve)}",
    ]
    return ok, lines


def main(cfg: Config = CONFIG) -> None:
    df = load_penguins(verbose=False)
    results = [check_data_set(name, features, df[list(features)].to_numpy(dtype=float), standardise, cfg)
               for name, features, standardise in DATA_SETS]
    all_ok = all(ok for ok, _ in results)
    lines = ["=== L10 checks of the principal component analysis (common/pca.py fit_pca) ===",
             f"  data           : penguins_raw.csv, cleaned (load_penguins), the three species pooled, n = {len(df)}",
             f"  overall        : {verdict(all_ok)}"]
    for _, check_lines in results:
        lines += [""] + check_lines
    log = Report()
    log("\n".join(lines))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / f"{STEM}.txt")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
