"""
Check (Lecture 9): the basis functions and penalised fits of
common/basis.py, used by the Lecture 9 scripts of both examples (runner
L9_age_*.py, penguins L9 scripts). No figures.

Checks (each PASS or FAIL in the report; the script exits with code 1 if
any check fails):
    1. polynomial_basis(): p = 1 has d columns, p = 2 has
       (d + 1)(d + 2)/2 - 1 columns, for d = 1..8; the columns are the
       monomials of polynomial_exponents() in the documented order (by
       total degree, then by decreasing power of x_1), and for p = 2 equal
       scikit-learn's PolynomialFeatures without its constant column;
    2. gaussian_basis() and grid_centres(): shapes for p = 1 and p = 2,
       the value 1 at a centre and exp(-1/2) at distance s; step_basis():
       one column per cut point, each row has at most a single 1 and the
       rows below the first cut point are zero;
    3. ridge_fit() with lambda = 0 equals least squares
       (common.fitting.ols_fit) on the same design;
    4. ridge_fit() with lambda > 0 equals the explicit normal-equation
       solution (Phi_c^T Phi_c + lambda I)^{-1} Phi_c^T y_c on a small
       example, and minimises RSS + lambda ||beta||^2 (a numerical
       minimiser finds no better point);
    5. the intercept is not penalised: adding a constant to y shifts the
       intercept by that constant and leaves the coefficients unchanged;
       with intercept=False the fit is least squares / ridge on the raw
       columns (np.linalg.lstsq, the normal equations) and has no intercept;
    6. ridge_effective_df() equals the trace of the hat matrix, is M + 1
       at lambda = 0 (full-rank basis) and tends to 1 as lambda grows;
    7. Standardiser (common.fitting.fit_standardiser): training columns
       get mean 0 and sd 1 (ddof = 0), a constant column is left
       unscaled, and standardise() gives the same numbers;
    8. penalised_logistic_fit(): the conversion C = 1 / (2 lambda). The
       fit equals the minimiser of the explicit objective -log L + lambda
       ||beta||^2 (sum of the cross-entropy, intercept not penalised)
       found by scipy.optimize.minimize, for several lambda and for
       lambda = 0, and every fit reports convergence;
   11. the smoothing-spline df (trace of the smoother matrix) decreases
       with lambda, from near n (interpolation) towards 2 (the line).
There are no checks 9 and 10: check 11 keeps its number, and so its
stream [seed, 9, 2, 11].

Data: small synthetic examples drawn from np.random.default_rng(
[random_seed, 9, 2, check]) (random_seed = 19112026, the Lecture 9 seed;
the streams [seed, 9] and [seed, 9, 1] are the age dataset and its folds).

Output: results/L9_basis_checks.txt (runner/results/, tracked).

A check, not a figure script: materials/make_figures.py runs it in check
mode (CHECK_SCRIPTS), with out_dir set to a temporary folder, and compares
its report with the copy in results/. It lives in runner/checks/ (as
L8_check_selection.py, which also checks a common/ module).
Run: python materials/runner/checks/L9_check_basis.py (from any working
directory).

Notation: n observations, M basis functions, lambda the penalty (penalty
in code), d the degree, Phi_c the centred basis.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.preprocessing import PolynomialFeatures

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.basis import (  # noqa: E402
    gaussian_basis, grid_centres, logistic_C_from_penalty, penalised_logistic_fit, polynomial_basis,
    polynomial_exponents, ridge_effective_df, ridge_fit, step_basis,
)
from common.data_io import Report  # noqa: E402
from common.fitting import fit_standardiser, ols_fit, standardise  # noqa: E402
from runner.src.analysis import RESULTS_DIR  # noqa: E402
from common.fitting import smoothing_spline_df  # noqa: E402

STEM = "L9_basis_checks"
CHECK_STREAM = (9, 2)                # the checks draw from default_rng([random_seed, 9, 2, check])


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    random_seed: int = 19112026      # the Lecture 9 seed
    n_points: int = 60               # n of the synthetic examples
    n_basis: int = 6                 # M of the ridge examples
    tolerance: float = 1e-8          # identities that hold up to round-off
    logistic_tolerance: float = 1e-4   # coefficients of two different optimisers
    out_dir: Path = RESULTS_DIR


CONFIG = Config()


def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def rng_for(cfg: Config, check: int) -> np.random.Generator:
    return np.random.default_rng([cfg.random_seed, *CHECK_STREAM, check])


def regression_example(cfg: Config, check: int) -> tuple:
    """(design, y): a well-conditioned n x M design with columns on different scales, and a noisy response."""
    rng = rng_for(cfg, check)
    design = rng.normal(size=(cfg.n_points, cfg.n_basis)) * np.arange(1, cfg.n_basis + 1) + 3.0
    y = design @ rng.normal(size=cfg.n_basis) + 2.0 + rng.normal(size=cfg.n_points)
    return design, y


def check_polynomial(cfg: Config) -> tuple:
    rng = rng_for(cfg, 1)
    x1, x2 = rng.normal(size=cfg.n_points), rng.normal(size=(cfg.n_points, 2))
    counts_ok, order_ok, sklearn_ok = True, True, True
    for degree in range(1, 9):
        basis1, basis2 = polynomial_basis(x1, degree), polynomial_basis(x2, degree)
        counts_ok &= basis1.shape == (cfg.n_points, degree)
        counts_ok &= basis2.shape == (cfg.n_points, (degree + 1) * (degree + 2) // 2 - 1)
        exponents = polynomial_exponents(2, degree)
        totals = [a + b for a, b in exponents]
        order_ok &= totals == sorted(totals) and all(
            exponents[i][0] > exponents[i + 1][0] for i in range(len(exponents) - 1) if totals[i] == totals[i + 1])
        order_ok &= all(np.allclose(basis2[:, j], x2[:, 0] ** a * x2[:, 1] ** b) for j, (a, b) in enumerate(exponents))
        order_ok &= all(np.allclose(basis1[:, j], x1 ** (j + 1)) for j in range(degree))
        reference = PolynomialFeatures(degree, include_bias=False).fit_transform(x2)
        sklearn_ok &= np.allclose(basis2, reference, rtol=1e-12, atol=1e-12)
    ok = counts_ok and order_ok and sklearn_ok
    return ok, [f"1. polynomial_basis, d = 1..8: {verdict(ok)}",
                f"   column counts d (p = 1) and (d + 1)(d + 2)/2 - 1 (p = 2): {counts_ok}",
                f"   columns = the monomials of polynomial_exponents, by total degree then decreasing power of x_1: "
                f"{order_ok}",
                f"   p = 2 order for d = 3: {polynomial_exponents(2, 3)}",
                f"   p = 2 equals scikit-learn PolynomialFeatures(include_bias=False): {sklearn_ok}"]


def check_other_bases(cfg: Config) -> tuple:
    rng = rng_for(cfg, 2)
    centres1, centres2 = grid_centres(0.0, 10.0, 5), grid_centres((0.0, -1.0), (10.0, 1.0), 4, p=2)
    shapes_ok = centres1.shape == (5,) and centres2.shape == (16, 2)
    shapes_ok &= gaussian_basis(rng.uniform(0, 10, cfg.n_points), centres1, 2.0).shape == (cfg.n_points, 5)
    shapes_ok &= gaussian_basis(rng.uniform(-1, 1, (cfg.n_points, 2)), centres2, 0.5).shape == (cfg.n_points, 16)
    at_centre = gaussian_basis(centres1, centres1, 2.0)
    values_ok = np.allclose(np.diag(at_centre), 1.0)
    values_ok &= np.isclose(gaussian_basis(np.array([2.0]), np.array([0.0]), 2.0)[0, 0], np.exp(-0.5))
    values_ok &= np.isclose(gaussian_basis(np.array([[3.0, 4.0]]), np.array([[0.0, 0.0]]), 5.0)[0, 0], np.exp(-0.5))
    cuts = [2.0, 5.0, 7.0]
    x = np.array([0.0, 1.99, 2.0, 4.0, 5.0, 6.9, 7.0, 30.0])
    expected = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1]])
    steps_ok = np.array_equal(step_basis(x, cuts), expected)
    ok = shapes_ok and values_ok and steps_ok
    return ok, [f"2. gaussian_basis, grid_centres, step_basis: {verdict(ok)}",
                f"   shapes (p = 1: 5 centres; p = 2: 4 x 4 = 16 centres): {shapes_ok}",
                f"   phi = 1 at its centre and exp(-1/2) at distance s (p = 1 and p = 2): {values_ok}",
                f"   step_basis with cut points {cuts}: intervals [c_j, c_j+1), nothing below c_1: {steps_ok}"]


def check_ridge_ols(cfg: Config) -> tuple:
    design, y = regression_example(cfg, 3)
    fit = ridge_fit(design, y, 0.0)
    beta = ols_fit(design, y)
    difference = max(abs(fit.intercept - beta[0]), float(np.max(np.abs(fit.coefficients - beta[1:]))))
    ok = difference < cfg.tolerance
    return ok, [f"3. ridge_fit(lambda = 0) vs common.fitting.ols_fit, n = {cfg.n_points}, M = {cfg.n_basis}: "
                f"{verdict(ok)}",
                f"   max |difference| of intercept and coefficients below {cfg.tolerance:g}: {ok}"]


def check_ridge_normal_equations(cfg: Config) -> tuple:
    design, y = regression_example(cfg, 4)
    centred, y_centred = design - design.mean(axis=0), y - y.mean()
    worst, minimum_ok = 0.0, True
    penalties = (0.1, 1.0, 10.0, 1000.0)
    for penalty in penalties:
        fit = ridge_fit(design, y, penalty)
        beta = np.linalg.solve(centred.T @ centred + penalty * np.eye(cfg.n_basis), centred.T @ y_centred)
        intercept = y.mean() - design.mean(axis=0) @ beta
        worst = max(worst, abs(fit.intercept - intercept), float(np.max(np.abs(fit.coefficients - beta))))

        def objective(theta):
            return np.sum((y - theta[0] - design @ theta[1:]) ** 2) + penalty * np.sum(theta[1:] ** 2)

        ours = objective(np.concatenate([[fit.intercept], fit.coefficients]))
        found = minimize(objective, np.zeros(cfg.n_basis + 1), method="BFGS").fun
        minimum_ok &= ours <= found * (1 + 1e-8)
    ok = worst < cfg.tolerance and minimum_ok
    return ok, [f"4. ridge_fit(lambda > 0) vs the normal equations, lambda = {penalties}: {verdict(ok)}",
                f"   max |difference| from (Phi_c^T Phi_c + lambda I)^-1 Phi_c^T y_c below {cfg.tolerance:g}: "
                f"{worst < cfg.tolerance}",
                f"   RSS + lambda ||beta||^2 at our solution is not above a numerical minimiser's: {minimum_ok}"]


def check_intercept(cfg: Config) -> tuple:
    design, y = regression_example(cfg, 5)
    shift, worst = 123.0, 0.0
    for penalty in (0.0, 1.0, 100.0):
        base, shifted = ridge_fit(design, y, penalty), ridge_fit(design, y + shift, penalty)
        worst = max(worst, abs(shifted.intercept - base.intercept - shift),
                    float(np.max(np.abs(shifted.coefficients - base.coefficients))))
    shift_ok = worst < cfg.tolerance * 100          # the shift is large: allow its round-off
    raw = ridge_fit(design, y, 0.0, intercept=False)
    no_intercept = max(abs(raw.intercept), float(np.max(np.abs(raw.coefficients
                                                                 - np.linalg.lstsq(design, y, rcond=None)[0]))))
    penalised = ridge_fit(design, y, 10.0, intercept=False)
    normal = np.linalg.solve(design.T @ design + 10.0 * np.eye(cfg.n_basis), design.T @ y)
    no_intercept = max(no_intercept, abs(penalised.intercept), float(np.max(np.abs(penalised.coefficients - normal))))
    raw_ok = no_intercept < cfg.tolerance
    ok = shift_ok and raw_ok
    return ok, [f"5. the intercept is not penalised (lambda = 0, 1, 100); intercept=False: {verdict(ok)}",
                f"   y + {shift:g} moves the intercept by {shift:g} and leaves the coefficients unchanged, within "
                f"{cfg.tolerance * 100:g}: {shift_ok}",
                f"   intercept=False equals lstsq (lambda = 0) and the normal equations (lambda = 10) on the raw columns, "
                f"with intercept 0, within {cfg.tolerance:g}: {raw_ok}"]


def check_df(cfg: Config) -> tuple:
    design, _ = regression_example(cfg, 6)
    centred = design - design.mean(axis=0)
    n, worst = cfg.n_points, 0.0
    penalties = (0.0, 0.1, 10.0, 1000.0)
    for penalty in penalties:
        hat = np.full((n, n), 1.0 / n) + centred @ np.linalg.solve(
            centred.T @ centred + penalty * np.eye(cfg.n_basis), centred.T)
        worst = max(worst, abs(ridge_effective_df(design, penalty) - float(np.trace(hat))))
    trace_ok = worst < cfg.tolerance
    zero_ok = ridge_effective_df(design, 0.0) == cfg.n_basis + 1
    limit_ok = abs(ridge_effective_df(design, 1e15) - 1.0) < 1e-6
    values = [ridge_effective_df(design, penalty) for penalty in (0.0, 1.0, 100.0, 1e4, 1e6)]
    decreasing_ok = all(a > b for a, b in zip(values[:-1], values[1:]))
    ok = trace_ok and zero_ok and limit_ok and decreasing_ok
    return ok, [f"6. ridge_effective_df, M = {cfg.n_basis}: {verdict(ok)}",
                f"   equals the trace of the hat matrix (lambda = {penalties}) within {cfg.tolerance:g}: {trace_ok}",
                f"   M + 1 = {cfg.n_basis + 1} at lambda = 0: {zero_ok}; tends to 1 (lambda = 1e15): {limit_ok}; "
                f"decreasing in lambda: {decreasing_ok}"]


def check_standardiser(cfg: Config) -> tuple:
    rng = rng_for(cfg, 7)
    train = np.column_stack([rng.normal(5.0, 3.0, cfg.n_points), rng.uniform(0, 100, cfg.n_points),
                             np.full(cfg.n_points, 7.0)])
    other = rng.normal(size=(10, 3))
    scaler = fit_standardiser(train)
    z = scaler.transform(train)
    moments_ok = np.allclose(z[:, :2].mean(axis=0), 0.0, atol=1e-12) and np.allclose(z[:, :2].std(axis=0), 1.0)
    constant_ok = np.allclose(z[:, 2], 0.0) and scaler.sd[2] == 1.0
    z_train, z_other = standardise(train, other)
    same_ok = np.array_equal(z_train, z) and np.array_equal(z_other, scaler.transform(other))
    ok = moments_ok and constant_ok and same_ok
    return ok, [f"7. Standardiser (common.fitting.fit_standardiser): {verdict(ok)}",
                f"   training columns get mean 0 and sd 1 (ddof = 0): {moments_ok}; a constant column is left "
                f"unscaled: {constant_ok}",
                f"   standardise(train, other) gives exactly the same numbers: {same_ok}"]


def check_logistic(cfg: Config) -> tuple:
    rng = rng_for(cfg, 8)
    n, n_basis = 200, 3
    design = rng.normal(size=(n, n_basis))
    probability = 1.0 / (1.0 + np.exp(-(0.5 + design @ np.array([1.0, -2.0, 0.5]))))
    labels = (rng.random(n) < probability).astype(int)

    def minimise(penalty: float) -> np.ndarray:
        """argmin of -log L + lambda ||beta||^2 (theta = intercept, beta), by BFGS with the exact gradient."""
        def objective(theta):
            eta = theta[0] + design @ theta[1:]
            loss = np.sum(np.logaddexp(0.0, eta) - labels * eta) + penalty * np.sum(theta[1:] ** 2)
            residual = 1.0 / (1.0 + np.exp(-eta)) - labels
            gradient = np.concatenate([[residual.sum()], design.T @ residual + 2.0 * penalty * theta[1:]])
            return loss, gradient
        return minimize(objective, np.zeros(n_basis + 1), jac=True, method="BFGS", options={"gtol": 1e-10}).x

    lines, worst, converged = [], 0.0, True
    penalties = (0.0, 0.01, 1.0, 10.0, 100.0)
    for penalty in penalties:
        fit = penalised_logistic_fit(design, labels, penalty)
        theta = minimise(penalty)
        difference = max(abs(fit.intercept - theta[0]), float(np.max(np.abs(fit.coefficients - theta[1:]))))
        worst, converged = max(worst, difference), converged and fit.converged
        lines.append(f"   lambda = {penalty:g}: C = {logistic_C_from_penalty(penalty):g}, max |difference| of the "
                     f"coefficients below {cfg.logistic_tolerance:g}: {difference < cfg.logistic_tolerance}; "
                     f"converged: {fit.converged}; ||beta|| = {np.linalg.norm(fit.coefficients):.3f}")
    # A wrong conversion (C = 1 / lambda) must be visibly different, so that the check can fail.
    wrong = np.linalg.norm(penalised_logistic_fit(design, labels, 5.0).coefficients - minimise(10.0)[1:])
    sensitive = wrong > 100 * cfg.logistic_tolerance
    ok = worst < cfg.logistic_tolerance and converged and sensitive
    return ok, [f"8. penalised_logistic_fit: C = 1 / (2 lambda) against the explicit objective -log L + lambda "
                f"||beta||^2 (n = {n}, M = {n_basis}): {verdict(ok)}", *lines,
                f"   the check can tell a wrong conversion: with C = 1 / lambda the coefficients would differ "
                f"clearly: {sensitive}"]


def check_smoothing_df(cfg: Config) -> tuple:
    rng = rng_for(cfg, 11)
    x = np.sort(rng.uniform(10, 80, 40))
    lams = (1e-4, 1e-2, 1.0, 1e2, 1e4, 1e6, 1e8)
    dfs = [smoothing_spline_df(x, lam) for lam in lams]
    decreasing = all(a > b for a, b in zip(dfs[:-1], dfs[1:]))
    ends = dfs[0] > 0.9 * len(x) and abs(dfs[-1] - 2.0) < 0.05
    ok = decreasing and ends
    return ok, [f"11. smoothing-spline df (trace of the smoother matrix), n = {len(x)}: {verdict(ok)}",
                "   lambda " + ", ".join(f"{lam:g}: {d:.2f}" for lam, d in zip(lams, dfs)),
                f"   decreasing in lambda: {decreasing}; near n at small lambda and near 2 at large lambda: {ends}"]


def main(cfg: Config = CONFIG) -> None:
    results = [check_polynomial(cfg), check_other_bases(cfg), check_ridge_ols(cfg), check_ridge_normal_equations(cfg),
               check_intercept(cfg), check_df(cfg), check_standardiser(cfg), check_logistic(cfg),
               check_smoothing_df(cfg)]
    all_ok = all(ok for ok, _ in results)
    lines = ["=== L9 checks of the basis functions and penalised fits (common/basis.py) ===",
             f"  random_seed    : {cfg.random_seed}; synthetic examples from default_rng([{cfg.random_seed}, "
             f"{CHECK_STREAM[0]}, {CHECK_STREAM[1]}, check])",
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
