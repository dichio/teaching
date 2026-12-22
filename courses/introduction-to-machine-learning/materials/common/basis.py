"""
Shared module (Lecture 9, basis functions and regularisation): the basis
functions and the penalised fits used by both Lecture 9 examples, the
runner age data (regression, runner/scripts/L9_age_*.py) and the penguin
sex data (classification, penguins L9 scripts). Small functions, no
framework; checked by runner/checks/L9_check_basis.py.

Basis functions. A basis turns the n x p inputs into an n x M matrix whose
column j is phi_j evaluated at the n points (WITHOUT the column of ones:
the intercept is handled by the fits below, which never penalise it). The
design matrix Phi of the slides is [1, basis], n x (M + 1).
    polynomial_exponents()  the monomials of total degree 1..d and their order;
    polynomial_basis()      p = 1: x, x^2, ..., x^d; p = 2: every monomial
                            x_1^a x_2^b with 1 <= a + b <= d, i.e.
                            (d + 1)(d + 2)/2 - 1 columns;
    gaussian_basis()        phi_j(x) = exp(-||x - mu_j||^2 / (2 s^2));
    grid_centres()          m evenly spaced centres per axis;
    step_basis()            indicators of the intervals between cut points
                            (the first interval is absorbed by the intercept);

Penalised fits (ISL 6.2.1 convention; lambda is "penalty" in code).
    Regression (ridge): minimise over beta_0, beta
        RSS + lambda ||beta||^2
            = sum_i (y_i - beta_0 - phi(x_i)^T beta)^2 + lambda sum_j beta_j^2.
    The intercept beta_0 is not penalised: with the columns of the basis
    and y centred, beta_hat = (Phi^T Phi + lambda I)^{-1} Phi^T y and
    beta_0_hat = mean(y) - mean(phi)^T beta_hat. With intercept=False
    there is no beta_0 (f(x) = sum_j beta_j phi_j(x), e.g. a Gaussian
    basis whose bumps carry the level themselves) and nothing is centred. ridge_fit() computes it
    from the singular value decomposition of the centred basis (no matrix
    is inverted); lambda = 0 is least squares by np.linalg.lstsq (the
    minimum-norm solution if the basis is rank deficient).
    ridge_effective_df(): df(lambda) = 1 + sum_j d_j^2 / (d_j^2 + lambda),
    d_j the singular values of the centred basis (the 1 is the intercept):
    the trace of the hat matrix.
    Classification (penalised logistic regression): minimise
        -log L(beta_0, beta) + lambda ||beta||^2,
    -log L the SUM over the n points of the cross-entropy. scikit-learn's
    LogisticRegression minimises C * (sum of the cross-entropy) + (1/2)
    ||w||^2, the same problem with C = 1 / (2 lambda)
    (logistic_C_from_penalty()); lambda = 0 is the unpenalised fit (C =
    infinity). penalised_logistic_fit() returns the convergence status.

Standardisation is the caller's job (common.fitting.fit_standardiser():
the raw inputs before a polynomial basis is built, then the basis columns
before ridge, each with the statistics of the data the model is fitted
on). The penalty is not invariant to the scale of the columns; least
squares (lambda = 0) is.

Notation (docs/notations.md, and settled for Lecture 9): phi_j the basis
functions, M their number (without the intercept), Phi the design matrix,
beta the coefficients, lambda the penalty, d the polynomial degree, n
observations, p features. Code: design (the n x M basis matrix), penalty,
degree, n_basis.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression


def _as_2d(x: np.ndarray) -> np.ndarray:
    """(n, p) float array from (n,) (one feature) or (n, p)."""
    x = np.asarray(x, dtype=float)
    return x.reshape(-1, 1) if x.ndim == 1 else x


# ----------------------------------------------------------------------
# Basis functions
# ----------------------------------------------------------------------
def polynomial_exponents(n_features: int, degree: int) -> list:
    """
    The exponents of the monomials of total degree 1..degree, in the order
    of the columns of polynomial_basis(): by total degree, and within a
    total degree by decreasing power of the first feature.
        p = 1: (1,), (2,), ..., (d,)                 x, x^2, ..., x^d
        p = 2: (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), ...
               x_1, x_2, x_1^2, x_1 x_2, x_2^2, x_1^3, ...
    (the order of scikit-learn's PolynomialFeatures without its constant
    column). Only p = 1 and p = 2 are implemented.
    """
    if n_features not in (1, 2):
        raise ValueError(f"polynomial_basis is implemented for p = 1 and p = 2, not p = {n_features}.")
    if int(degree) != degree or degree < 1:
        raise ValueError(f"degree must be an integer >= 1, got {degree}.")
    if n_features == 1:
        return [(total,) for total in range(1, int(degree) + 1)]
    return [(total - b, b) for total in range(1, int(degree) + 1) for b in range(total + 1)]


def polynomial_basis(x: np.ndarray, degree: int) -> np.ndarray:
    """
    (n, M) polynomial basis of x ((n,) or (n, 1): p = 1; (n, 2): p = 2):
    one column per monomial of polynomial_exponents(p, degree). M = d for
    p = 1 and (d + 1)(d + 2)/2 - 1 for p = 2. No constant column.
    """
    x = _as_2d(x)
    exponents = polynomial_exponents(x.shape[1], degree)
    return np.column_stack([np.prod(x ** np.array(e), axis=1) for e in exponents])


def grid_centres(lo, hi, m: int, p: int = 1) -> np.ndarray:
    """
    Evenly spaced centres, m per axis, from lo to hi (both included).
    p = 1: (m,) array. p = 2: (m^2, 2) array, the grid of the m values of
    each axis (lo and hi are then pairs, or numbers used for both axes),
    first axis varying slowest.
    """
    if p == 1:
        return np.linspace(float(lo), float(hi), m)
    if p != 2:
        raise ValueError(f"grid_centres is implemented for p = 1 and p = 2, not p = {p}.")
    lo, hi = np.broadcast_to(lo, 2).astype(float), np.broadcast_to(hi, 2).astype(float)
    first, second = np.meshgrid(np.linspace(lo[0], hi[0], m), np.linspace(lo[1], hi[1], m), indexing="ij")
    return np.column_stack([first.ravel(), second.ravel()])


def gaussian_basis(x: np.ndarray, centres: np.ndarray, width: float) -> np.ndarray:
    """
    (n, M) Gaussian basis: phi_j(x) = exp(-||x - mu_j||^2 / (2 s^2)), mu_j
    the rows of centres ((M,) for p = 1, (M, p) otherwise) and s = width,
    the same for every basis function (in the units of x). No constant column.
    """
    x = _as_2d(x)
    centres = np.asarray(centres, dtype=float).reshape(-1, x.shape[1])
    if width <= 0:
        raise ValueError(f"width must be positive, got {width}.")
    squared_distance = ((x[:, None, :] - centres[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-squared_distance / (2.0 * width ** 2))


def step_basis(x: np.ndarray, cutpoints) -> np.ndarray:
    """
    (n, K) step-function basis of a single feature x for the K increasing
    cut points c_1 < ... < c_K: column j is the indicator of c_j <= x <
    c_{j+1} (the last one of x >= c_K). The first interval, x < c_1, has no
    column: it is absorbed by the intercept, so with least squares the
    intercept is the mean response of the first interval and beta_j the
    difference between interval j's mean and it.
    """
    x = np.asarray(x, dtype=float).ravel()
    cutpoints = np.asarray(cutpoints, dtype=float)
    if cutpoints.ndim != 1 or len(cutpoints) < 1 or np.any(np.diff(cutpoints) <= 0):
        raise ValueError("cutpoints must be a strictly increasing 1D list with at least one value.")
    interval = np.searchsorted(cutpoints, x, side="right")       # 0 = below c_1, ..., K = at or above c_K
    return (interval[:, None] == np.arange(1, len(cutpoints) + 1)[None, :]).astype(float)


# ----------------------------------------------------------------------
# Ridge regression (intercept not penalised)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class LinearFit:
    """A fitted linear model on a basis: predict(design) = intercept + design @ coefficients."""
    intercept: float
    coefficients: np.ndarray      # (M,), one per column of the basis
    penalty: float

    def predict(self, design: np.ndarray) -> np.ndarray:
        return self.intercept + np.asarray(design, dtype=float) @ self.coefficients


def _centred(design: np.ndarray) -> tuple:
    design = np.asarray(design, dtype=float)
    if design.ndim != 2:
        raise ValueError("design must be an n x M matrix (the basis, without the column of ones).")
    column_means = design.mean(axis=0)
    return design - column_means, column_means


def ridge_fit(design: np.ndarray, y: np.ndarray, penalty: float, intercept: bool = True) -> LinearFit:
    """
    Ridge regression of y on the n x M basis matrix design (no column of
    ones): minimises RSS + penalty * ||beta||^2 with an unpenalised
    intercept (columns and y centred, see the module docstring).
    intercept=False: no intercept at all (the fit is design @ beta, the
    intercept of the returned LinearFit is 0); nothing is centred.
    penalty = 0: least squares (np.linalg.lstsq; minimum norm if rank
    deficient). penalty > 0: from the SVD of the centred basis U D V^T,
    beta_hat = V diag(d_j / (d_j^2 + penalty)) U^T y. No matrix is inverted.
    """
    if penalty < 0:
        raise ValueError(f"penalty must be >= 0, got {penalty}.")
    centred, column_means = _centred(design)
    y = np.asarray(y, dtype=float)
    y_mean = y.mean()
    if not intercept:          # no intercept: fit the raw columns to the raw y
        centred, column_means, y_mean = np.asarray(design, dtype=float), np.zeros(centred.shape[1]), 0.0
    if penalty == 0:
        coefficients, *_ = np.linalg.lstsq(centred, y - y_mean, rcond=None)
    else:
        U, singular, Vt = np.linalg.svd(centred, full_matrices=False)
        coefficients = Vt.T @ ((singular / (singular ** 2 + penalty)) * (U.T @ (y - y_mean)))
    return LinearFit(intercept=float(y_mean - column_means @ coefficients), coefficients=coefficients,
                     penalty=float(penalty))


def ridge_effective_df(design: np.ndarray, penalty: float) -> float:
    """
    Effective degrees of freedom of ridge_fit(): df(lambda) = 1 + sum_j
    d_j^2 / (d_j^2 + lambda) over the singular values d_j of the centred
    basis; the 1 is the unpenalised intercept. It is the trace of the hat
    matrix; M + 1 at lambda = 0 for a full-rank basis (in general 1 + the
    numerical rank), and tends to 1 as lambda grows.
    """
    centred, _ = _centred(design)
    singular = np.linalg.svd(centred, compute_uv=False)
    if penalty == 0:       # count the non-zero singular values (np.linalg.matrix_rank's tolerance)
        tolerance = singular.max() * max(centred.shape) * np.finfo(float).eps if singular.size else 0.0
        return 1.0 + float(np.sum(singular > tolerance))
    return 1.0 + float(np.sum(singular ** 2 / (singular ** 2 + penalty)))


# ----------------------------------------------------------------------
# Penalised logistic regression (intercept not penalised)
# ----------------------------------------------------------------------
def logistic_C_from_penalty(penalty: float) -> float:
    """
    scikit-learn's C for our lambda. We minimise -log L + lambda ||beta||^2
    (-log L = the sum of the cross-entropy over the n points);
    LogisticRegression minimises C * (-log L) + (1/2) ||w||^2. Dividing the
    latter by C gives -log L + ||w||^2 / (2 C), so lambda = 1 / (2 C), i.e.
    C = 1 / (2 lambda); lambda = 0 is C = infinity (no penalty). Checked
    numerically by runner/checks/L9_check_basis.py.
    """
    if penalty < 0:
        raise ValueError(f"penalty must be >= 0, got {penalty}.")
    return np.inf if penalty == 0 else 1.0 / (2.0 * penalty)


@dataclass(frozen=True)
class LogisticFit:
    """
    A fitted two-class logistic model on a basis: log_odds(design) = eta =
    intercept + design @ coefficients, predict_proba = P(label 1) =
    1 / (1 + exp(-eta)). converged: the solver stopped normally before
    max_iter (no ConvergenceWarning; lbfgs can also stop early on a failed
    line search, which scikit-learn reports as a warning); warning: its
    first line, or "".
    """
    intercept: float
    coefficients: np.ndarray
    penalty: float
    converged: bool
    n_iterations: int
    warning: str = ""

    def log_odds(self, design: np.ndarray) -> np.ndarray:
        return self.intercept + np.asarray(design, dtype=float) @ self.coefficients

    def predict_proba(self, design: np.ndarray) -> np.ndarray:
        return expit(self.log_odds(design))          # 1 / (1 + exp(-eta)), without overflow for large |eta|


def penalised_logistic_fit(design: np.ndarray, labels: np.ndarray, penalty: float, max_iter: int = 10_000,
                           tol: float = 1e-8) -> LogisticFit:
    """
    Two-class logistic regression of the 0 / 1 labels on the n x M basis
    matrix design (no column of ones), minimising -log L + penalty *
    ||beta||^2 with an unpenalised intercept: scikit-learn's
    LogisticRegression (lbfgs) with C = logistic_C_from_penalty(penalty)
    (penalty = 0: no penalty). The convergence status is returned (not
    converged: the solver reached max_iter or stopped with a
    ConvergenceWarning, which is recorded in the result instead of being
    printed; expect it, with huge coefficients, when the classes are
    separable and penalty = 0).
    """
    labels = np.asarray(labels)
    if set(np.unique(labels).tolist()) != {0, 1}:
        raise ValueError("labels must be 0 / 1 with both classes present.")
    model = LogisticRegression(C=logistic_C_from_penalty(penalty), l1_ratio=0.0, solver="lbfgs", tol=tol,
                               max_iter=max_iter)
    with warnings.catch_warnings(record=True) as caught:      # recorded and returned, not printed
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(np.asarray(design, dtype=float), labels)
    messages = [str(w.message).splitlines()[0] for w in caught if issubclass(w.category, ConvergenceWarning)]
    n_iterations = int(model.n_iter_[0])
    return LogisticFit(intercept=float(model.intercept_[0]), coefficients=model.coef_[0].copy(),
                       penalty=float(penalty), converged=n_iterations < max_iter and not messages,
                       n_iterations=n_iterations, warning=messages[0] if messages else "")
