"""
Lean model-fitting helpers shared by the Lecture 6 scripts (runner/
L6_*.py, and penguins/src/models.py for k-NN) and the Lecture 7 and 8
scripts (runner/ L7_*.py, L8_*.py): least squares, k-nearest neighbours,
feature standardisation, and (Lecture 8) K-fold cross-validation and the
one-standard-error rule.

These are deliberately small, fast functions (a simulation may call them
tens of thousands of times). The runner OLS with standard errors and
diagnostics is runner/src/ols.py; the penguins classifiers with their
reports are penguins/src/models.py.

Least squares (ESL 2.3.1). With an n x p matrix X of feature values and
the n x (p + 1) design matrix [1, X] (a column of ones first, for the
intercept), the fit is

    beta_hat = argmin_beta ||y - [1, X] beta||^2,

computed with np.linalg.lstsq (never forms X^T X).

k-nearest neighbours (ESL 2.3.2). With N_k(x) the k training points
closest to x in Euclidean distance (uniform weights), regression predicts

    f_hat(x) = (1/k) sum_{i in N_k(x)} y_i,

and classification predicts the class c with the largest share of the k
neighbours, P_hat(c | x) = (1/k) #{i in N_k(x): y_i = c}. Both use
scikit-learn's KNeighborsRegressor / KNeighborsClassifier. Ties between
classes (possible for even k) go to the lowest class index, as in
scikit-learn's argmax.

Standardisation (standardise(), and fit_standardiser() for a transformation
that is kept and applied to further points): real and runner features are on different scales, so
before k-NN each feature is centred and scaled with the TRAINING mean and
standard deviation (divided by n, ddof = 0) only, and the same
transformation is applied to the test points. Simulated U[-1, 1] features
already share one scale and are not standardised.

The linear classifiers are in penguins/src/models.py.

In Lecture 6, k is never tuned: it is a fixed value from a script's
config.

Lecture 8 chooses among candidate models (e.g. OLS fits and k-NN for a
grid of k) by K-fold cross-validation (ESL 7.10):
    kfold_indices()          one seeded permutation cut into K validation
                             folds, a partition of range(n) (K = n gives
                             leave-one-out);
    knn_regress_all_k()      k-NN predictions for a whole grid of k at once
                             (the cumulative mean of the responses of the
                             max(k) nearest neighbours);
    cv_fold_mse()            the (K, n_candidates) matrix of validation MSE
                             per fold, the same folds for every candidate;
    cv_summary()             CV estimate (mean over folds) and its standard
                             error, sd over folds (ddof = 1) / sqrt(K);
    paired_difference_se()   mean and standard error of the fold-wise
                             difference between two candidates;
    one_se_choice()          the one-standard-error rule.
The standard error over folds ignores that the folds share training data,
so it is a rough guide, not an exact standard error (ESL 7.10.1).

Random streams (for the Lecture 8 and 9 scripts of every example):
    seed_state()             a fingerprint of the generator a seed list
                             gives (the first 4 words of its SeedSequence
                             state), to check that two streams differ.

Lecture 9 linear smoothers that are not least squares on a basis (used by
slide_graphics/scripts/L9_card_illustrations.py; the smoothing-spline df
is checked by runner/checks/L9_check_basis.py, check 11):
    loess_matrix()
        local linear regression with tricube weights (ISL Algorithm 7.1):
        at a target point x0, the k = ceil(span * n) training points nearest
        to x0 get the weights K_i0 = (1 - (|x_i - x0| / D)^3)^3, D the
        distance to the k-th nearest (the others weight 0), and the fit is
        the value at x0 of the weighted least-squares line through them.
        The fitted values are linear in y: f_hat(x0) = l(x0)^T y, so the
        rows l(x0) form the smoother matrix S and df = trace(S) at the
        training points. A local LINEAR fit reproduces a straight line
        exactly. Implemented in numpy (no statsmodels).
    smoothing_spline(), smoothing_spline_df()
        the cubic smoothing spline of scipy.interpolate.make_smoothing_spline
        (as runner/scripts/L2_runner_fits.py: it minimises
        sum (y_i - g(x_i))^2 + lambda * integral g''(t)^2 dt, lambda in the
        units of x^3 times those of y^2), with the x sorted first (scipy
        needs non-decreasing x; the function raises an error on ties);
        df(lambda) = trace of the smoother matrix, computed by smoothing
        each unit vector e_i and reading the fit at x_i.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_smoothing_spline
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor, NearestNeighbors


def design_matrix(X: np.ndarray) -> np.ndarray:
    """[1, X]: the n x (p + 1) design matrix, intercept column first."""
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(len(X)), X])


def ols_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(p + 1,) least-squares coefficients (intercept first) of y on the n x p features X."""
    beta_hat, *_ = np.linalg.lstsq(design_matrix(X), np.asarray(y, dtype=float), rcond=None)
    return beta_hat


def ols_predict(beta_hat: np.ndarray, X: np.ndarray) -> np.ndarray:
    """(m,) predictions beta_0 + X beta of a least-squares fit at the m x p features X."""
    return beta_hat[0] + np.asarray(X, dtype=float) @ beta_hat[1:]


def ols_fit_predict(X_train, y_train, X_test) -> np.ndarray:
    """Fit least squares on the training data and predict at X_test."""
    return ols_predict(ols_fit(X_train, y_train), X_test)


@dataclass(frozen=True)
class Standardiser:
    """
    The standardisation fitted on a training set: transform(X) = (X - mean)
    / sd with the TRAINING mean and standard deviation of each column
    (ddof = 0), applied to any other points (a validation fold, a plotting
    grid). A constant training column is left unscaled (its sd is replaced
    by 1). standardise() uses it.
    """
    mean: np.ndarray
    sd: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean) / self.sd


def fit_standardiser(X_train: np.ndarray) -> Standardiser:
    """The Standardiser of the training points X_train ((n,) or (n, p))."""
    X_train = np.asarray(X_train, dtype=float)
    mean, sd = X_train.mean(axis=0), X_train.std(axis=0)
    return Standardiser(mean=mean, sd=np.where(sd > 0, sd, 1.0))


def standardise(X_train: np.ndarray, X_test: np.ndarray) -> tuple:
    """
    (Z_train, Z_test): both centred and scaled with the training mean and
    standard deviation of each column (ddof = 0). A constant training
    column is left unscaled (its sd is replaced by 1).
    """
    scaler = fit_standardiser(X_train)
    return scaler.transform(X_train), scaler.transform(X_test)


def _check_k(k: int, n_train: int) -> int:
    k = int(k)
    if not 1 <= k <= n_train:
        raise ValueError(f"k must be between 1 and n_train = {n_train}, got {k}.")
    return k


def knn_regress(X_train, y_train, X_test, k: int) -> np.ndarray:
    """(m,) k-NN regression predictions: mean response of the k nearest training points."""
    X_train = np.asarray(X_train, dtype=float).reshape(len(y_train), -1)
    model = KNeighborsRegressor(n_neighbors=_check_k(k, len(y_train)), weights="uniform")
    model.fit(X_train, np.asarray(y_train, dtype=float))
    return model.predict(np.asarray(X_test, dtype=float).reshape(-1, X_train.shape[1]))


def knn_classifier(X_train, labels, k: int) -> KNeighborsClassifier:
    """A fitted k-NN classifier (Euclidean, uniform weights); labels are class indices."""
    X_train = np.asarray(X_train, dtype=float).reshape(len(labels), -1)
    model = KNeighborsClassifier(n_neighbors=_check_k(k, len(labels)), weights="uniform")
    return model.fit(X_train, np.asarray(labels))


# ----------------------------------------------------------------------
# Lecture 8: cross-validation and model selection
# ----------------------------------------------------------------------
def kfold_indices(n: int, n_folds: int, rng: np.random.Generator) -> list:
    """
    The K = n_folds validation folds of K-fold cross-validation, as a list
    of index arrays: one seeded permutation of range(n) (rng.permutation,
    a single draw) cut into K consecutive pieces of sizes differing by at
    most one (np.array_split). The folds are a partition of range(n);
    n_folds = n gives leave-one-out.
    """
    if not 2 <= n_folds <= n:
        raise ValueError(f"n_folds must be between 2 and n = {n}, got {n_folds}.")
    return np.array_split(rng.permutation(n), n_folds)


def knn_regress_all_k(X_train, y_train, X_eval, ks) -> np.ndarray:
    """
    (len(ks), n_eval) k-NN regression predictions at X_eval for every k in
    ks, row j for ks[j]: one neighbour search for the max(ks) nearest
    training points (Euclidean, scikit-learn NearestNeighbors, as in
    KNeighborsRegressor), then f_hat_k(x) = cumulative mean of their
    responses, (1/k) sum of the k nearest. Equal to knn_regress() for each
    k (uniform weights) up to rounding (checked by
    runner/checks/L8_check_selection.py). Raises ValueError if a k is not
    between 1 and the training-set size.
    """
    y_train = np.asarray(y_train, dtype=float)
    X_train = np.asarray(X_train, dtype=float).reshape(len(y_train), -1)
    X_eval = np.asarray(X_eval, dtype=float).reshape(-1, X_train.shape[1])
    ks = np.array([_check_k(k, len(y_train)) for k in ks])
    _, neighbours = NearestNeighbors(n_neighbors=int(ks.max())).fit(X_train).kneighbors(X_eval)
    cumulative = np.cumsum(y_train[neighbours], axis=1)        # (n_eval, max k): running sums
    return (cumulative[:, ks - 1] / ks).T


def cv_fold_mse(predict_all, X, y, folds: list) -> np.ndarray:
    """
    (n_folds, n_candidates) matrix of validation MSE, one row per fold.

    For fold j, the candidates are fitted on all the other folds and
    evaluated on fold j: predict_all(X_train, y_train, X_val) must return
    an (n_candidates, n_val) array of predictions, one row per candidate.
    Every candidate sees the SAME folds, so the columns can be compared
    fold by fold (paired_difference_se()). Any preprocessing a candidate
    needs (e.g. standardising the features for k-NN) must happen inside
    predict_all, fitted on the training part of the fold only: done once
    on all n points, it would let the validation fold leak into the fit.
    """
    X, y = np.asarray(X), np.asarray(y, dtype=float)
    all_idx = np.arange(len(y))
    rows = []
    for val_idx in folds:
        train_idx = np.setdiff1d(all_idx, val_idx)
        pred = np.asarray(predict_all(X[train_idx], y[train_idx], X[val_idx]), dtype=float)
        rows.append(np.mean((pred - y[val_idx]) ** 2, axis=1))
    return np.array(rows)


def cv_summary(fold_mse: np.ndarray) -> tuple:
    """
    (cv_mean, cv_se) per candidate from the (n_folds, n_candidates) fold
    MSE: the CV estimate, mean over the K folds, and its standard error,
    sd over the folds (ddof = 1) / sqrt(K) (ESL 7.10.1; a rough guide, the
    folds are not independent). With equal fold sizes the mean over folds
    is the mean squared error over all n points; with sizes differing by
    one (np.array_split) it differs from it very slightly.
    """
    fold_mse = np.asarray(fold_mse, dtype=float)
    n_folds = fold_mse.shape[0]
    return fold_mse.mean(axis=0), fold_mse.std(axis=0, ddof=1) / np.sqrt(n_folds)


def paired_difference_se(fold_mse: np.ndarray, i: int, j: int) -> tuple:
    """
    (mean, se) of the fold-wise difference fold_mse[:, i] - fold_mse[:, j]
    between candidates i and j, se = sd (ddof = 1) / sqrt(K). The two
    candidates share the folds, so this se is usually much smaller than
    either candidate's own se: the fold-to-fold variation they have in
    common cancels.
    """
    difference = np.asarray(fold_mse, dtype=float)[:, i] - np.asarray(fold_mse, dtype=float)[:, j]
    return float(difference.mean()), float(difference.std(ddof=1) / np.sqrt(len(difference)))


def one_se_choice(cv_mean, cv_se, simplicity_order) -> int:
    """
    Index of the candidate chosen by the one-standard-error rule (ESL
    7.10): among the candidates whose CV mean is at most the minimum CV
    mean plus the standard error of that minimising candidate, the
    simplest one. simplicity_order[i] is the caller's ranking of candidate
    i (0 = simplest); ranks may tie, and ties are broken by the lower CV
    mean. Which model counts as "simpler" (e.g. k-NN with a larger k) is a
    design choice of the caller, not something the data decide.
    """
    cv_mean, cv_se = np.asarray(cv_mean, dtype=float), np.asarray(cv_se, dtype=float)
    simplicity_order = np.asarray(simplicity_order)
    best = int(np.argmin(cv_mean))
    within = np.flatnonzero(cv_mean <= cv_mean[best] + cv_se[best])
    # Sort the eligible candidates by (rank, CV mean) and take the first.
    order = np.lexsort((cv_mean[within], simplicity_order[within]))
    return int(within[order[0]])


# ----------------------------------------------------------------------
# Random streams
# ----------------------------------------------------------------------
def seed_state(seed_list) -> tuple:
    """A fingerprint of the generator a seed list gives (first 4 words of its SeedSequence state)."""
    return tuple(np.random.SeedSequence(list(seed_list)).generate_state(4).tolist())


# ----------------------------------------------------------------------
# Loess (local linear, tricube)
# ----------------------------------------------------------------------
def loess_matrix(x_train: np.ndarray, x_eval: np.ndarray, span: float) -> np.ndarray:
    """
    (n_eval, n_train) rows l(x0) of the local linear tricube smoother:
    f_hat(x_eval) = loess_matrix(...) @ y_train. span: the fraction of the
    training points in each neighbourhood (k = ceil(span * n), at least 3).
    """
    x_train = np.asarray(x_train, dtype=float).ravel()
    x_eval = np.asarray(x_eval, dtype=float).ravel()
    n = len(x_train)
    k = min(n, max(3, int(np.ceil(span * n))))
    rows = np.zeros((len(x_eval), n))
    for r, x0 in enumerate(x_eval):
        distance = np.abs(x_train - x0)
        nearest = np.argsort(distance, kind="stable")[:k]
        radius = distance[nearest[-1]]
        if radius == 0:
            raise ValueError("loess: the k nearest points all sit at x0 (ties).")
        weights = (1.0 - (distance[nearest] / radius) ** 3) ** 3        # tricube, 0 at the k-th nearest
        design = np.column_stack([np.ones(k), x_train[nearest] - x0])   # local line centred at x0
        weighted = design * weights[:, None]
        # l(x0)^T = e_1^T (B^T W B)^-1 B^T W: the intercept of the weighted least-squares line.
        coefficients = np.linalg.solve(design.T @ weighted, weighted.T)
        rows[r, nearest] = coefficients[0]
    return rows


# ----------------------------------------------------------------------
# Smoothing spline (scipy)
# ----------------------------------------------------------------------
def smoothing_spline(x_train: np.ndarray, y_train: np.ndarray, lam: float):
    """The fitted spline (callable) of make_smoothing_spline, x sorted first; raises an error on tied x."""
    x_train = np.asarray(x_train, dtype=float).ravel()
    order = np.argsort(x_train, kind="stable")
    x_sorted = x_train[order]
    if np.any(np.diff(x_sorted) <= 0):
        raise ValueError("smoothing spline: tied x values; the age data have none (continuous ages).")
    return make_smoothing_spline(x_sorted, np.asarray(y_train, dtype=float)[order], lam=lam)


def smoothing_spline_df(x_train: np.ndarray, lam: float) -> float:
    """df(lambda) = trace(S): sum over i of the spline fitted to the unit vector e_i, read at x_i."""
    x_train = np.asarray(x_train, dtype=float).ravel()
    n = len(x_train)
    return float(sum(smoothing_spline(x_train, np.eye(n)[i], lam)(x_train[i]) for i in range(n)))
