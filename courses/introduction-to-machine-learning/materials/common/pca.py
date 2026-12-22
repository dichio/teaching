"""
Principal component analysis, shared by every example (Lecture 10: the
penguins in 2D, materials/penguins/scripts/L10_penguin_pca.py; Lecture 11:
the fish eigenshapes, materials/fish/scripts/L11_fish_pca.py (its
figures and animations) and fish/src/; the K-means elbow of
penguins/scripts/L11_penguin_kmeans.py). Shared module, not a figure
script.

    fit_pca(X, standardise, sign_reference)  the PCA of an n x p data matrix
    PCAResult.transform(X)                   scores z of new rows
    PCAResult.reconstruct(scores, q)         rows rebuilt from their first q scores
    pve_table(result)                        PVE and cumulative PVE

The linear algebra (ISL 12.2, ESL 14.5.1). Centre the columns of X (and,
with standardise=True, divide each by its standard deviation, so every
feature has variance 1): call the result Xc, n x p. The empirical
covariance matrix is S = Xc^T Xc / (n - ddof). Its eigenvectors v_1, ...,
v_p (unit norm, orthogonal) are the principal component directions (the
loading vectors), and its eigenvalues lambda_1 >= ... >= lambda_p are the
variances of the principal components, the scores z_ik = v_k^T (x_i - xbar)
along them; sum_k lambda_k is the total variance (trace of S), so
PVE_k = lambda_k / sum_j lambda_j.

Normalisation, ddof (fit_pca's argument, default DEFAULT_DDOF = 0): the
course divides by n (ddof = 0, ISL and ESL: S = (1/n) Xc^T Xc). Shlens's
tutorial, NumPy's np.cov and scikit-learn's PCA divide by n - 1 (ddof = 1,
the unbiased estimate). The choice is a common factor: the directions v_k,
the scores, the PVE and the reconstructions do not depend on it; every
eigenvalue (and every variance) is multiplied by n / (n - 1) when going from
ddof = 0 to ddof = 1. The standard deviations used by standardise=True use
the same ddof, so that the standardised features have variance exactly 1 and
S is exactly their correlation matrix under either convention.

Why the SVD rather than an eigendecomposition of S: write Xc = U D V^T
(thin SVD: U n x r with orthonormal columns, D diagonal with the singular
values d_1 >= ... >= d_r >= 0, V p x r with orthonormal columns, r =
min(n, p)). Then Xc^T Xc = V D^2 V^T, so the columns of V are the
eigenvectors of S and lambda_k = d_k^2 / (n - ddof); the scores are
Xc V = U D. The SVD works on Xc itself, never forms Xc^T Xc (which squares
the condition number and loses about half the significant digits of the
small eigenvalues), and gives loadings, eigenvalues and scores at once.

Reconstruction with q components: x_hat_i = xbar + sum_{k <= q} z_ik v_k
(times the scale, then plus the mean, when standardised). It is the best
rank-q approximation of the centred data in squared error (Eckart-Young),
and its mean squared error per row is sum_{k > q} lambda_k (n - ddof) / n
(exactly sum_{k > q} lambda_k with the course's ddof = 0).

Sign convention. An eigenvector is defined only up to its sign (v and -v
are both unit eigenvectors), and the sign the SVD returns can change with
the platform or a tiny change of the data. To make reruns give the same
figures, fit_pca() fixes it: with sign_reference=None (the penguins), the
loading of largest magnitude of each v_k is made positive; with
sign_reference=j (an index; the fish use the tail segment, j = p - 1), the
j-th loading of each v_k is made positive, unless it is below 1e-8 in
magnitude, in which case the largest-magnitude rule is used for that
component (reported in PCAResult.sign_rule). Ties: loadings within 1e-9
of the largest magnitude count as tied and the first of them is used (two
standardised features give v = (1, 1)/sqrt(2) and (-1, 1)/sqrt(2), whose
magnitudes are equal up to round-off). Scores flip with their
loadings, so reconstructions never change.

Checked against sklearn.decomposition.PCA in the Lecture 10 reports
(explained variance ratios equal, loadings equal up to sign, eigenvalues
equal after rescaling sklearn's explained_variance_, which divides by
n - 1, by (n - 1) / (n - ddof)). compare_with_sklearn() prints the largest
differences (the default, kept for the fish reports) or, with
verdict_only=True (the penguins), only the tolerances and
PASS / FAIL: the differences are round-off, which depends on the BLAS/LAPACK
under numpy, so a report that prints them is not byte-stable across
environments.

Notation (docs/notations.md and the Lecture 10 slides): X n x p data
matrix, x_i an observation, v_k the k-th principal component direction
(loading vector), lambda_k its eigenvalue (the variance of the k-th
principal component), z_ik the k-th score of observation i, q the number of
components kept, PVE_k = lambda_k / sum_j lambda_j. In code: loadings[k]
is v_{k+1} (rows), scores[:, k] is z_{., k+1}.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

from dataclasses import dataclass

import numpy as np

DEFAULT_DDOF = 0         # covariance divisor n - ddof: 0 = 1/n (the course: ISL, ESL); 1 = 1/(n - 1)
SIGN_TOLERANCE = 1e-8    # a reference loading smaller than this cannot fix the sign
TIE_TOLERANCE = 1e-9     # loadings this close to the largest magnitude count as tied (the first one is used)


@dataclass
class PCAResult:
    """The fitted PCA. Arrays: mean (p,), scale (p,), loadings (r, p), eigenvalues (r,), scores (n, r)."""
    mean: np.ndarray          # xbar, the column means of X (original units)
    scale: np.ndarray         # column standard deviations (divisor n - ddof) if standardised, else ones
    loadings: np.ndarray      # row k = v_{k+1}, unit norm, orthogonal rows
    eigenvalues: np.ndarray   # lambda_k = d_k^2 / (n - ddof), decreasing
    scores: np.ndarray        # z_ik = v_k^T (x_i - xbar) / scale (column k = component k+1)
    standardised: bool
    sign_rule: list           # per component, the rule that fixed its sign
    ddof: int = DEFAULT_DDOF  # the covariance divisor is n - ddof

    @property
    def pve(self) -> np.ndarray:
        """Proportion of variance explained, PVE_k = lambda_k / sum_j lambda_j."""
        return self.eigenvalues / self.eigenvalues.sum()

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scores (m, r) of rows X (m, p) given in the original units."""
        return ((np.asarray(X, dtype=float) - self.mean) / self.scale) @ self.loadings.T

    def reconstruct(self, scores: np.ndarray, q: int) -> np.ndarray:
        """Rows (m, p), original units, rebuilt from the first q columns of scores (m, >= q)."""
        scores = np.atleast_2d(scores)
        return self.mean + (scores[:, :q] @ self.loadings[:q]) * self.scale


def fit_pca(X: np.ndarray, standardise: bool = False, sign_reference: int = None,
            ddof: int = DEFAULT_DDOF) -> PCAResult:
    """
    PCA of the n x p matrix X (rows = observations) by the SVD of the
    column-centred (optionally standardised) matrix; see the module docstring
    for the linear algebra, the normalisation ddof (covariance divisor
    n - ddof; default 0, i.e. 1/n) and the sign convention.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if n < 2:
        raise ValueError("PCA needs at least two observations.")
    mean = X.mean(axis=0)
    scale = X.std(axis=0, ddof=ddof) if standardise else np.ones(p)   # same divisor as S: variance exactly 1
    if np.any(scale == 0):
        raise ValueError("a feature is constant: it cannot be standardised.")
    Xc = (X - mean) / scale
    U, d, Vt = np.linalg.svd(Xc, full_matrices=False)     # Xc = U diag(d) Vt
    eigenvalues = d ** 2 / (n - ddof)                      # variances of the scores (divisor n - ddof)
    loadings, rules = Vt.copy(), []
    for k in range(len(loadings)):
        if sign_reference is not None and abs(loadings[k, sign_reference]) >= SIGN_TOLERANCE:
            j, rule = sign_reference, f"loading {sign_reference} positive"
        else:
            magnitude = np.abs(loadings[k])
            j = int(np.flatnonzero(magnitude >= magnitude.max() - TIE_TOLERANCE)[0])   # first of near-ties
            rule = f"largest loading (index {j}) positive"
        if loadings[k, j] < 0:
            loadings[k] = -loadings[k]
        rules.append(rule)
    scores = Xc @ loadings.T                               # = U D with the signs fixed
    return PCAResult(mean=mean, scale=scale, loadings=loadings, eigenvalues=eigenvalues, scores=scores,
                     standardised=standardise, sign_rule=rules, ddof=ddof)


def pve_table(result: PCAResult) -> list:
    """Report lines: k, lambda_k, PVE_k and the cumulative PVE, one line per component."""
    cumulative = np.cumsum(result.pve)
    return [f"    {k + 1:>2}  lambda = {lam:.6g}   PVE = {100 * pve:6.2f} %   cumulative {100 * cum:6.2f} %"
            for k, (lam, pve, cum) in enumerate(zip(result.eigenvalues, result.pve, cumulative))]


def compare_with_sklearn(X: np.ndarray, result: PCAResult, verdict_only: bool = False) -> list:
    """
    Report lines comparing result with sklearn.decomposition.PCA on the same (scaled) matrix: largest
    difference of the PVE, of the loadings up to sign, and of the eigenvalues after rescaling sklearn's
    explained_variance_ (divisor n - 1) to the divisor n - ddof of result. Tolerances: PVE 1e-10, loadings
    1e-6, eigenvalues 1e-9 lambda_1. verdict_only=False (default) prints the differences, True only the
    tolerances and the verdict (byte-stable across BLAS/LAPACK builds). scikit-learn is only needed for
    this check.
    """
    from sklearn.decomposition import PCA
    Xs = (np.asarray(X, dtype=float) - result.mean) / result.scale
    reference = PCA().fit(Xs)
    r = len(result.eigenvalues)
    pve_diff = np.abs(reference.explained_variance_ratio_[:r] - result.pve[:r]).max()
    signs = np.sign(np.sum(reference.components_[:r] * result.loadings, axis=1))
    loading_diff = np.abs(reference.components_[:r] * signs[:, None] - result.loadings).max()
    n = len(Xs)
    rescaled = reference.explained_variance_[:r] * (n - 1) / (n - result.ddof)   # sklearn divides by n - 1
    lambda_diff = np.abs(rescaled - result.eigenvalues[:r]).max()
    lambda_ok = lambda_diff <= 1e-9 * result.eigenvalues[0]                     # relative to lambda_1
    verdict = 'PASS' if pve_diff < 1e-10 and loading_diff < 1e-6 and lambda_ok else 'FAIL'
    if verdict_only:
        return [f"  check against sklearn.decomposition.PCA: |PVE difference| < 1e-10, |eigenvalue difference| <= "
                f"1e-9 lambda_1 (sklearn's rescaled by (n - 1)/(n - {result.ddof})), |loading difference| up to sign "
                f"< 1e-6: {verdict} (sklearn signs flipped on {int((signs < 0).sum())} of {r} components)"]
    return [f"  check against sklearn.decomposition.PCA: max |PVE difference| {pve_diff:.2e}, "
            f"max |eigenvalue difference| {lambda_diff:.2e} (sklearn's rescaled by (n - 1)/(n - {result.ddof})), "
            f"max |loading difference| up to sign "
            f"{loading_diff:.2e} ({'PASS' if pve_diff < 1e-10 and loading_diff < 1e-6 and lambda_ok else 'FAIL'}; "
            f"sklearn signs flipped on {int((signs < 0).sum())} of {r} components)"]
