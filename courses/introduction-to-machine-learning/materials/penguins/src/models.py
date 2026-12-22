"""
Shared module: five classifiers behind one interface, for the Lecture 5 and 6 penguins
scripts.

    fitted = fit_classifier(method, train_df, classes, features,
                            priors="empirical", threshold=None,
                            n_neighbors=None)
    fitted.predict_proba(X)   # (m, K) class probabilities
    fitted.predict(X)         # (m,) predicted class index k
    fitted.means, fitted.covariances, fitted.priors   # overlays (generative only)
    lda_log_odds(fitted)      # LDA, K = 2: (beta_0, beta) of the linear log-odds

Methods (K = number of classes, p = number of features):
    "logistic"     logistic regression by maximum likelihood, no penalty:
                   binary for K = 2, multinomial (softmax) for K = 3.
                   Discriminative: it models P(class | x) directly, so the
                   `priors` option does not apply to it (the class
                   proportions of the training data enter through the fit).
    "lda"          Gaussian class densities with one shared covariance.
    "qda"          Gaussian class densities, one covariance per class.
    "naive_bayes"  Gaussian class densities with independent features
                   (diagonal covariance per class).
    "knn"          k-nearest neighbours (Lecture 6), k = n_neighbors (a
                   fixed value, never tuned here): the features are
                   standardised with the training means and standard
                   deviations (divided by n), and P(class | x) is the share
                   of each class among the k nearest training points
                   (Euclidean distance, uniform weights; common/fitting.py).
                   Non-generative: no priors, no means or covariances, so
                   no overlay. Ties between classes (possible for even k)
                   go to the lowest class index.

The three generative methods predict the class with the largest
pi_k f_k(x) (prior times class density, ESL's notation). They are fitted
here with the textbook estimates (ESL section 4.3) rather than with
scikit-learn, so that the means and covariances drawn as overlays are
exactly the ones the classifier uses:
    mean_k        = average of class k's training points
    LDA           pooled covariance, sum over classes of the scatter
                  around each class mean, divided by (n - K)
    QDA           class covariance, divided by (n_k - 1)
    naive Bayes   the diagonal of the QDA covariance, i.e. each class
                  variance divided by (n_k - 1)
(n = number of training points, n_k = those of class k, K = number of
classes; COVARIANCE_NORMALISATION below states the same, and every report
repeats it.)
At p = 1 a covariance is a single variance, so QDA and naive Bayes are the
same model and give identical results.

Priors (generative methods): "empirical" = the class shares in the
training data, "equal" = 1/K each.

Threshold (K = 2 only): the positive class is classes[1]; a point is
assigned to it when its posterior probability is >= threshold. None means
the class with the largest posterior (the same as 0.5 for K = 2).

Logistic regression is fitted on standardized features (better conditioned
for the optimizer; without a penalty the fitted model is the same), and
its coefficients are reported back in the original units. Warnings raised
during the fit (e.g. ConvergenceWarning) are not hidden: they are re-issued,
and kept in fitted.fit_warnings for the report. When a class is linearly
separable from the others, the unpenalised maximum-likelihood coefficients
do not exist (they grow without bound); fitted.separable records this.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.special import softmax
from scipy.stats import multivariate_normal
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from common.fitting import knn_classifier
from penguins.src.data import CLASS_COL, check_classes, check_features

METHODS = ("logistic", "lda", "qda", "naive_bayes", "knn")
GENERATIVE_METHODS = ("lda", "qda", "naive_bayes")
PRIOR_OPTIONS = ("empirical", "equal")
METHOD_NAMES = {
    "logistic": "logistic regression",
    "lda": "linear discriminant analysis (LDA)",
    "qda": "quadratic discriminant analysis (QDA)",
    "naive_bayes": "Gaussian naive Bayes",
    "knn": "k-nearest neighbours (k-NN)",
}
LOGISTIC_MAX_ITER = 10_000

# Covariance normalisation of each method, as fitted below (stated in the reports).
COVARIANCE_NORMALISATION = {
    "logistic": "none: no covariance is estimated (the features are standardized "
                "with standard deviations divided by n before the fit, which does "
                "not change the unpenalised model)",
    "lda": "1/(n - K): one pooled covariance, the within-class scatter summed over classes",
    "qda": "1/(n_k - 1): one covariance per class",
    "naive_bayes": "1/(n_k - 1): one variance per class and feature (diagonal covariance)",
    "knn": "none: no covariance is estimated (the features are standardised with the "
           "training means and standard deviations divided by n, before the distances)",
}


@dataclass
class FittedClassifier:
    """A fitted classifier: see the module docstring for the interface."""
    method: str
    classes: list
    features: list
    priors_option: str | None        # None for logistic regression (does not apply)
    threshold: float | None
    n_train: int
    # Generative methods: priors (K,), means (K, p), covariances (K, p, p).
    priors: np.ndarray | None = None
    means: np.ndarray | None = None
    covariances: np.ndarray | None = None
    covariance_kind: str | None = None   # "shared", "per class" or "diagonal"
    # Logistic regression, in the original feature units: one row per
    # linear predictor (1 for K = 2, the log-odds of classes[1]; K for K = 3).
    intercepts: np.ndarray | None = None
    weights: np.ndarray | None = None
    separable: dict | None = None        # logistic: class name -> separable from the rest?
    fit_warnings: list = field(default_factory=list)
    n_neighbors: int | None = None       # k-NN: k
    _logistic: object = None
    _knn: object = None
    _scale_mean: np.ndarray | None = None
    _scale_sd: np.ndarray | None = None

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """(m, K) class probabilities for an (m, p) array of feature values."""
        X = np.asarray(X, dtype=float)
        if self.method == "logistic":
            return self._logistic.predict_proba((X - self._scale_mean) / self._scale_sd)
        if self.method == "knn":
            return self._knn.predict_proba((X - self._scale_mean) / self._scale_sd)
        return softmax(self.log_weighted_densities(X), axis=1)

    def decision_scores(self, X: np.ndarray) -> np.ndarray:
        """
        (m, K) scores whose largest entry is the predicted class, also with
        a threshold: for K = 2, scores (P_0 t, P_1 (1 - t)) pick class 1
        exactly when P_1 >= t. Used to shade regions and draw boundaries.
        """
        proba = self.predict_proba(X)
        if self.threshold is None:
            return proba
        return proba * np.array([self.threshold, 1.0 - self.threshold])

    def predict(self, X: np.ndarray) -> np.ndarray:
        """(m,) predicted class indices."""
        proba = self.predict_proba(X)
        if self.threshold is None:
            return np.argmax(proba, axis=1)
        return (proba[:, 1] >= self.threshold).astype(int)

    def log_weighted_densities(self, X: np.ndarray) -> np.ndarray:
        """(m, K) log(pi_k f_k(x)), generative methods only."""
        if self.method not in GENERATIVE_METHODS:
            raise ValueError("Class densities exist only for the generative methods "
                             f"{GENERATIVE_METHODS}, not for {self.method!r}.")
        X = np.asarray(X, dtype=float)
        return np.column_stack([
            np.log(self.priors[k])
            + multivariate_normal(self.means[k], self.covariances[k]).logpdf(X).reshape(len(X))
            for k in range(self.n_classes)
        ])

    def weighted_densities(self, X: np.ndarray) -> np.ndarray:
        """(m, K) prior-weighted class densities pi_k f_k(x), generative methods only."""
        return np.exp(self.log_weighted_densities(X))


def fit_classifier(method: str, train_df: pd.DataFrame, classes, features,
                   priors: str = "empirical", threshold: float | None = None,
                   n_neighbors: int | None = None) -> FittedClassifier:
    """
    Fit `method` on train_df (rows labelled by CLASS_COL) and return a FittedClassifier.

    Covariance normalisation per method (n training points, n_k in class k,
    K classes):
        "logistic"     none (no covariance; standardization uses 1/n, no effect on the model)
        "lda"          1/(n - K), pooled over classes
        "qda"          1/(n_k - 1), per class
        "naive_bayes"  1/(n_k - 1), per class and feature (diagonal)
        "knn"          none (no covariance; standardisation uses 1/n)
    n_neighbors: k, required for "knn" (and only for it).
    """
    classes, features = check_classes(classes), check_features(features)
    if (method == "knn") != (n_neighbors is not None):
        raise ValueError("n_neighbors must be given for method 'knn', and only for it.")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}.")
    if priors not in PRIOR_OPTIONS:
        raise ValueError(f"priors must be one of {PRIOR_OPTIONS}, got {priors!r}.")
    if threshold is not None:
        if len(classes) != 2:
            raise ValueError("threshold applies only to K = 2 classes; set it to None for K = 3.")
        if not 0.0 < threshold < 1.0:
            raise ValueError(f"threshold must be in (0, 1), got {threshold}.")

    X = train_df[features].to_numpy(dtype=float)
    y = train_df[CLASS_COL].to_numpy()
    fitted = FittedClassifier(
        method=method, classes=classes, features=features,
        priors_option=None if method in ("logistic", "knn") else priors,
        threshold=threshold, n_train=len(y),
    )
    if method == "logistic":
        _fit_logistic(fitted, X, y)
    elif method == "knn":
        _fit_knn(fitted, X, y, n_neighbors)
    else:
        _fit_generative(fitted, X, y, priors)
    return fitted


def _fit_generative(fitted: FittedClassifier, X: np.ndarray, y: np.ndarray, priors: str) -> None:
    """
    Textbook Gaussian estimates (module docstring) for LDA, QDA and naive Bayes:
    LDA covariance normalised by 1/(n - K) (pooled); QDA covariance by
    1/(n_k - 1) (per class); naive Bayes variances by 1/(n_k - 1) (per class
    and feature).
    """
    K, (n, p) = fitted.n_classes, X.shape
    counts = np.array([np.sum(y == k) for k in range(K)])
    fitted.priors = counts / n if priors == "empirical" else np.full(K, 1.0 / K)
    fitted.means = np.array([X[y == k].mean(axis=0) for k in range(K)])
    class_scatter = [(X[y == k] - fitted.means[k]).T @ (X[y == k] - fitted.means[k]) for k in range(K)]
    if fitted.method == "lda":
        pooled = sum(class_scatter) / (n - K)
        fitted.covariances = np.array([pooled] * K)
        fitted.covariance_kind = "shared"
    else:
        per_class = np.array([class_scatter[k] / (counts[k] - 1) for k in range(K)])
        if fitted.method == "qda":
            fitted.covariances = per_class
            fitted.covariance_kind = "per class"
        else:
            fitted.covariances = np.array([np.diag(np.diag(c)) for c in per_class])
            fitted.covariance_kind = "diagonal"


def _fit_logistic(fitted: FittedClassifier, X: np.ndarray, y: np.ndarray) -> None:
    """
    Unpenalised logistic regression (binary or multinomial), warnings
    surfaced. No covariance is estimated; the features are standardized with
    means and standard deviations normalised by 1/n (no effect on the
    unpenalised model).
    """
    fitted._scale_mean, fitted._scale_sd = X.mean(axis=0), X.std(axis=0)
    Z = (X - fitted._scale_mean) / fitted._scale_sd
    model = LogisticRegression(C=np.inf, max_iter=LOGISTIC_MAX_ITER)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(Z, y)
    fitted._logistic = model
    fitted.fit_warnings = [f"{w.category.__name__}: {str(w.message).splitlines()[0]}" for w in caught]
    for message in fitted.fit_warnings:
        warnings.warn(f"logistic regression fit: {message}", RuntimeWarning, stacklevel=3)

    # Back to the original units: gamma . (x - m) / s + gamma_0 = w . x + b.
    fitted.weights = model.coef_ / fitted._scale_sd
    fitted.intercepts = model.intercept_ - fitted.weights @ fitted._scale_mean

    # Complete separation, one class against the rest (for K = 2, the two
    # checks are the same question).
    names = fitted.classes if fitted.n_classes > 2 else fitted.classes[1:]
    fitted.separable = {
        name: linearly_separable(Z, y == fitted.classes.index(name)) for name in names
    }


def _fit_knn(fitted: FittedClassifier, X: np.ndarray, y: np.ndarray, n_neighbors: int) -> None:
    """
    k-NN on standardised features: means and standard deviations of the
    training data (divided by n); k = n_neighbors, fixed (not tuned).
    """
    fitted.n_neighbors = int(n_neighbors)
    fitted._scale_mean, fitted._scale_sd = X.mean(axis=0), X.std(axis=0)
    fitted._knn = knn_classifier((X - fitted._scale_mean) / fitted._scale_sd, y, n_neighbors)


def linearly_separable(X: np.ndarray, is_positive: np.ndarray) -> bool:
    """
    True if a hyperplane puts all positive points strictly on one side and
    all others on the other: the linear program "find w, b with
    s_i (w . x_i + b) >= 1 for all i" (s_i = +1 or -1) has a solution.
    """
    signs = np.where(is_positive, 1.0, -1.0)
    A_ub = -signs[:, None] * np.column_stack([X, np.ones(len(X))])
    result = linprog(np.zeros(X.shape[1] + 1), A_ub=A_ub, b_ub=-np.ones(len(X)),
                     bounds=[(None, None)] * (X.shape[1] + 1), method="highs")
    return result.status == 0


def lda_log_odds(fitted: FittedClassifier) -> tuple:
    """
    (beta_0, beta) of a fitted LDA model with K = 2 classes: the log
    posterior odds of classes[1] vs. classes[0] are linear in x,
        log(P(1 | x) / P(0 | x)) = beta_0 + beta . x,
    with the shared covariance Sigma, the means mu_k and the priors pi_k:
        beta   = Sigma^-1 (mu_1 - mu_0)                      (p,)
        beta_0 = log(pi_1 / pi_0) - (mu_1 + mu_0) . beta / 2
    in the feature units (at p = 1: beta_1 = (mu_1 - mu_0) / sigma^2).
    """
    if fitted.method != "lda" or fitted.n_classes != 2:
        raise ValueError("lda_log_odds() needs an LDA model with K = 2 classes, "
                         f"got {fitted.method!r} with K = {fitted.n_classes}.")
    beta = np.linalg.solve(fitted.covariances[0], fitted.means[1] - fitted.means[0])
    beta_0 = np.log(fitted.priors[1] / fitted.priors[0]) - 0.5 * (fitted.means[1] + fitted.means[0]) @ beta
    return float(beta_0), beta


# ----------------------------------------------------------------------
# Metrics and report text
# ----------------------------------------------------------------------
def error_rate(true_labels: np.ndarray, predicted_labels: np.ndarray) -> float:
    """Share of misclassified points."""
    return float(np.mean(np.asarray(true_labels) != np.asarray(predicted_labels)))


def format_confusion_matrix(classes, true_labels, predicted_labels) -> list:
    """K x K confusion matrix (rows = true class, columns = predicted) as report lines."""
    matrix = confusion_matrix(true_labels, predicted_labels, labels=range(len(classes)))
    width = max(len(name) for name in classes) + 2
    lines = ["    confusion matrix (rows = true, columns = predicted):",
             "      " + " " * width + "".join(f"{name:>{width}}" for name in classes)]
    for name, row in zip(classes, matrix):
        lines.append("      " + f"{name:>{width}}" + "".join(f"{count:>{width}}" for count in row))
    return lines


def _format_matrix(matrix: np.ndarray, indent: str) -> list:
    return [indent + "  ".join(f"{value:>12.5g}" for value in row) for row in np.atleast_2d(matrix)]


def format_parameters(fitted: FittedClassifier) -> list:
    """The fitted parameters as report lines (coefficients, or priors, means and covariances)."""
    lines = []
    if fitted.method == "knn":
        return [f"  k = {fitted.n_neighbors} nearest neighbours (fixed, not tuned), Euclidean distance "
                "on standardised features, uniform weights",
                f"  covariance normalisation: {COVARIANCE_NORMALISATION['knn']}",
                "  standardisation (training data): "
                + ", ".join(f"{col} mean {m:.4f} sd {sd:.4f}" for col, m, sd in
                            zip(fitted.features, fitted._scale_mean, fitted._scale_sd)),
                "  priors: do not apply to k-NN (the class proportions enter through the neighbours)"]
    if fitted.method == "logistic":
        lines.append(f"  covariance normalisation: {COVARIANCE_NORMALISATION['logistic']}")
        lines.append("  priors: do not apply to logistic regression (it models the posterior "
                     "directly; the class proportions enter through the fit)")
        if fitted.n_classes == 2:
            lines.append(f"  log-odds of {fitted.classes[1]} vs. {fitted.classes[0]} = "
                         "beta_0 + sum_j beta_j x_j:")
            rows = [("", fitted.intercepts[0], fitted.weights[0])]
        else:
            lines.append("  softmax: P(class k | x) proportional to exp(beta_k0 + sum_j beta_kj x_j)"
                         " (coefficients defined up to a common shift):")
            rows = [(f" {name}", b, w) for name, b, w in
                    zip(fitted.classes, fitted.intercepts, fitted.weights)]
        for name, b, w in rows:
            terms = ", ".join(f"{col} {wj:.5g}" for col, wj in zip(fitted.features, w))
            lines.append(f"   {name} intercept {b:.5g}; {terms}")
        for name, separable in fitted.separable.items():
            lines.append(f"  {name} linearly separable from the rest (training data): "
                         f"{'yes' if separable else 'no'}")
        if any(fitted.separable.values()):
            lines.append("  -> complete separation: the maximum-likelihood coefficients do not "
                         "exist (they grow without bound); the values above are where the "
                         "optimizer stopped. The decision boundary is still meaningful.")
        lines.append("  fit warnings: " + ("; ".join(fitted.fit_warnings) if fitted.fit_warnings
                                           else "none"))
        return lines

    lines.append(f"  priors ({fitted.priors_option}): "
                 + ", ".join(f"{name} {pi:.4f}" for name, pi in zip(fitted.classes, fitted.priors)))
    lines.append(f"  covariance normalisation: {COVARIANCE_NORMALISATION[fitted.method]}")
    lines.append(f"  covariance: {fitted.covariance_kind}; features in the order "
                 + ", ".join(fitted.features))
    for k, name in enumerate(fitted.classes):
        lines.append(f"  {name}: mean " + ", ".join(f"{m:.4f}" for m in fitted.means[k]))
        if fitted.covariance_kind != "shared":
            lines.append("    covariance:")
            lines += _format_matrix(fitted.covariances[k], "      ")
    if fitted.covariance_kind == "shared":
        lines.append("  shared covariance:")
        lines += _format_matrix(fitted.covariances[0], "      ")
    return lines
