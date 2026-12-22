"""
Model assessment and selection on the distance-only runner model: the
pieces shared by the Lecture 7 and Lecture 8 scripts (runner/scripts/
L7_*.py: Part I of Lecture 7, generalisation and bias-variance;
L8_*.py: Lecture 8, assessment and selection).

Data. The distance-only runner model of runner/src/generator.py,
generated IN MEMORY (nothing is written to runner/data/, the presets and
the CSVs are untouched):

    pace = f(d) + eps,   f(d) = 60 / (15 d^-0.1) = 4 d^0.1,   eps ~ N(0, sigma^2),

with d the race distance in km (a mixture of uniforms that oversamples
1-10 km, over 1-42 km) and pace in min/km; sigma =
SelectionSetup.noise_sd = 0.2 min/km. In the notation of the course Y is
the random pace and y a realisation; the code says pace_min_per_km. f is
the generator's true_pace_min_per_km column, the "oracle" (unknown in
practice), never used to fit or select a model.

Notation of the Lecture 8 slides. The "development part" of the code is
the data we fit and cross-validate on, D (calligraphic) of size n on the
slides; the test part is D_test of size n_test. The code keeps the names
n_dev, distance_dev, pace_dev; docstrings, reports and figure labels of
new code say D and n. The folds are D_1 ... D_K (K = n_folds, capital),
k (lowercase) is always the number of neighbours. R(f_hat_D) is the
generalisation error of a fitted function (here the oracle error,
which needs the true f) and R_hat_test its estimate on D_test.

Pieces:
    SelectionSetup   frozen settings (noise sd, n_dev, n_test, K, n_oracle,
                     the k grid) and the generator Config they imply;
    draw_sample()    n rows of the model: distance, pace, true pace;
    draw_dataset()   ONE dataset of n_dev + n_test rows, split once by a
                     seeded permutation into a development part (for
                     fitting and cross-validation) and a test part (used
                     once, at the end);
    draw_oracle()    a separate large sample (n_oracle distances with
                     their true pace) on which the oracle error of a
                     fitted model is computed;
    CandidateSpec, candidate_specs(), predict_candidates()
                     a candidate stated explicitly (key, family, k), and
                     the predictions of a list of specs, one row each, in
                     their order (one k-NN search for all the k-NN specs);
    candidate_list(), candidates_predict_all()
                     the candidates of a k grid, in a fixed order: row 0
                     OLS on distance, row 1 OLS on log distance, rows 2..
                     k-NN on distance for every k of the grid (built from
                     candidate_specs(ks), so the two routes agree exactly;
                     checked by runner/checks/L8_check_selection.py);
    cross_validate() K-fold CV of a list of specs, the same folds for all;
    oracle_mse()     sigma^2 + mean (f_hat - f)^2 over the oracle points;
    run_protocol()   the whole protocol on one dataset, for a k grid
                     (the removed L8_cv_knn.py, L8_protocol.py) or a list of specs
                     (L8_showcase_oracle.py): K-fold CV of every candidate
                     on the development part (the same folds for all), the
                     winner by minimum CV and by the one-SE rule, every
                     candidate refitted on the whole development part, the
                     winner's squared errors on the test part (used once)
                     and every candidate's oracle error (needs the true f);
    Lecture 8 showcase (the section at the end; L8_showcase.py and
    L8_showcase_oracle.py): the four candidates SHOWCASE_THREE /
    SHOWCASE_FOUR with labels, styles and simplicity ranks (candidates =
    "three"); the "grid" candidates: the line against k-NN with k chosen
    by CV on a grid (showcase_k_grid(), grid_specs(), run_protocol_khat(),
    and Slots, the candidate slots OLS d, k-NN(k_hat), OLS log d with
    their labels, tags and styles); and the seed registry of the L7 / L8
    scripts with seed_collisions() (its generator fingerprint seed_state() is in
    common/fitting.py). The setup, the
    data view, the scores and the figure helpers of the showcase are in
    runner/src/showcase.py.

Random numbers: every draw comes from np.random.default_rng([random_seed,
*indices]) with documented indices; the order of the draws inside one
generator is part of the definition (draw_dataset: the generator's
distance then noise draws, then the permutation). rngs_for() gives the
data and fold generators of one dataset, oracle_rng() the oracle sample's.
NOTE: numpy pads a seed list with zeros, so default_rng([a, b, 0]) is the
same generator as default_rng([a, b]). Several existing streams therefore
coincide (e.g. the L7 training set r = 0, [seed, 0, 0], and the L8
dataset 0 come from the same generator; so do L7_three_datasets' D',
[seed, 1], and the L7 training set r = 1, [seed, 1, 0]); they are kept
(changing a seed would change the figures). The showcase streams end in a non-zero tag
(showcase.SHOWCASE_TAG), and seed_collisions() compares streams by
generator state.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import math
from dataclasses import dataclass, replace

import numpy as np

from common.fitting import cv_fold_mse, cv_summary, knn_regress_all_k, ols_fit_predict, one_se_choice, seed_state
from common.plot_style import METHOD_COLORS
from runner.src.analysis import FIT_COLOR_CYCLE, TRUE_Y_COL, Y_COL
from runner.src.generator import DISTANCE_ONLY, Config as RunnerConfig, generate_dataset

# Every k the course ever tries; SelectionSetup.k_grid() keeps those a training
# set can support.
K_CANDIDATES = (1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 75, 100, 150, 200, 300)

# Seed indices: dataset (or replication) r uses default_rng([seed, *idx, DATA_STREAM])
# for its data and default_rng([seed, *idx, FOLD_STREAM]) for its CV folds; the
# oracle sample uses default_rng([seed, ORACLE_INDEX]) (a two-word seed, never
# equal to a dataset's three-or-more-word seed).
DATA_STREAM = 0
FOLD_STREAM = 1
ORACLE_INDEX = 999_999

FAMILIES = ("ols_distance", "ols_log_distance", "knn")
FAMILY_LABELS = {"ols_distance": "OLS, $d$", "ols_log_distance": r"OLS, $\log d$", "knn": "$k$-NN"}
# Figure styles of the families: as in the Lecture 6 runner figures (OLS
# brown, solid on distance and dashed on log distance; k-NN teal).
FAMILY_STYLES = {
    "ols_distance": dict(color=METHOD_COLORS["ols"], ls="-"),
    "ols_log_distance": dict(color=METHOD_COLORS["ols"], ls="--"),
    "knn": dict(color=METHOD_COLORS["knn_large"], ls="-"),
}


@dataclass(frozen=True)
class SelectionSetup:
    """
    Settings of the Lecture 7 and Lecture 8 runner experiments.

    k grid rule: K_CANDIDATES (1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 50, 75,
    100, 150, 200, 300) restricted to k <= the training size. In K-fold CV
    the smallest training part is n_dev - ceil(n_dev / K) (the largest
    validation fold left out), so by default k_grid() keeps the k that
    every CV fit can use: up to 75 for n_dev = 100, K = 10 (90 training
    points); the same grid is then used to refit on the whole development
    set, so CV and refit compare the same candidates.
    """
    noise_sd: float = 0.2         # sigma, min/km (as in Lectures 2 and 3)
    n_dev: int = 100              # development set: fitting and cross-validation
    n_test: int = 100             # test set: used once, at the end
    n_folds: int = 10             # K of K-fold CV
    n_oracle: int = 2000          # oracle sample (the oracle's view)
    k_candidates: tuple = K_CANDIDATES

    def smallest_training_fold(self, n_folds: int = None) -> int:
        """Training size of the CV fit that leaves out the largest fold: n_dev - ceil(n_dev / K)."""
        n_folds = self.n_folds if n_folds is None else n_folds
        return self.n_dev - math.ceil(self.n_dev / n_folds)

    def k_grid(self, n_train: int = None) -> tuple:
        """The k of k_candidates with k <= n_train (default: the smallest CV training fold)."""
        n_train = self.smallest_training_fold() if n_train is None else n_train
        return tuple(k for k in self.k_candidates if k <= n_train)

    def runner_config(self) -> RunnerConfig:
        """
        Generator Config of the distance-only model with this noise sd. Its
        n_train, n_test and random_seed are not used here (generate_dataset
        is called with explicit sizes and generators), so they are set to
        n_dev, n_test and 0.
        """
        return RunnerConfig(regressors=DISTANCE_ONLY, n_train=self.n_dev, n_test=self.n_test, random_seed=0,
                            noise_sd=self.noise_sd)


@dataclass(frozen=True)
class Dataset:
    """One dataset split once into a development part and a test part (arrays, min/km and km)."""
    distance_dev: np.ndarray
    pace_dev: np.ndarray
    distance_test: np.ndarray
    pace_test: np.ndarray
    true_pace_test: np.ndarray      # f at the test distances (the oracle's view)


def rngs_for(random_seed: int, *indices: int) -> tuple:
    """(data generator, fold generator) of the dataset with the given indices (e.g. (n_dev, r))."""
    return (np.random.default_rng([random_seed, *indices, DATA_STREAM]),
            np.random.default_rng([random_seed, *indices, FOLD_STREAM]))


def oracle_rng(random_seed: int) -> np.random.Generator:
    """Generator of the oracle sample: default_rng([random_seed, ORACLE_INDEX])."""
    return np.random.default_rng([random_seed, ORACLE_INDEX])


def draw_sample(n: int, setup: SelectionSetup, rng: np.random.Generator) -> tuple:
    """(distance, pace, true pace) of n rows of the model (generator draws: distance, then noise)."""
    rows = generate_dataset(n, setup.runner_config(), rng)
    return (rows["distance_km"].to_numpy(), rows[Y_COL].to_numpy(), rows[TRUE_Y_COL].to_numpy())


def draw_dataset(setup: SelectionSetup, rng: np.random.Generator) -> Dataset:
    """
    ONE dataset of n_dev + n_test rows (draw_sample), then one permutation
    from the same generator: its first n_dev indices are the development
    part, the rest the test part. (The rows are already independent, so
    the permutation changes nothing statistically; it is the split a data
    analyst would make.)
    """
    distance, pace, true_pace = draw_sample(setup.n_dev + setup.n_test, setup, rng)
    order = rng.permutation(setup.n_dev + setup.n_test)
    dev, test = order[:setup.n_dev], order[setup.n_dev:]
    return Dataset(distance_dev=distance[dev], pace_dev=pace[dev], distance_test=distance[test],
                   pace_test=pace[test], true_pace_test=true_pace[test])


def draw_oracle(setup: SelectionSetup, rng: np.random.Generator) -> tuple:
    """(distance, true pace) of the oracle sample: n_oracle rows from the model's own distance distribution."""
    distance, _, true_pace = draw_sample(setup.n_oracle, setup, rng)
    return distance, true_pace


@dataclass(frozen=True)
class CandidateSpec:
    """
    One candidate model, stated explicitly: key (a short identifier for
    tables, styles and file names, e.g. "knn5"), family (a FAMILIES entry)
    and, for k-NN only, the number of neighbours k. candidate_specs()
    builds the specs of a k grid (the order of candidate_list()); the
    Lecture 8 showcase builds its own (SHOWCASE_THREE, SHOWCASE_FOUR).
    """
    key: str
    family: str
    k: int = None

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"unknown family {self.family!r}; use one of {FAMILIES}.")
        if (self.family == "knn") != (self.k is not None):
            raise ValueError(f"{self.key}: k is required for k-NN and must be None for OLS.")

    @property
    def name(self) -> str:
        """Report name, as in candidate_list(): "OLS d", "OLS log d" or "k-NN k=7"."""
        return {"ols_distance": "OLS d", "ols_log_distance": "OLS log d"}.get(self.family, f"k-NN k={self.k}")


def candidate_specs(ks) -> tuple:
    """The specs of candidate_list(ks): OLS on distance, OLS on log distance, then k-NN for each k (keys "knn<k>")."""
    ks = tuple(int(k) for k in ks)
    return ((CandidateSpec("ols_distance", "ols_distance"), CandidateSpec("ols_log_distance", "ols_log_distance"))
            + tuple(CandidateSpec(f"knn{k}", "knn", k) for k in ks))


def as_specs(candidates) -> tuple:
    """A non-empty sequence of CandidateSpec as it is; anything else is a k grid, turned into candidate_specs(ks)."""
    candidates = tuple(candidates)
    if candidates and all(isinstance(c, CandidateSpec) for c in candidates):
        return candidates
    return candidate_specs(candidates)


def simplicity_ranks(specs) -> np.ndarray:
    """
    Complexity rank of each spec for the one-SE rule (0 = simplest): both
    OLS fits 0 (between them the rule takes the lower CV error), then k-NN
    from the largest k (rank 1) to the smallest (most flexible). This
    ranking is a design choice (ESL 7.10), stated in every report that
    uses it.
    """
    ks = [spec.k for spec in specs if spec.family == "knn"]
    knn_rank = {k: 1 + i for i, k in enumerate(sorted(ks, reverse=True))}
    return np.array([knn_rank[spec.k] if spec.family == "knn" else 0 for spec in specs])


@dataclass(frozen=True)
class Candidates:
    """The candidate models, one entry per row of candidates_predict_all() (or of predict_candidates(specs))."""
    names: tuple          # e.g. "OLS d", "OLS log d", "k-NN k=7"
    families: tuple       # FAMILIES entry of each candidate
    ks: tuple             # k of each k-NN candidate, None for OLS
    complexity_rank: np.ndarray   # 0 = simplest (both OLS), then k-NN by decreasing k
    specs: tuple = ()     # the CandidateSpec of each candidate


def candidates_from_specs(specs) -> Candidates:
    """Names, families, k and complexity rank (simplicity_ranks()) of the given specs, in their order."""
    specs = tuple(specs)
    return Candidates(names=tuple(spec.name for spec in specs), families=tuple(spec.family for spec in specs),
                      ks=tuple(spec.k for spec in specs), complexity_rank=simplicity_ranks(specs), specs=specs)


def candidate_list(ks) -> Candidates:
    """
    Names, families, k and complexity rank of the candidates, in the row
    order of candidates_predict_all(): OLS on distance, OLS on log
    distance, then k-NN for each k in ks (in the order given). Complexity
    rank (for the one-SE rule): see simplicity_ranks().
    """
    return candidates_from_specs(candidate_specs(ks))


def predict_candidates(specs, distance_train, pace_train, distance_eval) -> np.ndarray:
    """
    (len(specs), n_eval) predictions at distance_eval of the candidates
    fitted on (distance_train, pace_train), one row per spec, in the order
    of specs:
        ols_distance       OLS on distance (pace = b0 + b1 d);
        ols_log_distance   OLS on log distance (pace = b0 + b1 log d, the
                           Lecture 3 fit; the truth 4 d^0.1 is close to
                           linear in log d);
        knn                k-NN on distance, uniform weights: ONE call of
                           knn_regress_all_k for all the k-NN specs.
    k-NN uses the raw distance: with a single feature the order of the
    neighbours does not change under rescaling, so standardisation would
    change nothing.
    """
    specs = tuple(specs)
    d_train = np.asarray(distance_train, dtype=float).ravel()
    d_eval = np.asarray(distance_eval, dtype=float).ravel()
    out = np.empty((len(specs), len(d_eval)))
    for row, spec in enumerate(specs):
        if spec.family == "ols_distance":
            out[row] = ols_fit_predict(d_train[:, None], pace_train, d_eval[:, None])
        elif spec.family == "ols_log_distance":
            out[row] = ols_fit_predict(np.log(d_train)[:, None], pace_train, np.log(d_eval)[:, None])
    knn_rows = [row for row, spec in enumerate(specs) if spec.family == "knn"]
    if knn_rows:
        out[knn_rows] = knn_regress_all_k(d_train, pace_train, d_eval, [specs[row].k for row in knn_rows])
    return out


def candidates_predict_all(distance_train, pace_train, distance_eval, ks) -> np.ndarray:
    """
    (2 + len(ks), n_eval) predictions of the candidates of candidate_list(ks)
    fitted on (distance_train, pace_train), at distance_eval: row 0 OLS on
    distance, row 1 OLS on log distance, rows 2.. k-NN on distance, one
    row per k in ks (predict_candidates(candidate_specs(ks), ...)). Usable
    as predict_all in common.fitting.cv_fold_mse through
    lambda Xt, yt, Xv: candidates_predict_all(Xt, yt, Xv, ks).
    """
    return predict_candidates(candidate_specs(ks), distance_train, pace_train, distance_eval)


def cross_validate(specs, distance, pace, folds: list) -> tuple:
    """
    (fold_mse, cv_mean, cv_se) of K-fold CV of the given candidates on
    (distance, pace), the SAME folds for every candidate
    (common.fitting.cv_fold_mse, cv_summary): fold_mse is (K, len(specs)).
    """
    specs = as_specs(specs)
    fold_mse = cv_fold_mse(lambda Xt, yt, Xv: predict_candidates(specs, Xt, yt, Xv), distance, pace, folds)
    return (fold_mse, *cv_summary(fold_mse))


def oracle_mse(predictions, true_pace, noise_sd: float):
    """
    Oracle (expected) test error of fitted model(s) on the oracle points:
    sigma^2 + mean (f_hat(x) - f(x))^2 over the points (noise in
    expectation, as in Lecture 6). predictions is (n_eval,) or
    (n_candidates, n_eval); the result is a float or an (n_candidates,)
    array.
    """
    squared = (np.asarray(predictions, dtype=float) - np.asarray(true_pace, dtype=float)) ** 2
    return noise_sd ** 2 + squared.mean(axis=-1)


@dataclass(frozen=True)
class ProtocolResult:
    """Everything the protocol computes on one dataset (candidate order: that of the specs or k grid given)."""
    candidates: Candidates
    fold_mse: np.ndarray          # (K, n_candidates) validation MSE per fold
    cv_mean: np.ndarray           # (n_candidates,) CV estimate
    cv_se: np.ndarray             # (n_candidates,) its standard error over folds
    winner: int                   # index chosen by the minimum CV
    winner_one_se: int            # index chosen by the one-SE rule (complexity ranks of simplicity_ranks())
    test_sq_errors: np.ndarray    # (n_test,) squared test errors of the winner refitted on the development part
    test_sq_errors_one_se: np.ndarray   # the same for the one-SE choice
    oracle: np.ndarray            # (n_candidates,) oracle error of every candidate refitted on the development part


def run_protocol(data: Dataset, folds: list, candidates, oracle_distance, oracle_true,
                 noise_sd: float) -> ProtocolResult:
    """
    The model-selection protocol on one dataset. candidates is a k grid
    (the candidates of candidate_list(ks), as in the removed L8_cv_knn.py
    and L8_protocol.py) or a sequence of CandidateSpec (the Lecture 8
    showcase):
      1. K-fold CV on the development part for every candidate, the same
         folds for all (cross_validate());
      2. winner = argmin of the CV mean (ties: the first in candidate
         order); second rule, the one-SE choice across families
         (common.fitting.one_se_choice with simplicity_ranks());
      3. every candidate refitted on the whole development part;
      4. the winner's (and the one-SE choice's) squared errors on the test
         part: the test set is used once, for the chosen model only (the
         caller may average them over a subset of the test points);
      5. the oracle error of every candidate on the oracle sample
         (the oracle's view: the best candidate in hindsight, the regret).
    """
    specs = as_specs(candidates)
    fold_mse, cv_mean, cv_se = cross_validate(specs, data.distance_dev, data.pace_dev, folds)
    return finish_protocol(data, specs, fold_mse, cv_mean, cv_se, oracle_distance, oracle_true, noise_sd)


def finish_protocol(data: Dataset, specs, fold_mse, cv_mean, cv_se, oracle_distance, oracle_true,
                    noise_sd: float) -> ProtocolResult:
    """Steps 2-5 of run_protocol, given the CV of the specs: winners, refits, test errors, oracle errors."""
    candidates = candidates_from_specs(specs)
    winner = int(np.argmin(cv_mean))
    winner_one_se = one_se_choice(cv_mean, cv_se, candidates.complexity_rank)
    test_pred = predict_candidates(specs, data.distance_dev, data.pace_dev, data.distance_test)
    oracle_pred = predict_candidates(specs, data.distance_dev, data.pace_dev, oracle_distance)
    return ProtocolResult(
        candidates=candidates, fold_mse=fold_mse, cv_mean=cv_mean, cv_se=cv_se, winner=winner,
        winner_one_se=winner_one_se, test_sq_errors=(test_pred[winner] - data.pace_test) ** 2,
        test_sq_errors_one_se=(test_pred[winner_one_se] - data.pace_test) ** 2,
        oracle=oracle_mse(oracle_pred, oracle_true, noise_sd),
    )


# ======================================================================
# Lecture 8 showcase (L8_showcase.py, L8_showcase_oracle.py): the candidates
# and their labels, styles and ranks, and the seed registry used to check
# new random streams. The rest of the showcase code (setup, data view,
# scores, figure helpers) is in runner/src/showcase.py.
# ======================================================================
OLS_DISTANCE = CandidateSpec("ols_distance", "ols_distance")
KNN1 = CandidateSpec("knn1", "knn", 1)
KNN5 = CandidateSpec("knn5", "knn", 5)
OLS_LOG_DISTANCE = CandidateSpec("ols_log_distance", "ols_log_distance")
# The three predictors of the Lecture 6 picture (L6_runner_knn.py), then the
# fourth one suggested by the residuals. The order is the x order of every
# showcase figure (candidate slots 0-3).
SHOWCASE_THREE = (OLS_DISTANCE, KNN1, KNN5)
SHOWCASE_FOUR = SHOWCASE_THREE + (OLS_LOG_DISTANCE,)
SHOWCASE_KEYS = tuple(spec.key for spec in SHOWCASE_FOUR)
SHOWCASE_LABELS = {"ols_distance": "OLS, $x$", "knn1": "$k$-NN, $k$ = 1", "knn5": "$k$-NN, $k$ = 5",
                   "ols_log_distance": r"OLS, $\log x$"}
SHOWCASE_TICK_LABELS = {"ols_distance": "OLS\n$x$", "knn1": "$k$-NN\n$k$ = 1", "knn5": "$k$-NN\n$k$ = 5",
                        "ols_log_distance": "OLS\n$\\log x$"}
SHOWCASE_TAGS = {"ols_distance": "olsd", "knn1": "knn1", "knn5": "knn5", "ols_log_distance": "olslogd"}
# Styles of the Lecture 6 comparison picture (L6_runner_knn.py, analysis.FIT_COLOR_CYCLE):
# the line orange solid, k = 1 dark grey (#555555), k = 5 brown, OLS on log d orange dashed.
# NOTE: blue #2066A8 and brown #8B5E3C are also the variance and bias^2
# colours of the Lecture 7 decomposition (plot_style.BIAS_VARIANCE_COLORS).
# In the reveal's bias-variance figure the candidates are therefore told
# apart by their tick labels, never by colour.
SHOWCASE_STYLES = {
    "ols_distance": dict(color=FIT_COLOR_CYCLE[0], ls="-"),
    "knn1": dict(color="#555555", ls="-"),          # dark grey (the CV curve is #929292)
    "knn5": dict(color=FIT_COLOR_CYCLE[2], ls="-"),
    "ols_log_distance": dict(color=FIT_COLOR_CYCLE[0], ls="--"),
}
# Simplicity ranks for any one-SE use (simplicity_ranks()): both OLS fits 0,
# then k = 5 (1), then k = 1 (2). k-NN's effective number of parameters is
# about n/k (ESL 7.6: the trace of its smoother matrix), against p = 2
# (intercept and slope) for each OLS fit: 30 for k = 5 and 150 for k = 1
# at n = 150.
SHOWCASE_RANKS = dict(zip(SHOWCASE_KEYS, simplicity_ranks(SHOWCASE_FOUR).tolist()))


# ----------------------------------------------------------------------
# The showcase's "grid" candidates (Config.candidates = "grid", the default):
# the line against k-NN with k chosen by CV on a grid, one argmin over all of
# them with the same folds; OLS on log d joins later. The "three" candidates
# above (SHOWCASE_THREE / SHOWCASE_FOUR) stay available as candidates = "three".
# ----------------------------------------------------------------------
KNN_HAT = "knn_hat"                      # key of the k-NN candidate whose k is chosen by CV (k_hat)
SHOWCASE_MODES = ("grid", "three")
# The largest k of a fits figure (k = 50 or 100, the underfit end): oxblood (not teal, which is D_test), solid.
KNN_LARGE_STYLE = dict(color="#8C2F3A", ls="-")
# k = 20 (the one-SE choice, next to k_hat = 15) has the brown of k_hat; the k-NN fits of k = 5 and k = 20 are shown alone.
NAMED_STYLES = {**SHOWCASE_STYLES, KNN_HAT: dict(color=FIT_COLOR_CYCLE[2], ls="-"), "knn20": dict(color=FIT_COLOR_CYCLE[2], ls="-"),
                "knn50": KNN_LARGE_STYLE, "knn100": KNN_LARGE_STYLE}


def showcase_k_grid(n: int, n_folds: int) -> tuple:
    """
    The k grid of the grid mode for CV on n runners with K folds: K_CANDIDATES
    restricted to k <= the smallest training fold, n - ceil(n / K)
    (SelectionSetup.k_grid): n = 150, K = 5 gives training folds of 120 and
    the 13 values 1 ... 100.
    """
    return SelectionSetup(n_dev=n, n_folds=n_folds).k_grid()


def grid_specs(grid, with_log_d: bool = True) -> tuple:
    """(OLS d, k-NN k for every k of grid [keys "knn<k>"], and OLS log d if with_log_d): the columns of the grid CV."""
    specs = (OLS_DISTANCE,) + tuple(CandidateSpec(f"knn{int(k)}", "knn", int(k)) for k in grid)
    return specs + (OLS_LOG_DISTANCE,) if with_log_d else specs


def k_hat_index(cv_mean, n_grid: int) -> int:
    """Index in the grid of the k minimising the CV mean of the k-NN columns 1 .. n_grid (ties: the smaller k)."""
    return int(np.argmin(np.asarray(cv_mean)[1:1 + n_grid]))


@dataclass(frozen=True)
class Slots:
    """
    The candidate slots of a showcase figure (x positions 0, 1, ...; OLS on
    log d is always the last one): keys, how many slots show before log d
    joins (n_base) and, in the grid mode, k_hat. Gives each key its spec,
    labels, file-name tag and style. Modes:
        "three"  slots OLS d, k-NN k = 1, k-NN k = 5, OLS log d (n_base 3);
        "grid"   slots OLS d, k-NN(k_hat), OLS log d (n_base 2); k_hat is the
                 k chosen by CV on the grid (make_slots(mode, k_hat)).
    The keys "knn<k>" (any k, e.g. "knn1", "knn100") are also known, for the
    fits figures.
    """
    mode: str
    keys: tuple
    n_base: int
    k_hat: int = None

    @property
    def n_slots(self) -> int:
        return len(self.keys)

    @property
    def specs(self) -> tuple:
        return tuple(self.spec(key) for key in self.keys)

    def spec(self, key: str) -> CandidateSpec:
        if key == KNN_HAT:
            return CandidateSpec(KNN_HAT, "knn", self.k_hat)
        if key in ("ols_distance", "ols_log_distance"):
            return OLS_DISTANCE if key == "ols_distance" else OLS_LOG_DISTANCE
        if key.startswith("knn") and key[3:].isdigit():
            return CandidateSpec(key, "knn", int(key[3:]))
        raise KeyError(f"unknown showcase candidate {key!r}")

    def generic(self) -> "Slots":
        """The same slots without the value of k_hat: for figures where k_hat is chosen again on every run."""
        return replace(self, k_hat=None)

    def label(self, key: str) -> str:
        if key == KNN_HAT:
            return r"$k$-NN, $\hat k$" + (f" = {self.k_hat}" if self.k_hat is not None else "")
        return SHOWCASE_LABELS.get(key) or f"$k$-NN, $k$ = {self.spec(key).k}"

    def tick_label(self, key: str) -> str:
        if key == KNN_HAT:
            return "$k$-NN\n$\\hat k$" + (f" = {self.k_hat}" if self.k_hat is not None else "")
        return SHOWCASE_TICK_LABELS.get(key) or f"$k$-NN\n$k$ = {self.spec(key).k}"

    def tag(self, key: str) -> str:
        return "knnhat" if key == KNN_HAT else SHOWCASE_TAGS.get(key, key)

    def name(self, key: str) -> str:
        """Plain-text name for reports: "OLS d", "k-NN k=1", "k-NN k_hat=15", "OLS log d"."""
        if key == KNN_HAT:
            return f"k-NN k_hat={self.k_hat}" if self.k_hat is not None else "k-NN k_hat"
        return {"ols_distance": "OLS x", "ols_log_distance": "OLS log x"}.get(key) or self.spec(key).name

    def style(self, key: str) -> dict:
        return NAMED_STYLES[key]


def make_slots(mode: str, k_hat: int = None) -> Slots:
    """The Slots of a candidates mode ("grid" needs k_hat)."""
    if mode == "three":
        return Slots("three", SHOWCASE_KEYS, 3)
    if mode == "grid":
        if k_hat is None:
            raise ValueError("the grid mode needs k_hat.")
        return Slots("grid", ("ols_distance", KNN_HAT, "ols_log_distance"), 2, int(k_hat))
    raise ValueError(f"candidates must be one of {SHOWCASE_MODES}, not {mode!r}.")


def run_protocol_khat(data: Dataset, folds: list, grid, with_log_d: bool, oracle_distance, oracle_true,
                      noise_sd: float) -> tuple:
    """
    (ProtocolResult, k_hat) of the grid mode on one dataset: K-fold CV of OLS d, k-NN for every k of grid (and
    OLS log d if with_log_d), the same folds for all; k_hat = the k with the minimum CV; the result's candidates
    are the slots (OLS d, k-NN(k_hat) [key KNN_HAT], [OLS log d]), the winner the minimum CV among them (= the
    argmin over the whole grid), everything else as in run_protocol (refit on D, test errors, oracle errors).
    """
    full = grid_specs(grid, with_log_d)
    fold_mse, cv_mean, cv_se = cross_validate(full, data.distance_dev, data.pace_dev, folds)
    i_hat = k_hat_index(cv_mean, len(grid))
    k_hat = int(grid[i_hat])
    columns = [0, 1 + i_hat] + ([1 + len(grid)] if with_log_d else [])
    slots = (OLS_DISTANCE, CandidateSpec(KNN_HAT, "knn", k_hat)) + ((OLS_LOG_DISTANCE,) if with_log_d else ())
    result = finish_protocol(data, slots, fold_mse[:, columns], cv_mean[columns], cv_se[columns], oracle_distance,
                             oracle_true, noise_sd)
    return result, k_hat


def existing_seed_streams(random_seed: int) -> dict:
    """
    {source: list of seed lists} of the random streams the other runner
    L7 / L8 scripts use with their DEFAULT settings (update it when a
    script's streams change). Used by the
    showcase reports to check that their new streams coincide with none of
    these (compared by generator state, seed_state(), so numpy's zero
    padding is taken into account).
    """
    s = random_seed
    # L7_train_vs_test, L8_validation_noise, L8_cv_knn and L8_protocol name streams of no script in this repository:
    # they are kept reserved, so that the streams checked against them keep their seeds.
    return {
        "L7_three_datasets (D', D'', the new pair)": [[s, 1], [s, 2], [s, 888_888]],
        "L7 training sets r < 500 (L7_train_vs_test, L7_bias_variance_*)": [[s, r, 0] for r in range(500)],
        "L7_bias_variance_knn OLS variance against n": [[s, n, r, 0] for n in (10, 20, 50, 100, 200, 500, 1000)
                                                        for r in range(500)],
        "oracle sample": [[s, ORACLE_INDEX]],
        "L8_check_selection": [[s, 1], [s, 3], [s, 3, 1], [s, 4], [s, 5], [s, 5, 1], [s, 0, 0], [s, 6], [s, 6, 1],
                               [s, 6, 2]] + [[s, 2, case] for case in range(5)],
        "L8_validation_noise": [[s, 0, 0]] + [[s, 0, stream, t] for stream in (2, 3) for t in range(200)],
        "L8_cv_knn (datasets 0-20, data and folds)": [[s, i, stream] for i in range(21) for stream in (0, 1)],
        "L8_split_fraction (pool and splits)": [[s, 0, 0]] + [[s, j, t] for j in range(9) for t in range(200)],
        "L8_protocol": [[s, n, r, stream] for n in (30, 60, 100, 200, 500, 1000, 2000)
                        for r in range(100 if n >= 1000 else 200) for stream in (0, 1)],
    }


def seed_collisions(new_streams: dict, random_seed: int, shared: dict = None) -> tuple:
    """
    (lines, ok): checks the new streams {name: list of seed lists} against
    each other and against existing_seed_streams(). shared {name: reason}
    lists new streams that coincide with an existing one ON PURPOSE (e.g.
    the dataset of the slide 12 pool); they are reported, not flagged.
    """
    shared = shared or {}
    existing = {}                                   # generator state -> [(source, seed list), ...]
    for source, seeds in existing_seed_streams(random_seed).items():
        for seed in seeds:
            existing.setdefault(seed_state(seed), []).append((source, seed))
    lines, ok, seen = [], True, {}
    for name, seeds in new_streams.items():
        hits = [(seed, hit) for seed in seeds for hit in existing.get(seed_state(seed), [])]
        inner = [seed for seed in seeds if seed_state(seed) in seen and seen[seed_state(seed)] != name]
        for seed in seeds:
            seen.setdefault(seed_state(seed), name)
        example = f"{seeds[0]}" + (f" ... {seeds[-1]}" if len(seeds) > 1 else "")
        with_whom = "; ".join(f"{source} {other}" for _, (source, other) in hits)
        if name in shared:
            lines.append(f"  {name}: {len(seeds)} stream(s), {example}; shared on purpose ({shared[name]})"
                         + (f": the same generator as {with_whom}" if with_whom
                            else "; no coincidence with the other scripts' streams"))
            continue
        status = "no coincidence" if not hits and not inner else "COINCIDES"
        ok &= status == "no coincidence"
        lines.append(f"  {name}: {len(seeds)} stream(s), {example}: {status}"
                     + (f" with {hits[0][1][0]} {hits[0][1][1]} ({len(hits)} in all)" if hits else "")
                     + (f"; with another new stream ({len(inner)})" if inner else ""))
    return lines, ok
