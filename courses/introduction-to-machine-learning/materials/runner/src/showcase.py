"""
The Lecture 8 showcase: the code shared by L8_showcase.py (Act 1, our
view: D and, at logged places, D_test) and L8_showcase_oracle.py (Act 2,
the reveal: the oracle's view). The candidates themselves (the "grid" mode: OLS d against
k-NN with k chosen by CV, then OLS log d; the "three" mode: SHOWCASE_THREE /
SHOWCASE_FOUR; Slots with their labels, styles and ranks) and the seed
registry are in runner/src/selection.py.

Pieces:
    ShowcaseSetup    the dataset, the main folds and the axes of the
                     figures that overlay between the two scripts;
    showcase_seed(), showcase_rng()
                     the new random streams, [seed, *indices, SHOWCASE_TAG];
    HeldOut, ObservedData, showcase_data()
                     the data as the analyst holds them: D, and D_test
                     sealed (every opening logged); no true pace anywhere.
                     sigma stays inside selection.SelectionSetup (the
                     model's default, 0.2 min/km);
    showcase_folds(), pool_identity(), showcase_scores(), assess_on_test(),
    mean_and_se()    the main folds, the check against the slide 12 pool,
                     training error and K-fold CV on D, the one assessment
                     on D_test;
    GridScores, grid_scores(), mode_scores(), grid_slot_cv()
                     the grid mode: training error and CV of the line, of
                     k-NN for every k of the grid and of OLS log d on the
                     same folds, k_hat = the k with the minimum CV, and the
                     scores of the slots (line, k-NN(k_hat), log d);
    cv_curve_axis(), draw_cv_curve()
                     the CV-against-flexibility figure of the three-candidate protocol (Act 2);
    draw_quest_curve(), curve_columns(), curve_name(), check_on_axis(), CURVE_*
                     the Quest figure (training error and CV of k-NN against
                     1/k, the line's points on the y axis): Act 1 draws it,
                     Act 2 draws the same thing and adds the truth;
    candidate_axis(), draw_scoreboard(), draw_fits(), fit_grid(),
    apply_showcase_style()  tick labels at TICK_FONTSIZE = 8 pt;
    pace_axes()      the figure helpers shared by the two scripts (same
                     canvas and axes, so the Act 2 figures overlay the
                     Act 1 ones);
    OverlayCheck     records the axes of every saved figure by family
                     (common/plot_style.py, re-exported here).
Nothing here touches the true f or the oracle sample.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter, MultipleLocator

from common.fitting import kfold_indices, one_se_choice
from common.plot_style import CM, ERROR_COLORS, PALETTE, WINNER_MARKER, OverlayCheck, set_inv_k_axis  # noqa: F401
# (WINNER_MARKER and OverlayCheck are imported from here by the L8 and L9 runner scripts)
from runner.src.analysis import FIT_COLOR_CYCLE, format_pace_mmss
from runner.src.selection import (
    SHOWCASE_FOUR, SelectionSetup, Slots, cross_validate, draw_dataset, grid_specs, k_hat_index, make_slots,
    predict_candidates, rngs_for, showcase_k_grid, simplicity_ranks,
)

# Every new random stream of the showcase is default_rng([seed, *indices,
# SHOWCASE_TAG]). numpy pads a seed list with zeros (default_rng([a, b, 0])
# is default_rng([a, b])), so a list ending in 0 would merge with a shorter
# one; ending every new list with this non-zero tag avoids that.
SHOWCASE_TAG = 8
SLIDE12_POOL = (100, 100)            # L8_split_fraction.py: draw_dataset(n_dev, n_test), parts concatenated


@dataclass(frozen=True)
class ShowcaseSetup:
    """
    Settings shared by L8_showcase.py and L8_showcase_oracle.py: the
    dataset, the main folds, and the axes of the figures that overlay
    between the two scripts. Both scripts must use the same values (each
    report prints them).

    ONE dataset: draw_dataset(n_dev = n, n_test) from
    default_rng([random_seed, dataset_index, 0]), n_test = round(test_fraction
    * n_runners), n = n_runners - n_test. With the defaults (200 runners,
    25 %) these are the 200 runners of the slide 12 pool, split 150 / 50.
    Main folds: kfold_indices(n, n_folds, default_rng([random_seed,
    dataset_index, 1])), the same for every candidate and every step.
    """
    random_seed: int = 29102026          # the lecture date
    dataset_index: int = 0
    n_runners: int = 200
    test_fraction: float = 0.25
    n_folds: int = 5                     # K
    distance_limits: tuple = (0.0, 43.0)     # km, every fit / data / residual figure
    pace_limits: tuple = (3.2, 6.6)          # min/km, every fit / data figure
    score_limits: tuple = (0.0, 0.16)        # MSE (min^2/km^2), scoreboard (room for the reveal's 6-row legend)

    @property
    def n_test(self) -> int:
        return int(round(self.test_fraction * self.n_runners))

    @property
    def n(self) -> int:
        """Size of D, the data we fit and cross-validate on."""
        return self.n_runners - self.n_test


def showcase_seed(random_seed: int, *indices: int) -> list:
    """The seed list [random_seed, *indices, SHOWCASE_TAG] of a new showcase stream."""
    return [random_seed, *indices, SHOWCASE_TAG]


def showcase_rng(random_seed: int, *indices: int) -> np.random.Generator:
    """default_rng(showcase_seed(random_seed, *indices))."""
    return np.random.default_rng(showcase_seed(random_seed, *indices))


class HeldOut:
    """
    D_test, sealed: its arrays come out only through display(purpose)
    (to be drawn, nothing else: no fit, score or choice may use them) or
    open(purpose) (any other use, e.g. the assessment), and every opening
    is logged and counted (n_displayed, n_opened; the report prints the
    log), so the places where the test set is used are visible.
    """
    def __init__(self, distance: np.ndarray, pace: np.ndarray):
        self._distance, self._pace = distance, pace
        self.log = []
        self.n_displayed = 0
        self.n_opened = 0

    @property
    def size(self) -> int:
        return len(self._pace)

    def display(self, purpose: str) -> tuple:
        """The arrays, to be drawn only (counted in n_displayed)."""
        self.n_displayed += 1
        self.log.append(purpose)
        return self._distance, self._pace

    def open(self, purpose: str) -> tuple:
        """The arrays, for any use beyond drawing (counted in n_opened)."""
        self.n_opened += 1
        self.log.append(purpose)
        return self._distance, self._pace


@dataclass(frozen=True)
class ObservedData:
    """What the analyst holds: D (distance, pace) and the sealed D_test. No true pace anywhere."""
    distance: np.ndarray
    pace: np.ndarray
    test: HeldOut


def showcase_data(setup: ShowcaseSetup, dataset_index: int = None) -> ObservedData:
    """The showcase dataset (dataset_index: default setup.dataset_index), as ObservedData (the true pace dropped)."""
    index = setup.dataset_index if dataset_index is None else dataset_index
    data = draw_dataset(SelectionSetup(n_dev=setup.n, n_test=setup.n_test), rngs_for(setup.random_seed, index)[0])
    return ObservedData(data.distance_dev, data.pace_dev, HeldOut(data.distance_test, data.pace_test))


def showcase_folds(setup: ShowcaseSetup, dataset_index: int = None) -> list:
    """The main folds of D: kfold_indices(n, K, default_rng([random_seed, dataset_index, 1]))."""
    index = setup.dataset_index if dataset_index is None else dataset_index
    return kfold_indices(setup.n, setup.n_folds, rngs_for(setup.random_seed, index)[1])


def pool_identity(setup: ShowcaseSetup) -> dict:
    """
    Are the showcase's runners those of the slide 12 pool (L8_split_fraction.py:
    draw_dataset(100, 100) from the same generator, parts concatenated)?
    Compared as sets (sorted distances, sorted paces), and in order (D =
    the first n runners of the pool).
    """
    rng_seed = (setup.random_seed, setup.dataset_index)
    ours = draw_dataset(SelectionSetup(n_dev=setup.n, n_test=setup.n_test), rngs_for(*rng_seed)[0])
    pool = draw_dataset(SelectionSetup(n_dev=SLIDE12_POOL[0], n_test=SLIDE12_POOL[1]), rngs_for(*rng_seed)[0])
    ours_d = np.concatenate([ours.distance_dev, ours.distance_test])
    ours_y = np.concatenate([ours.pace_dev, ours.pace_test])
    pool_d = np.concatenate([pool.distance_dev, pool.distance_test])
    pool_y = np.concatenate([pool.pace_dev, pool.pace_test])
    same_size = len(ours_d) == len(pool_d)
    return dict(
        n_ours=len(ours_d), n_pool=len(pool_d),
        same_set=bool(same_size and np.array_equal(np.sort(ours_d), np.sort(pool_d))
                      and np.array_equal(np.sort(ours_y), np.sort(pool_y))),
        same_order=bool(same_size and np.array_equal(ours_d, pool_d) and np.array_equal(ours_y, pool_y)),
    )


@dataclass(frozen=True)
class ShowcaseScores:
    """Our-view scores of the candidates (order: specs) on D with one set of folds."""
    specs: tuple
    train: np.ndarray        # training error: MSE on D of the fit on all of D
    fold_mse: np.ndarray     # (K, n_candidates) validation MSE per fold
    cv_mean: np.ndarray
    cv_se: np.ndarray


def showcase_scores(observed: ObservedData, folds: list, specs=SHOWCASE_FOUR) -> ShowcaseScores:
    """Training error and K-fold CV (the same folds for every candidate) on D. D_test is not opened."""
    specs = tuple(specs)
    fitted = predict_candidates(specs, observed.distance, observed.pace, observed.distance)
    fold_mse, cv_mean, cv_se = cross_validate(specs, observed.distance, observed.pace, folds)
    return ShowcaseScores(specs=specs, train=np.mean((fitted - observed.pace) ** 2, axis=1), fold_mse=fold_mse,
                          cv_mean=cv_mean, cv_se=cv_se)


def assess_with_test_set(observed: ObservedData, keys, slots: Slots) -> tuple:
    """
    ({key: squared errors on D_test}, distance_test, pace_test) of the candidates in keys (slot keys, or
    "knn<k>"), each fitted on ALL of D: the one place where D_test enters a number (one logged opening for all
    the keys). The test arrays are returned so that the assessment figure can draw the very same points without
    a second opening.
    """
    keys = list(keys)
    specs = [slots.spec(key) for key in keys]
    distance_test, pace_test = observed.test.open("assessment of " + ", ".join(keys) + " (fitted on all of D)")
    predictions = predict_candidates(specs, observed.distance, observed.pace, distance_test)
    return {key: (predictions[i] - pace_test) ** 2 for i, key in enumerate(keys)}, distance_test, pace_test


def assess_on_test(observed: ObservedData, keys, slots: Slots) -> dict:
    """{key: squared errors on D_test} of assess_with_test_set (one logged opening for all the keys)."""
    return assess_with_test_set(observed, keys, slots)[0]


def mean_and_se(values) -> tuple:
    """(mean, sd (ddof = 1) / sqrt(len)) of a 1D array."""
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


@dataclass(frozen=True)
class GridScores:
    """
    Our-view scores of the grid mode on D with one set of folds: columns
    (specs) OLS d, k-NN for every k of the grid, OLS log d. k_hat is the k
    with the minimum CV (ties: the smaller k); k_one_se the one-SE choice
    among the k-NN candidates (the largest k within one SE of the minimum).
    """
    grid: tuple
    specs: tuple
    train: np.ndarray
    fold_mse: np.ndarray       # (K, 1 + len(grid) + 1)
    cv_mean: np.ndarray
    cv_se: np.ndarray
    k_hat: int
    k_hat_index: int           # position of k_hat in the grid
    k_one_se: int

    @property
    def slots(self) -> Slots:
        return make_slots("grid", self.k_hat)

    @property
    def knn_columns(self) -> slice:
        return slice(1, 1 + len(self.grid))

    def slot_scores(self) -> "ShowcaseScores":
        """The scores of the slots (OLS d, k-NN(k_hat), OLS log d): the columns 0, 1 + index of k_hat, last."""
        columns = [0, 1 + self.k_hat_index, 1 + len(self.grid)]
        return ShowcaseScores(specs=self.slots.specs, train=self.train[columns], fold_mse=self.fold_mse[:, columns],
                              cv_mean=self.cv_mean[columns], cv_se=self.cv_se[columns])


def grid_scores(observed: ObservedData, folds: list, grid) -> GridScores:
    """Training error and K-fold CV (the same folds for every candidate) of OLS d, k-NN on the grid, OLS log d on D."""
    grid = tuple(int(k) for k in grid)
    specs = grid_specs(grid)
    base = showcase_scores(observed, folds, specs)
    i_hat = k_hat_index(base.cv_mean, len(grid))
    knn = slice(1, 1 + len(grid))
    one_se = one_se_choice(base.cv_mean[knn], base.cv_se[knn], simplicity_ranks(specs[knn]))
    return GridScores(grid=grid, specs=specs, train=base.train, fold_mse=base.fold_mse, cv_mean=base.cv_mean,
                      cv_se=base.cv_se, k_hat=grid[i_hat], k_hat_index=i_hat, k_one_se=grid[one_se])


def mode_scores(observed: ObservedData, folds: list, setup: ShowcaseSetup, mode: str) -> tuple:
    """(slots, slot scores, GridScores or None): the "three" mode (four candidates) or the "grid" mode."""
    if mode == "three":
        return make_slots("three"), showcase_scores(observed, folds, SHOWCASE_FOUR), None
    grid = grid_scores(observed, folds, showcase_k_grid(setup.n, setup.n_folds))
    return grid.slots, grid.slot_scores(), grid


def grid_slot_cv(distance: np.ndarray, pace: np.ndarray, folds: list, grid) -> tuple:
    """
    (CV means of the slots [OLS d, the minimum over the k-NN grid, OLS log d], k_hat) on (distance, pace) with
    the given folds: the grid mode's CV on one run (a refold, a subset).
    """
    specs = grid_specs(grid)
    cv_mean = cross_validate(specs, distance, pace, folds)[1]
    i_hat = k_hat_index(cv_mean, len(grid))
    return cv_mean[[0, 1 + i_hat, 1 + len(grid)]], int(grid[i_hat])


# ----------------------------------------------------------------------
# Showcase figures shared by the two scripts (same canvas and axes, so the
# Act 2 versions overlay the Act 1 ones). 12 x 8 cm, L6 fixed margins.
# ----------------------------------------------------------------------
SCORE_YLABEL = "MSE (min$^2$/km$^2$)"
SCORE_OFFSETS = {"train": -0.24, "cv": 0.0, "test": 0.24}      # x offset of each marker within a candidate slot
TRAIN_MARKER = dict(marker="o", ms=8, mfc="white", mew=1.8, ls="", zorder=5, clip_on=False)
CV_MARKER = dict(marker="o", ms=8, ls="", zorder=6)
TEST_MARKER = dict(marker="D", ms=7, mec="black", mew=0.8, ls="", zorder=6)
ERRORBAR_KWARGS = dict(elinewidth=1.6, capsize=4, capthick=1.6)
WINNER_GAP = 0.006                     # MSE units between the top of the CV error bar and the star
TICK_FONTSIZE = 8                      # tick labels of every showcase figure (the course default, 14, is too large here)


def apply_showcase_style() -> None:
    """Call right after apply_style(): the showcase tick labels use TICK_FONTSIZE (legends and labels keep theirs)."""
    plt.rcParams["xtick.labelsize"] = TICK_FONTSIZE
    plt.rcParams["ytick.labelsize"] = TICK_FONTSIZE


D_POINT_KWARGS = dict(color="black", s=30, edgecolors="white", linewidths=0.6, zorder=4)
# D and D_test: larger dots with a white border (it separates overlapping dots). D_test: teal (teal = test, as in ERROR_COLORS["test"]); D stays black.
TEST_POINT_KWARGS = dict(facecolors=PALETTE["teal"], edgecolors="white", s=30, linewidths=0.6, zorder=3)
FIT_LW = 2.                           # line width of the OLS fits
KNN_LW = 1.5                          # line width of the k-NN fits (steps) ...
K1_LW = 0.5                           # ... except k = 1, which is very jagged


def candidate_axis(ax, slots: Slots, shown_keys, y_limits, ylabel: str) -> None:
    """x axis of the candidate slots (slots.keys order), ticks labelled only for the shown candidates."""
    ax.set_xlim(-0.5, slots.n_slots - 0.5)
    ax.set_ylim(*y_limits)
    ax.set_xticks([slots.keys.index(key) for key in shown_keys])
    ax.set_xticklabels([slots.tick_label(key) for key in shown_keys])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(ylabel, labelpad=2)      # the units' superscripts widen the rotated label: 2 pt instead of 4


def scoreboard_layers(slots: Slots, layers: dict) -> tuple:
    """The candidate keys a scoreboard with these layers shows: the base slots, or all with show_log_d."""
    return slots.keys if layers.get("show_log_d") else slots.keys[:slots.n_base]


def draw_scoreboard(ax, scores: ShowcaseScores, slots: Slots, layers: dict, test_sq: dict, y_limits) -> tuple:
    """
    The scoreboard layers of L8_showcase.py on ax (scores over the slots):
    show_train (open markers), show_cv (filled, +- 1 SE), show_log_d (the
    last slot), show_winner (star above the minimum CV among the candidates
    shown), show_test (diamonds, +- SE, for the keys of test_sq only).
    Returns (legend handles, labels, shown keys).
    """
    shown = scoreboard_layers(slots, layers)
    handles, labels = [], []
    for key in shown:
        i, color = slots.keys.index(key), slots.style(key)["color"]
        if layers.get("show_train"):
            ax.plot(i + SCORE_OFFSETS["train"], scores.train[i], mec=color, **TRAIN_MARKER)
        if layers.get("show_cv"):
            ax.errorbar(i + SCORE_OFFSETS["cv"], scores.cv_mean[i], yerr=scores.cv_se[i], color=color,
                        **CV_MARKER, **ERRORBAR_KWARGS)
        if layers.get("show_test") and key in test_sq:
            mean, se = mean_and_se(test_sq[key])
            ax.errorbar(i + SCORE_OFFSETS["test"], mean, yerr=se, color=color, mfc=color, **TEST_MARKER,
                        **ERRORBAR_KWARGS)
    if layers.get("show_train"):
        handles.append(Line2D([], [], mec="black", **{**TRAIN_MARKER, "clip_on": True}))
        labels.append("training error")
    if layers.get("show_cv"):
        handles.append(Line2D([], [], color="black", **CV_MARKER))
        labels.append(r"5-fold CV $\pm$ 1 SE" if scores.fold_mse.shape[0] == 5
                      else rf"{scores.fold_mse.shape[0]}-fold CV $\pm$ 1 SE")
    if layers.get("show_cv") and layers.get("show_winner"):
        n_shown = len(shown)
        w = int(np.argmin(scores.cv_mean[:n_shown]))
        ax.plot(w + SCORE_OFFSETS["cv"], scores.cv_mean[w] + scores.cv_se[w] + WINNER_GAP, **WINNER_MARKER)
        handles.append(Line2D([], [], **WINNER_MARKER))
        labels.append("minimum CV")
    if layers.get("show_test") and test_sq:
        handles.append(Line2D([], [], color="black", mfc="black", **TEST_MARKER))
        labels.append(r"test error $\pm$ SE")
    candidate_axis(ax, slots, shown, y_limits, SCORE_YLABEL)
    return handles, labels, shown


def fit_grid(observed: ObservedData, n_grid: int = 2000) -> np.ndarray:
    """Distances at which fits are drawn: n_grid points over the range of D (our data only)."""
    return np.linspace(observed.distance.min(), observed.distance.max(), n_grid)


def draw_fits(ax, observed: ObservedData, keys, grid: np.ndarray, slots: Slots) -> tuple:
    """The candidates in keys, each fitted on ALL of D, drawn on grid (k-NN as steps); (handles, labels)."""
    specs = [slots.spec(key) for key in keys]
    predictions = predict_candidates(specs, observed.distance, observed.pace, grid)
    handles, labels = [], []
    for key, prediction in zip(keys, predictions):
        spec = slots.spec(key)
        lw = FIT_LW if spec.family != "knn" else (K1_LW if spec.k == 1 else KNN_LW)
        style = dict(lw=lw, zorder=5, **slots.style(key))
        ax.plot(grid, prediction, **style)
        handles.append(Line2D([], [], **style))
        labels.append(slots.label(key))
    return handles, labels


# ----------------------------------------------------------------------
# The CV curve of the grid mode (L8_showcase_cv_curve, L8_reveal_cv_curve): training error and CV of k-NN against
# the flexibility 1/k (log axis, as in L7_bias_variance_knn.py: flexibility grows to the right, the left end is
# k = 100, the right end k = 1), the CV of the line and of OLS log d as horizontal levels.
# ----------------------------------------------------------------------
TRAIN_CURVE_KWARGS = dict(color=ERROR_COLORS["train"], lw=2.0, marker="o", ms=4.5, zorder=4)     # orange
CV_CURVE_KWARGS = dict(color=ERROR_COLORS["cv"], lw=2.0, marker="o", ms=4.5, zorder=5)           # purple
CV_BAR_KWARGS = dict(elinewidth=1.4, capsize=2.5, capthick=1.4)
LEVEL_LW = 2.0
CV_CURVE_LIMITS = (0.0, 0.24)        # MSE: room for k = 100 (CV about 0.20) and for the legend


CURVE_TICK_KS = (1, 2, 5, 10, 20, 50, 100)      # the x ticks of the curve figures, labelled 1, 1/2, 1/5, ...


def cv_curve_axis(ax, grid, y_limits=CV_CURVE_LIMITS, y_step: float = 0.04) -> None:
    """
    The axes of the curve figures (CV curve, training curve): flexibility 1/k on a log axis over the grid,
    ticks at 1/k for the k of CURVE_TICK_KS inside the grid's range, labelled as fractions; MSE up.
    """
    set_inv_k_axis(ax, grid)
    ticks = [k for k in CURVE_TICK_KS if k <= max(grid)]
    ax.xaxis.set_major_locator(FixedLocator([1.0 / k for k in ticks]))
    ax.xaxis.set_major_formatter(FixedFormatter(["1" if k == 1 else f"1/{k}" for k in ticks]))
    ax.set_ylim(*y_limits)
    ax.yaxis.set_major_locator(MultipleLocator(y_step))
    ax.set_ylabel(SCORE_YLABEL, labelpad=2)


def draw_cv_curve(ax, scores: GridScores, layers: dict) -> tuple:
    """
    The Act 1 layers of the CV curve on ax: show_train (training error of
    k-NN on D, orange), show_cv (5-fold CV mean +- 1 SE, purple), show_line
    (CV of the line, a horizontal orange level), show_khat (star above the
    minimum CV, at k_hat), show_log_d (CV of OLS log d, a dashed horizontal
    orange level). Returns (legend handles, labels).
    """
    inv_k = 1.0 / np.asarray(scores.grid, dtype=float)
    knn = scores.knn_columns
    handles, labels = [], []
    if layers.get("show_train"):
        ax.plot(inv_k, scores.train[knn], **TRAIN_CURVE_KWARGS)
        handles.append(Line2D([], [], **TRAIN_CURVE_KWARGS))
        labels.append("training error")
    if layers.get("show_cv"):
        ax.errorbar(inv_k, scores.cv_mean[knn], yerr=scores.cv_se[knn], **CV_CURVE_KWARGS, **CV_BAR_KWARGS)
        handles.append(Line2D([], [], **CV_CURVE_KWARGS))
        labels.append(r"5-fold CV $\pm$ 1 SE")
    if layers.get("show_line"):
        level = dict(**scores.slots.style("ols_distance"), lw=LEVEL_LW, zorder=3)      # orange, solid
        ax.axhline(scores.cv_mean[0], **level)
        handles.append(Line2D([], [], **level))
        labels.append(r"CV of OLS, $x$")
    if layers.get("show_log_d"):
        level = dict(**scores.slots.style("ols_log_distance"), lw=LEVEL_LW, zorder=3)  # orange, dashed
        ax.axhline(scores.cv_mean[-1], **level)
        handles.append(Line2D([], [], **level))
        labels.append(r"CV of OLS, $\log x$")
    if layers.get("show_khat"):
        i = scores.k_hat_index
        ax.plot(inv_k[i], scores.cv_mean[1 + i] + scores.cv_se[1 + i] + WINNER_GAP, **WINNER_MARKER)
        handles.append(Line2D([], [], **WINNER_MARKER))
        labels.append(r"minimum CV ($\hat k$)")
    return handles, labels


def pace_axes(ax, setup: ShowcaseSetup) -> None:
    """Distance and pace axes of every showcase data / fit figure: limits from setup, pace as M:SS."""
    ax.set_xlim(*setup.distance_limits)
    ax.set_ylim(*setup.pace_limits)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
    ax.set_xlabel("distance (km)")
    ax.set_ylabel("pace (min/km)")


# ----------------------------------------------------------------------
# The Quest figure (training error and CV of k-NN against 1/k), shared by the two scripts: L8_showcase.py draws it,
# L8_showcase_oracle.py draws the same thing (same canvas, axes, y limits, style) and adds the truth on top.
# ----------------------------------------------------------------------
CURVE_K_MAX = 50                     # the k shown: the selection grid up to this (the whole grid still decides k_hat)
CURVE_Y_LIMITS = (0.0, 0.12)         # MSE
CURVE_FIT_KS = (1, 15, 50)           # the k marked on the curves (show_marks), in the colours of the fits figure
                                     # (knn1, knn_hat = 15, knn50), as on the slides (L8 slides 23-26, 34)
CURVE_TRAIN_KWARGS = dict(color="black", lw=1.5, marker="o", ms=3.5, mec="white", mew=0.5, zorder=4, clip_on=False)   # k = 1 sits at y = 0
CURVE_MARK_MS = 9                  # size (pt) of the coloured dots at the k of fit_ks and of the line's points (curve dots: 3.5-4.5)
CURVE_DIAMOND_MS = 8                # the CV is drawn with diamonds (training: circles); smaller, as a diamond looks bigger
AXIS_ZORDER = 10                    # the line's points sit on the y axis, above the left spine (zorder 2.5) and the curves
CURVE_CV_COLOR = FIT_COLOR_CYCLE[1]   # our blue (#2066A8): the CV curve of the Quest
CURVE_FOLD_KWARGS = dict(color=CURVE_CV_COLOR, ls="", alpha=0.6, marker="D", ms=3, mew=0, zorder=3, clip_on=False)   # diamonds, no border
CURVE_POINT_KWARGS = dict(marker="o", ms=CURVE_MARK_MS, ls="", clip_on=False, zorder=AXIS_ZORDER)   # the line's points on the y axis



def curve_columns(grid, k_max: int) -> list:
    """Positions in the grid of the k shown on the curve figures: the selection grid up to curve_k_max."""
    return [j for j, k in enumerate(grid.grid) if k <= k_max]


def one_se_style(layers: dict, default: str) -> str:
    style = layers.get("one_se_style", default)
    if style not in ("band", "line", "both"):
        raise ValueError(f"one_se_style must be 'band', 'line' or 'both', not {style!r}.")
    return style


def curve_name(layers: dict, one_se: str = "band") -> str:
    parts = [name for name, key in (("train", "show_train"), ("linetrain", "show_line_train"), ("marks", "show_marks"),
                                    ("cv", "show_cv"), ("folds", "show_folds"),
                                    ("linecv", "show_line_cv"), ("khat", "show_khat"), ("onese", "show_one_se"),
                                    ("regions", "show_regions"), ("logd", "show_log_d"), ("logcv", "show_log_cv")) if layers.get(key)]
    if layers.get("show_one_se"):
        parts[parts.index("onese")] = f"onese-{one_se_style(layers, one_se)}"
    if layers.get("no_se"):
        parts.append("nose")                                   # the CV curve without its error bars
    return "curve-" + "-".join(parts)



def draw_quest_curve(ax, grid: GridScores, layers: dict, k_max: int = CURVE_K_MAX, y_limits=CURVE_Y_LIMITS,
                     fit_ks=CURVE_FIT_KS, one_se: str = "band") -> tuple:
    """
    The Quest on ax: training error and CV of k-NN against 1/k over the k of curve_columns(); the line's training
    error and CV are points on the y axis (left edge of the axes), the CV of OLS log d a short dashed tick there.
    Returns (legend handles, labels, on_axis, axis_plot): on_axis the artists sitting on the y axis (see
    check_on_axis) and axis_plot(y, **kwargs) the function that adds one more such artist (the oracle's points).
    The legend is left to the caller.
    """
    cols = curve_columns(grid, k_max)
    ks = np.array([grid.grid[j] for j in cols], dtype=float)
    inv_k, rows = 1.0 / ks, [1 + j for j in cols]                  # rows: the k-NN columns of the grid scores
    cv_curve_axis(ax, ks, y_limits, y_step=0.02)
    left = ax.get_xlim()[0]
    # The line's points (OLS on d) sit exactly on the y axis: x = the left x limit, no offset, clip_on=False, above the
    # spine. on_axis collects every such artist; they are checked before saving (see check_on_axis).
    on_axis = []

    def axis_plot(y, **kwargs):
        """Plot at x = the left x limit (the y axis); y a number or a list; the artist is kept for the check."""
        ys = np.atleast_1d(np.asarray(y, dtype=float))
        (line,) = ax.plot(np.full(ys.shape, left), ys, **{"clip_on": False, **kwargs})
        on_axis.append(line)
        return line

    orange = grid.slots.style("ols_distance")["color"]
    handles, labels = [], []
    if layers.get("show_train"):
        ax.plot(inv_k, grid.train[rows], **CURVE_TRAIN_KWARGS)
        handles.append(Line2D([], [], **CURVE_TRAIN_KWARGS))
        labels.append(r"training, $k$-NN")
    if layers.get("show_line_train"):                              # orange point with a white border
        style = dict(**{**CURVE_POINT_KWARGS, "zorder": AXIS_ZORDER - 0.5}, mfc=orange, mec="white", mew=0.5)
        axis_plot(grid.train[0], **style)                          # below the CV diamond, which is drawn above it
        handles.append(Line2D([], [], **{**style, "clip_on": True}))
        labels.append(r"training, OLS $x$")
    if layers.get("show_folds"):                                   # the per-fold MSE as grey dots, below the CV curve
        # Blue (the CV colour), except at the k of fit_ks (the colour of that k in the fits figure) and for the line (its orange).
        k_color = {k: grid.slots.style(key)["color"] for k, key in zip(fit_ks, ("knn1", "knn_hat", "knn50"))}
        for j in range(grid.fold_mse.shape[0]):
            ax.plot(inv_k, grid.fold_mse[j, rows], **CURVE_FOLD_KWARGS)
            for k, color in k_color.items():
                ax.plot(1.0 / k, grid.fold_mse[j, 1 + list(grid.grid).index(k)], **{**CURVE_FOLD_KWARGS, "color": color})
            axis_plot(grid.fold_mse[j, 0], **{**CURVE_FOLD_KWARGS, "color": orange, "zorder": AXIS_ZORDER - 2})   # its five fold values
        handles.append(Line2D([], [], **{**CURVE_FOLD_KWARGS, "alpha": 1.0}))
        labels.append(r"one fold, $k$-NN")
    if layers.get("show_cv"):
        style = dict(color=CURVE_CV_COLOR, lw=2.0, marker="D", ms=4.0, mec="white", mew=0.5, zorder=5)
        with_bars = not layers.get("no_se")                        # error bars (SE over the K folds) unless no_se
        if with_bars:
            ax.errorbar(inv_k, grid.cv_mean[rows], yerr=grid.cv_se[rows], elinewidth=0.5, capsize=2.5, capthick=0.5,
                        **style)
        else:
            ax.plot(inv_k, grid.cv_mean[rows], **style)
        handles.append(Line2D([], [], **style))
        labels.append(r"CV $\pm$ 1 SE, $k$-NN" if with_bars else r"CV, $k$-NN")
    if layers.get("show_line_cv"):                                 # filled orange diamond (CV = diamonds)
        style = dict(**{**CURVE_POINT_KWARGS, "marker": "D", "ms": CURVE_DIAMOND_MS}, mfc=orange, mec="white", mew=0.5)
        if not layers.get("no_se"):                                # the line's SE over the folds, behind its diamond
            bar = dict(color=orange, lw=0.5, zorder=AXIS_ZORDER - 1)
            ends = [grid.cv_mean[0] - grid.cv_se[0], grid.cv_mean[0] + grid.cv_se[0]]
            axis_plot(ends, **bar)
            axis_plot(ends, ls="", marker="_", ms=5, mew=0.5, **bar)                # the caps (2.5 pt each side)
        axis_plot(grid.cv_mean[0], **style)
        handles.append(Line2D([], [], **{**style, "clip_on": True}))
        labels.append(r"CV $\pm$ 1 SE, OLS $x$" if not layers.get("no_se") else r"CV, OLS $x$")
    if layers.get("show_marks"):                                   # the k of the fits figure, above the curves
        colors = [grid.slots.style(key)["color"] for key in ("knn1", "knn_hat", "knn50")]
        for k, color in zip(fit_ks, colors):
            j = list(ks).index(k)
            for y, marker, size in (([(grid.train[rows[j]], "o", CURVE_MARK_MS)] if layers.get("show_train") else [])
                                    + ([(grid.cv_mean[rows[j]], "D", CURVE_DIAMOND_MS)] if layers.get("show_cv") else [])):
                ax.plot(1.0 / k, y, marker=marker, ms=size, mfc=color, mec="white", mew=0.8, ls="", clip_on=False, zorder=6)
    if layers.get("show_log_cv"):                                  # open diamond on the y axis with its SE bar (as the line's), no tick
        bar = dict(color=orange, lw=0.5, zorder=AXIS_ZORDER - 1)
        ends = [grid.cv_mean[-1] - grid.cv_se[-1], grid.cv_mean[-1] + grid.cv_se[-1]]
        axis_plot(ends, **bar)
        axis_plot(ends, ls="", marker="_", ms=5, mew=0.5, **bar)
        style = dict(**{**CURVE_POINT_KWARGS, "marker": "D", "ms": CURVE_DIAMOND_MS}, mfc="white", mec=orange, mew=1.2)
        axis_plot(grid.cv_mean[-1], **style)
        handles.append(Line2D([], [], **{**style, "clip_on": True}))
        labels.append(r"CV $\pm$ 1 SE, OLS $\log x$")
    if layers.get("show_log_d"):                                   # open diamond on the y axis + a short dashed tick
        ax.plot([left, left * 1.5], [grid.cv_mean[-1]] * 2, color=orange, lw=2.2, dashes=(2.0, 1.2), clip_on=False,
                zorder=AXIS_ZORDER - 1)
        axis_plot(grid.cv_mean[-1], **{**CURVE_POINT_KWARGS, "marker": "D", "ms": CURVE_DIAMOND_MS}, mfc="white", mec=orange, mew=1.2)
        handles.append(Line2D([], [], color=orange, lw=2.2, dashes=(2.0, 1.2)))
        labels.append(r"CV, OLS $\log x$")
    if layers.get("show_khat"):                                    # exactly on the CV curve
        ax.plot(1.0 / grid.k_hat, grid.cv_mean[1 + grid.k_hat_index], **WINNER_MARKER)
        handles.append(Line2D([], [], **{**WINNER_MARKER, "ms": 9}))
        labels.append(r"minimum CV ($\hat k$)")
    if layers.get("show_one_se"):
        # The one-SE rule: every k whose CV is within one SE (of the minimum's) of the minimum, and the largest of them
        # (the simplest model) as the choice. Band from the minimum CV to minimum + its SE across the whole x range;
        # no marker for the k inside it, k_hat or the one-SE choice: they are in the report only.
        style = one_se_style(layers, one_se)
        low = grid.cv_mean[1 + grid.k_hat_index]
        bound = low + grid.cv_se[1 + grid.k_hat_index]
        if style in ("band", "both"):
            ax.axhspan(low, bound, color=CURVE_CV_COLOR, alpha=0.15, lw=0, zorder=1)
        if style in ("line", "both"):
            ax.axhline(bound, color="black", ls=":", lw=1.5, zorder=3)
    if layers.get("show_regions"):                                 # text on the axes: removed in the minimal version
        ax.text(0.97, 0.97, "overfitting", transform=ax.transAxes, ha="right", va="top", fontsize=12)
        ax.text(0.09, 0.97, "underfitting", transform=ax.transAxes, ha="left", va="top", fontsize=12)
    return handles, labels, on_axis, axis_plot


def check_on_axis(name: str, artists: list, ax) -> dict:
    """
    The line's points of one curve figure: every artist at x = the left x limit exactly, no transform other than the
    data transform (no offset), clip_on False, drawn above the left spine.
    """
    left = ax.get_xlim()[0]
    spine = ax.spines["left"].get_zorder()
    problems = []
    for artist in artists:
        if not np.all(np.asarray(artist.get_xdata(), dtype=float) == left):
            problems.append("x differs from the left x limit")
        if artist.get_clip_on():
            problems.append("clip_on is True")
        if artist.get_transform() is not ax.transData:
            problems.append("a transform other than the data transform")
        if not artist.get_zorder() > spine:
            problems.append("not above the spine")
    return dict(name=name, left=left, n=len(artists), problems=sorted(set(problems)))


