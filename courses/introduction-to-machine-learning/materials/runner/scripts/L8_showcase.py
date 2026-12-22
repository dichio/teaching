"""
Lecture 8, slides 21-28 and 32-34, showcase Act 1 (after the protocol):
the protocol run on ONE runner dataset, from our point of view. No truth,
no oracle, nothing beyond the data we hold.

Slide figures (the default figures and layer lists make exactly these;
minimal, tick numbers kept; results/, PDF, with the report and table
L8_showcase.{txt,csv}, whose numbers are also on the drawn tables of
slides 27-28 and 34):
    L8_showcase_data-D-test-black_minimal                       slide 21
    L8_showcase_data-D-test-note_minimal                        slide 22
    L8_showcase_data-folds_minimal                              slide 24
    L8_showcase_fits-olsd-knn1-knnhat-knn50_minimal             slide 23
    L8_showcase_fits-{olsd,knn1,knnhat,knn50}_minimal           slide 25 (olsd also 32,
                                                                knnhat also 26)
    L8_showcase_fits-{knn5,knn20}_minimal                       slide 26
    L8_showcase_fits-olslogd_minimal                            slide 33
    L8_showcase_curve-train-linetrain-marks_minimal             slide 23
    L8_showcase_curve-train-linetrain-marks-cv-folds-linecv-nose_minimal
                                                                slide 24
    L8_showcase_curve-train-linetrain-marks-cv-linecv_minimal   slide 25
    L8_showcase_curve-train-linetrain-marks-cv-linecv-onese-band-regions_minimal
                                                                slide 26
    L8_showcase_curve-cv-linecv-logcv_minimal                   slide 34
    L8_showcase_assess-fit-test-gaps_minimal                    slides 27-28
    L8_showcase_residuals-olsd-binned_minimal                   slide 32
    L8_showcase_logx_fit-points-logx_minimal                    slide 33
The other layers of each family are listed in the Config, commented out
(on no slide); so are the families scores, folds and subsets.

The question: which predictor should we use, and how well will it do?
Config.candidates picks the candidates:
    "grid"   (default) the line (OLS on distance) against k-NN with k chosen
             by CV on a grid (SelectionSetup.k_grid for the training folds
             of 120 of 5-fold CV on n = 150: K_CANDIDATES up to 100); ONE
             argmin over the line and the whole grid, all with the same 5
             folds; k_hat is the k with the minimum CV. Then OLS on log
             distance joins, suggested by the residuals. The candidates of
             the scoreboard are the slots OLS x, k-NN(k_hat), OLS log x;
    "three"  an alternative set of candidates, the three predictors of the Lecture 6
             picture (OLS on distance, k-NN with k = 1, k-NN with k = 5),
             then OLS on log distance. Its outputs carry the stem
             L8_showcase_three (the grid ones L8_showcase), so nothing is
             overwritten when one switches.

HARD RULE: this script never imports or computes the true f, the oracle
sample, the noise sigma or any oracle quantity. It holds D (the data we
fit and cross-validate on) and D_test, sealed (showcase.HeldOut): D_test
comes out only through HeldOut.display() in the data figures (drawn, no
number computed from it) and HeldOut.open() in the final assessment (the
one place it enters a number), both logged and counted. Enforced in four
ways, all reported: the data come from showcase.showcase_data() as
ObservedData, which has no true-pace field; the script's own source is
parsed (ast) and must not name any oracle or truth helper
(FORBIDDEN_NAMES); the test-set log is printed; the script stops unless
D_test is used for assessment exactly once (HeldOut.n_opened == 1).

Data (runner/src/showcase.py ShowcaseSetup, shared with
L8_showcase_oracle.py): the distance-only runner model generated in
memory (nothing written to runner/data/). ONE dataset of n_runners = 200
from np.random.default_rng([random_seed, dataset_index, 0]) (draw_dataset:
the 200 rows, then one permutation from the same generator); D = the
first n = 150, D_test = the last n_test = round(0.25 x 200) = 50, set
aside before anything is fitted. These are exactly the 200 runners of the
slide 12 pool (L8_split_fraction.py), checked and reported. Main folds:
K = 5, kfold_indices(150, 5, default_rng([random_seed, dataset_index,
1])), the same folds for every candidate and every step that uses "the"
CV.

Steps ("the three" below are the
slots OLS x, k-NN(k_hat) and OLS log x in the grid mode, where "the two"
are the first two of them):
    1. the question: the candidates fitted on D (figures data, fits);
    2. training error ranks them wrongly: k = 1 scores exactly 0;
    3. 5-fold CV on D, the same folds for all: scores +- SE (the CV curve
       against the flexibility 1/k in the grid mode), then the per-fold
       (paired) view; the winner among the three;
    4. how sure are we? paired differences against the winner (SE over
       folds), and S = n_refolds new fold assignments of the same D (grid
       mode: k_hat chosen again on each, its distribution reported);
    5. would more data change the answer? CV on random subsets of D of
       size m (subset_sizes), S = n_subsets subsets per size (grid mode:
       k_hat chosen on each subset's folds, over the grid of that size);
    6. diagnosis: the residuals of the line on D against distance, with
       binned means (training residuals: legitimate for diagnosis, because
       the choice they suggest is then judged by CV, not by them);
    7. OLS on log distance joins, on the same folds;
    8. the CV-chosen k-NN (key knn_hat) refitted on all of D, assessed ONCE
       on D_test (Config.assess, default ["knn_hat"]: the first and only
       clean assessment). D_test was never used before. OLS log x is
       assessed later, as the flagged "test set used twice" case, with
       assess = ["knn_hat", "ols_log_distance"]; that second assessment is
       labelled the "protocol rerun with log x in the candidate list" and the
       report warns that D_test is used twice in reality.

Random streams (new ones end in the tag 8: numpy pads seed lists with
zeros, so a list ending in 0 would merge with a shorter one, e.g. the
proposed [seed, 0, 4, 0] is [seed, 0, 4], a split of L8_split_fraction.py):
    dataset          default_rng([seed, dataset_index, 0])   (= the slide 12 pool)
    main folds       default_rng([seed, dataset_index, 1])
    refold s         default_rng([seed, dataset_index, 4, s, 8])
    subset (m, s)    default_rng([seed, dataset_index, 5, m, s, 8]): the
                     subset (rng.choice of m of the n runners, without
                     replacement), then its 5 folds, from that generator;
                     m = n is D itself with the S refolds instead.
The report checks them against the streams of the other L7 / L8 scripts
(selection.seed_collisions).

Which figures are made: Config.figures, the first block of the config,
lists the families to plot (delete a name to skip that family); every
family also has its own layer list below it.

Figures (12 x 8 cm, fixed margins in cm, common.plot_style L6 layout, tick
labels 8 pt; each family shares its canvas and axes, so its PDFs overlay;
names list the layers; minimal = True: no text but the tick numbers
(keep_tick_labels), <name>_minimal.pdf):
    L8_showcase_curve-<layers>      (grid mode) the Quest: training error and
                                    5-fold CV of k-NN against the
                                    flexibility 1/k (log axis from 1/50 to 1,
                                    ticks 1/50, 1/20, ... 1; the left end
                                    underfits, the right end overfits) over
                                    the k of the selection grid up to
                                    Config.curve_k_max (1, 2, 3, 4, 5, 7, 10,
                                    15, 20, 30, 50), y from 0 to 0.12.
                                    Layers: show_train (black line with
                                    dots), show_line_train (the line's
                                    training error, an orange point with a
                                    white border exactly on the y axis), show_cv
                                    (CV +- 1 SE, blue diamonds), show_folds (the
                                    per-fold validation MSE of every k: small
                                    diamonds, no border, no lines, below the
                                    CV curve; blue, except at the k of fit_ks
                                    (the colour of that k in the fits figure)
                                    and for the line's five values on the y
                                    axis (orange); no_se drops the CV error bars (the folds PDF);
                                    the report gives the per-fold k_hat and
                                    the maximum), show_line_cv (the line's CV, a
                                    filled orange diamond on the y axis, +- 1 SE
                                    over the folds unless no_se),
                                    show_marks (filled dots at the k of
                                    Config.fit_ks, on the training curve and,
                                    with show_cv, on the CV curve, in the
                                    colours of the fits figure),
                                    show_khat (star at k_hat, on the CV
                                    curve; in no default PDF: nothing marks
                                    the minimum), show_one_se (the one-SE rule:
                                    a light band from the minimum CV to minimum
                                    + its SE across the whole x range, as
                                    Config.one_se_style "band" (default; reads
                                    better: it does not cross the error bars)
                                    or "line" (dotted line at the threshold) or
                                    "both", also per layer; no marker for
                                    k_hat, the k inside the band or the one-SE
                                    choice: they are in the report only),
                                    show_regions
                                    ("underfitting" / "overfitting"; gone in
                                    minimal), show_log_d (the CV of OLS log
                                    d, an open orange diamond on the y axis
                                    with a short dashed tick). One PDF per Config.curve_layers
                                    entry; CV error bars = SE over the K folds;
                                    the report checks the y limits and gives
                                    k_hat, the threshold, the k within one SE
                                    and the one-SE choice;
    L8_showcase_data-<layers>       the 200 runners: D (black dots), D_test
                                    (filled teal dots, white border), the split note;
                                    test_black layer: D_test black too, no legend;
                                    show_folds_all layer (data-folds): the 150
                                    points of D coloured by their fold of the
                                    main 5-fold split (FOLD_COLORS of
                                    common/plot_style.py: five colours that
                                    are none of the candidate colours, the CV
                                    CV blue or the teal of D_test), legend
                                    "fold 1" ... "fold 5" (gone in minimal);
                                    highlight_fold = j layer (data-fold<j>):
                                    fold j in its colour, the other four
                                    black; D_test is neither drawn nor
                                    opened by these two layers; the report
                                    gives the colours and the fold sizes;
    L8_showcase_fits-<candidates>   D (black dots, behind the curves) and
                                    the candidates fitted on all of D (k-NN
                                    as steps), one PDF per Config.fit_sets
                                    entry (grid mode: the line; + k = 1;
                                    + k_hat; + k = 50, the underfit end;
                                    line, k_hat, k = 50 and OLS log x).
                                    Line styles: the line orange 2 pt, k = 1
                                    dark grey 0.5 pt, k_hat brown and k = 50
                                    oxblood 1.5 pt;
    L8_showcase_assess-<layers>     the assessment of k-NN(k_hat) (same axes as data / fits): D
                                    (light grey, Config.assess_show_D), the
                                    k_hat fit refitted on all of D (brown),
                                    D_test (teal dots), a thin vertical teal
                                    segment from each test point to the fit
                                    (its error). Layers: show_fit,
                                    show_test, show_gaps. D_test comes from
                                    the ONE opening of the assessment
                                    (showcase.assess_with_test_set): no
                                    extra opening;
    L8_showcase_scores-<layers>     the scoreboard (slots: OLS x, k-NN(k_hat)
                                    in the grid mode): training error (open),
                                    5-fold CV +- 1 SE (filled), log x slot
                                    (empty until show_log_d), the minimum
                                    CV (star), the test error +- SE of the
                                    Config.assess candidates (diamonds);
    L8_showcase_folds-<candidates>  the per-fold validation MSE, one thin
                                    grey line per fold, the CV mean on top;
    L8_showcase_refolds-<candidates>  share of the S fold assignments of D
                                    choosing each candidate;
    L8_showcase_subsets_wins[-with_olslogd]   share of the subsets won by
                                    each candidate against m (log axis);
    L8_showcase_subsets_cv[-with_olslogd]     mean CV +- SE over subsets
                                    against m (learning curves seen from
                                    our data);
    L8_showcase_residuals-<layers>  residuals of the line on D against
                                    distance, binned means, OLS on log x.
The data, fit and residual figures share the distance axis limits
(ShowcaseSetup), the data and fit figures also the pace axis (M:SS).

Output (results/): the PDFs, L8_showcase.csv (per candidate: training
error, CV mean and SE, per-fold MSE, OLS coefficients, test error if
assessed) and L8_showcase.txt (settings, seeds, the checks, the tables of
every step, the assessment, the typicality of dataset 0 among the next
Config.n_typicality datasets).

Notation (L8 deck): D the data we fit and cross-validate on (n), D_test
held out (n_test); folds D_1 ... D_K, K = 5 (capital), k the number of
neighbours; R_hat_test the test error. m the size of a subset of D.
Target y = pace (code: pace_min_per_km), d the distance.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import ast
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator, ScalarFormatter

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.fitting import kfold_indices, ols_fit, paired_difference_se  # noqa: E402
from common.plot_style import (  # noqa: E402
    FOLD_COLOR_NAMES, FOLD_COLORS, L6_FIGSIZE_CM, L6_LEGEND_KWARGS, L6_MARGINS_CM, apply_style, new_figure_margins_cm, save_pdf,
)
from runner.src.analysis import RESULTS_DIR  # noqa: E402
from runner.src.selection import (  # noqa: E402
    OLS_DISTANCE, OLS_LOG_DISTANCE, SHOWCASE_FOUR, SHOWCASE_MODES, SHOWCASE_RANKS, Slots,
    cross_validate, predict_candidates, seed_collisions, showcase_k_grid,
)
from runner.src.showcase import (  # noqa: E402
    CURVE_FIT_KS, CURVE_K_MAX, CURVE_Y_LIMITS, D_POINT_KWARGS, TEST_POINT_KWARGS, GridScores, ObservedData, OverlayCheck, ShowcaseSetup,
    apply_showcase_style,
    assess_with_test_set, candidate_axis, check_on_axis, curve_columns as shared_curve_columns, curve_name as shared_curve_name, draw_fits, draw_quest_curve, draw_scoreboard, fit_grid, grid_slot_cv,
    mean_and_se, mode_scores, pace_axes, pool_identity, showcase_data, showcase_folds, showcase_rng, showcase_seed,
)


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # ==================================================================
    # WHAT TO PLOT (first block: edit this and the output format; the layer lists of each family are below)
    # ==================================================================
    # The figure families to make; delete a name to skip that family. The report and the CSV are always written.
    #   "data"         the 200 runners (data_layers)           "curve"        the Quest: training error and CV against 1/k
    #   "fits"         the fits on D (fit_sets)                (curve_layers; grid mode only)
    #   "assess"       the assessment of k_hat (assess_layers; grid mode, needs "knn_hat" in assess)
    #   "scores"       the scoreboard (figure_set)             "folds"        per-fold CV and the share of refolds
    #   "subsets"      subsets of D: wins and CV               "residuals"    residuals of the line (residual_layers)
    #   "logx"         pace and residuals against x on a log axis: the fit of OLS on log x (logx_fit_layers,
    #                  logx_residual_layers)
    # Default: the families on the slides; also "scores", "folds", "subsets".
    figures: tuple = ("data", "curve", "fits", "assess", "residuals", "logx")
    minimal: bool = True                # same layout, no text but the tick numbers; <name>_minimal.pdf
    keep_tick_labels: bool = True       # minimal only: keep the tick numbers (5, 10, ...), drop all other text
    # The candidates: "grid" (the line against k-NN with k chosen by CV on a grid; the default) or "three" (the
    # Lecture 6 trio: the line, k-NN with k = 1, k-NN with k = 5; outputs named L8_showcase_three...). Must equal
    # L8_showcase_oracle.py's.
    candidates: str = "grid"
    # ==================================================================
    # Dataset, main folds and shared axis limits (runner/src/showcase.py ShowcaseSetup); L8_showcase_oracle.py
    # must use the same values.
    showcase: ShowcaseSetup = field(default_factory=ShowcaseSetup)
    # 1. data figure: one PDF per entry.
    data_layers: list = field(default_factory=lambda: [
        dict(show_D=True, show_test=True, test_black=True),    # slide 21: all 200 runners alike, D_test black, no legend
        dict(show_D=True, show_test=True, show_split_note=True),   # slide 22 (only differs by text from data-D-test)
        dict(show_folds_all=True),                       # slide 24: D coloured by its fold of the main 5-fold split
        # Not on the slides:
        # dict(show_D=True), dict(show_D=True, show_test=True),
        # *[dict(highlight_fold=j) for j in range(1, 6)],   # fold j in its colour, the other four black
    ])
    # 2. fits: one PDF per entry (candidate keys, drawn in this order; "knn<k>" is k-NN with that k, "knn_hat" the
    # k chosen by CV). None: the default sets of the mode (FIT_SETS).
    fit_sets: list = field(default_factory=lambda: [
        ("ols_distance", "knn1", "knn_hat", "knn50"),    # slide 23: the fitted curves together, without OLS log x
        ("ols_distance",), ("knn1",), ("knn_hat",), ("knn50",),   # slide 25 (ols_distance also 32, knn_hat also 26)
        ("knn5",), ("knn20",),                           # slide 26: the k-NN fits of k = 5 and k = 20, each alone
        ("ols_log_distance",),                           # slide 33: D and OLS on log x, on the original (linear) x axis
        # Not on the slides:
        # ("ols_distance", "ols_log_distance"),          # D, OLS on x and OLS on log x only
    ])
    # 3a. grid mode, the Quest: training error and CV of k-NN against 1/k, one PDF per entry (layers: see the
    # docstring). The k shown: the selection grid up to curve_k_max (the whole grid up to 100 still decides k_hat);
    # the y limits are fixed (the report checks that the curves and the SE bars fit).
    curve_k_max: int = CURVE_K_MAX
    curve_y_limits: tuple = CURVE_Y_LIMITS
    # show_one_se: "band" (a light band from the minimum CV to minimum + its SE), "line" (a dotted line at that
    # threshold) or "both"; a layer can override it with its own one_se_style key.
    one_se_style: str = "band"
    # The k marked on the curves (show_marks), in the colours of the fits figure (knn1, knn_hat, knn50): CURVE_FIT_KS
    # = (1, 15, 50), as on the slides.
    fit_ks: tuple = CURVE_FIT_KS
    curve_layers: list = field(default_factory=lambda: [
        dict(show_train=True, show_line_train=True, show_marks=True),                         # slide 23: training error
        dict(show_train=True, show_line_train=True, show_marks=True, show_cv=True, show_line_cv=True),   # slide 25: + CV
        dict(show_train=True, show_line_train=True, show_marks=True, show_cv=True, show_line_cv=True,
             show_folds=True, no_se=True),                # slide 24: + the points of each fold (no error bars)
        # slide 26: training + the line's point, CV +- 1 SE (also the line's), the marks, the regions, the one-SE band
        # (no star marks k_hat or the one-SE choice)
        dict(show_train=True, show_line_train=True, show_marks=True, show_cv=True, show_line_cv=True,
             show_regions=True, show_one_se=True),
        # slide 34: the CV of every k-NN, of the line and of OLS on log x, each with its SE bar (log x: no dashed tick)
        dict(show_cv=True, show_line_cv=True, show_log_cv=True),
        # Not on the slides:
        # the same as slide 26 without the one-SE band
        # dict(show_train=True, show_line_train=True, show_marks=True, show_cv=True, show_line_cv=True,
        #      show_regions=True),
        # CV +- 1 SE, the line's CV, the marks, the one-SE band and the CV of OLS on log x (open orange diamond on
        # the y axis); no training curve
        # dict(show_marks=True, show_cv=True, show_line_cv=True, show_one_se=True, show_log_d=True),
    ])
    # 3. scoreboard: one PDF per entry; layers show_train, show_cv, show_log_d, show_winner, show_test.
    figure_set: list = field(default_factory=lambda: [
        dict(show_train=True),
        dict(show_train=True, show_cv=True),
        dict(show_cv=True, show_winner=True),
        dict(show_cv=True, show_log_d=True, show_winner=True),
        dict(show_cv=True, show_log_d=True, show_winner=True, show_test=True),
    ])
    # 8. candidates assessed on D_test (fitted on all of D). Default: the CV-chosen k-NN only (the first and only
    # clean assessment). ["knn_hat", "ols_log_distance"] adds log x, assessed later: more than one key uses D_test
    # more than once (the report warns).
    assess: list = field(default_factory=lambda: ["knn_hat"])
    # 8b. the assessment figure (family "assess"): one PDF per entry; layers show_fit (the k_hat fit refitted on all
    # of D), show_test (D_test, teal dots), show_gaps (a vertical segment from each test point to the fit).
    assess_layers: list = field(default_factory=lambda: [
        dict(show_fit=True, show_test=True, show_gaps=True),           # slides 27-28
        # Not on the slides:
        # dict(show_fit=True), dict(show_fit=True, show_test=True),
    ])
    assess_show_D: bool = True           # D in light grey behind (False: omitted)
    # 4. paired view: how many slots to show (three mode: 3 and/or 4; grid mode: 2 and/or 3; None: both); y axis
    # (per-fold validation MSE).
    fold_sets: list = None
    folds_y_limits: tuple = (0.0, 0.16)
    # 4. new fold assignments of the same D.
    n_refolds: int = 200
    # 5. subsets of D.
    subset_sizes: list = field(default_factory=lambda: [12, 20, 30, 50, 75, 100, 150])
    n_subsets: int = 200
    include_log_d: bool = False          # adds OLS on log x to both subset figures
    subsets_cv_y_limits: tuple = (0.0, 0.16)   # MSE; None = automatic
    # 6. residuals: one PDF per entry; layers show_binned, show_log_d.
    residual_layers: list = field(default_factory=lambda: [
        dict(show_binned=True),                                        # slide 32
        # Not on the slides:
        # dict(), dict(show_binned=True, show_log_d=True),
    ])
    n_residual_bins: int = 8             # quantile bins of distance (equal counts)
    residual_limits: tuple = (-0.8, 0.8)    # min/km
    # 7. OLS on log x: the same data and residuals against x on a log axis (family "logx"; 12 x 8 cm each, the PDFs
    # of one figure overlay). The x limits are fixed here; ticks at 1, 2, 5, 10, 20, 40 km.
    logx_x_limits: tuple = (0.8, 50.0)       # km
    # logx_fit: layers show_points (D), show_logx_fit (OLS on log x, a straight line on this axis, dashed orange),
    # show_line_fit (OLS on x, solid orange: curved on this axis).
    logx_fit_layers: list = field(default_factory=lambda: [
        dict(show_points=True, show_logx_fit=True),                    # slide 33
        # Not on the slides:
        # dict(show_points=True), dict(show_points=True, show_logx_fit=True, show_line_fit=True),
    ])
    # logx_residuals: the residuals of the log x fit (same y limits as the residuals figure); layers show_binned (the mean
    # residual in the n_residual_bins quantile bins) and show_line_residuals (the line's residuals and binned means).
    logx_residual_layers: list = field(default_factory=lambda: [
        # Not on the slides:
        # dict(), dict(show_binned=True),
    ])
    n_typicality: int = 20               # the next datasets, for the typicality check (report only)
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

FIT_SETS = {
    "grid": [("ols_distance",), ("ols_distance", "knn1"), ("ols_distance", "knn1", "knn_hat"),
             ("ols_distance", "knn1", "knn_hat", "knn50"), ("ols_distance", "knn_hat", "knn50", "ols_log_distance")],
    "three": [("ols_distance",), ("ols_distance", "knn1"), ("ols_distance", "knn1", "knn5"),
              ("ols_distance", "knn1", "knn5", "ols_log_distance")],
}


FIGURE_FAMILIES = {"data", "curve", "fits", "assess", "scores", "folds", "subsets", "residuals", "logx"}


def stem(cfg: Config) -> str:
    """Output stem: L8_showcase (grid mode) or L8_showcase_three (the three mode), so nothing is overwritten."""
    return "L8_showcase" if cfg.candidates == "grid" else "L8_showcase_three"


REFOLD_STREAM = 4
SUBSET_STREAM = 5
# The script's source must not name any of these (the truth, the oracle, the noise, the data generator and the
# full Dataset, which carries the true pace; the private arrays of the sealed test set).
FORBIDDEN_NAMES = {
    "true_pace", "true_pace_test", "true_mean_pace", "TRUE_Y_COL", "draw_oracle", "oracle_rng", "oracle_mse",
    "ORACLE_INDEX", "noise_sd", "draw_sample", "draw_dataset", "generate_dataset", "run_protocol",
    "SelectionSetup", "runner_config", "Dataset", "_distance", "_pace",
}
RERUN_LABEL = "protocol rerun with log x in the candidate list"     # the second assessment (assess with OLS log x)
LEGEND_KWARGS = {**L6_LEGEND_KWARGS, "fontsize": 12, "frameon": True, "framealpha": 1.0, "edgecolor": "none",
                 "facecolor": "white"}
FOLD_LINE_KWARGS = dict(color="#929292", lw=0.9, zorder=2)
LINE_COLOR = "#F1A226"                  # orange: the line (OLS on distance)
LINE_KWARGS = dict(lw=2.0, marker="o", ms=4.5, zorder=4)
BAND_ALPHA = 0.2
BAR_WIDTH = 0.6
RESIDUAL_POINT_KWARGS = dict(color="black", s=18, linewidths=0.5, edgecolors="white", zorder=3, alpha=0.8)
BINNED_KWARGS = dict(lw=2.6, marker="o", ms=6, zorder=5)


# ----------------------------------------------------------------------
# Our view: checks that nothing beyond our data is used
# ----------------------------------------------------------------------
def names_in_source() -> set:
    """Every identifier, attribute and imported name in this script's source (ast)."""
    names = set()
    for node in ast.walk(ast.parse(Path(__file__).read_text())):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.alias):
            names.update({node.name, node.asname} - {None})
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
    return names


def our_view_check(observed: ObservedData) -> tuple:
    """(ok, lines): the source names no forbidden helper; the data object has no true-pace field."""
    names = names_in_source()
    found = sorted(names & FORBIDDEN_NAMES)
    suspicious = sorted(n for n in names if any(word in n.lower() for word in ("oracle", "sigma", "true")))
    fields = sorted(observed.__dataclass_fields__)
    ok = not found and not suspicious and fields == ["distance", "pace", "test"]
    return ok, [f"  source scan (ast, {len(names)} names): forbidden names used: {found or 'none'}; names "
                f"containing oracle / sigma / true: {suspicious or 'none'}",
                f"  data object fields: {fields} (no true pace); D_test sealed (showcase.HeldOut)",
                f"  verdict: {'PASS' if ok else 'FAIL'}"]


# ----------------------------------------------------------------------
# Computations (our data only)
# ----------------------------------------------------------------------
def winner(cv_mean: np.ndarray, n_shown: int) -> int:
    """Index (SHOWCASE_KEYS order) of the minimum CV among the first n_shown candidates."""
    return int(np.argmin(cv_mean[:n_shown]))


def cv_of_slots(distance: np.ndarray, pace: np.ndarray, folds: list, setup: ShowcaseSetup, cfg: Config) -> tuple:
    """
    (CV means of the slots, k_hat) on (distance, pace) with the given folds: the four candidates of the three
    mode (k_hat None), or OLS x, the minimum over the k grid of this many runners, OLS log x (grid mode).
    """
    if cfg.candidates == "three":
        return cross_validate(SHOWCASE_FOUR, distance, pace, folds)[1], None
    return grid_slot_cv(distance, pace, folds, showcase_k_grid(len(distance), setup.n_folds))


def refolds(observed: ObservedData, setup: ShowcaseSetup, cfg: Config) -> tuple:
    """((S, n_slots) CV means of the slots, (S,) k_hat or None) for S new fold assignments of the same D."""
    cv, k_hat = [], []
    for s in range(cfg.n_refolds):
        rng = showcase_rng(setup.random_seed, setup.dataset_index, REFOLD_STREAM, s)
        folds = kfold_indices(setup.n, setup.n_folds, rng)
        values, k = cv_of_slots(observed.distance, observed.pace, folds, setup, cfg)
        cv.append(values)
        k_hat.append(k)
    return np.array(cv), (np.array(k_hat) if cfg.candidates == "grid" else None)


def subsets(observed: ObservedData, refold_result: tuple, setup: ShowcaseSetup, cfg: Config) -> tuple:
    """
    ({m: (S, n_slots) CV means over subsets of size m}, {m: (S,) k_hat or None}); m = n is D itself with the
    refolds. Grid mode: k_hat is the minimum over the k grid of that size (k up to the smallest training fold).
    """
    out, khat = {}, {}
    for m in cfg.subset_sizes:
        if m == setup.n:
            out[m], khat[m] = refold_result
            continue
        if not 2 <= m < setup.n:
            raise ValueError(f"subset size {m} must be between 2 and n = {setup.n}.")
        smallest = m - math.ceil(m / setup.n_folds)
        if cfg.candidates == "three" and smallest < max(spec.k for spec in SHOWCASE_FOUR if spec.k):
            raise ValueError(f"m = {m}: the smallest training fold ({smallest}) cannot fit k-NN with k = 5.")
        cv, k_hat = [], []
        for s in range(cfg.n_subsets):
            rng = showcase_rng(setup.random_seed, setup.dataset_index, SUBSET_STREAM, m, s)
            rows = rng.choice(setup.n, size=m, replace=False)
            folds = kfold_indices(m, setup.n_folds, rng)
            values, k = cv_of_slots(observed.distance[rows], observed.pace[rows], folds, setup, cfg)
            cv.append(values)
            k_hat.append(k)
        out[m], khat[m] = np.array(cv), (np.array(k_hat) if cfg.candidates == "grid" else None)
    return out, khat


def binned_residuals(distance: np.ndarray, residuals: np.ndarray, n_bins: int) -> pd.DataFrame:
    """Mean distance and mean residual in n_bins quantile bins of distance (equal counts up to one)."""
    order = np.argsort(distance, kind="stable")
    rows = []
    for b, members in enumerate(np.array_split(order, n_bins)):
        rows.append(dict(bin=b + 1, n=len(members), d_min=distance[members].min(), d_max=distance[members].max(),
                         d_mean=distance[members].mean(), residual_mean=residuals[members].mean(),
                         residual_se=residuals[members].std(ddof=1) / np.sqrt(len(members))))
    return pd.DataFrame(rows)


def ols_coefficients(observed: ObservedData) -> dict:
    """(b0, b1) of OLS on x and on log x, fitted on all of D."""
    return {"ols_distance": ols_fit(observed.distance[:, None], observed.pace),
            "ols_log_distance": ols_fit(np.log(observed.distance)[:, None], observed.pace)}


def typicality(setup: ShowcaseSetup, cfg: Config) -> list:
    """
    Winners among the first n_base slots and among all the slots ("base" and "full") for datasets
    dataset_index ... + n_typicality (our view); the CV of the slots and, in the grid mode, k_hat.
    """
    rows = []
    for i in range(cfg.n_typicality + 1):
        index = setup.dataset_index + i
        slots, scores, grid = mode_scores(showcase_data(setup, index), showcase_folds(setup, index), setup,
                                          cfg.candidates)
        rows.append(dict(dataset=index, cv=scores.cv_mean, k_hat=grid.k_hat if grid else None,
                         base=slots.keys[winner(scores.cv_mean, slots.n_base)],
                         full=slots.keys[winner(scores.cv_mean, slots.n_slots)]))
    return rows


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def tags(slots: Slots, keys) -> str:
    return "-".join(slots.tag(key) for key in keys)


def plot_data(observed: ObservedData, layers: dict, setup: ShowcaseSetup, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels, parts = [], [], []
    if layers.get("show_folds_all") or layers.get("highlight_fold") is not None:
        return plot_data_folds(fig, ax, observed, layers, setup, cfg)
    if layers.get("show_D"):
        ax.scatter(observed.distance, observed.pace, **D_POINT_KWARGS)
        handles.append(Line2D([], [], marker="o", ls="", color="black", mec="white", mew=0.6, ms=5.5))
        labels.append(r"$\mathcal{D}$")
        parts.append("D")
    if layers.get("show_test"):
        distance_test, pace_test = observed.test.display("data figure: D_test drawn (no number computed from it)")
        if layers.get("test_black"):                     # test_black: D_test drawn exactly like D, so no legend
            ax.scatter(distance_test, pace_test, **D_POINT_KWARGS)
            handles, labels = [], []
            parts.append("test-black")
        else:
            ax.scatter(distance_test, pace_test, **TEST_POINT_KWARGS)
            handles.append(Line2D([], [], marker="o", ls="", color=TEST_POINT_KWARGS["facecolors"], mec="white",
                                  mew=0.6, ms=5.5))
            labels.append(r"$\mathcal{D}_\mathrm{test}$")
            parts.append("test")
    if layers.get("show_split_note"):
        ax.text(0.03, 0.96, rf"$n$ = {setup.n},  $n_\mathrm{{test}}$ = {setup.n_test}", transform=ax.transAxes,
                ha="left", va="top", fontsize=12)
        parts.append("note")
    pace_axes(ax, setup)
    if handles:
        ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "pace", f"{stem(cfg)}_data-" + "-".join(parts), cfg)


def fold_palette(cfg: Config) -> tuple:
    """(colours, names) of the folds: common/plot_style.py FOLD_COLORS and FOLD_COLOR_NAMES."""
    return FOLD_COLORS, FOLD_COLOR_NAMES


def plot_data_folds(fig, ax, observed: ObservedData, layers: dict, setup: ShowcaseSetup, cfg: Config) -> list:
    """
    The 150 points of D by their fold of the main split (showcase_folds): show_folds_all colours every fold
    (FOLD_COLORS, legend "fold 1" ... "fold 5"); highlight_fold = j draws fold j in its colour and the other four
    folds black. D_test is neither drawn nor opened.
    """
    folds = showcase_folds(setup)
    j = layers.get("highlight_fold")
    if j is not None and not 1 <= j <= len(folds):
        raise ValueError(f"highlight_fold must be between 1 and {len(folds)}, not {j!r}.")
    handles, labels = [], []
    for i, rows in enumerate(folds):
        shown = layers.get("show_folds_all") or i + 1 == j
        color = fold_palette(cfg)[0][i] if shown else "black"
        # the highlighted fold is drawn last (on top of the black points)
        ax.scatter(observed.distance[rows], observed.pace[rows],
                   **{**D_POINT_KWARGS, "color": color, "zorder": D_POINT_KWARGS["zorder"] + (1 if shown else 0)})
        if layers.get("show_folds_all"):
            handles.append(Line2D([], [], marker="o", ls="", color=color, mec="white", mew=0.6, ms=5.5))
            labels.append(f"fold {i + 1}")
    pace_axes(ax, setup)
    if handles:
        ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    name = "folds" if layers.get("show_folds_all") else f"fold{j}"
    return save(fig, "pace", f"{stem(cfg)}_data-{name}", cfg)


def fold_lines(setup: ShowcaseSetup, cfg: Config) -> list:
    """Report section of the fold-coloured data figures (empty unless a data layer uses them)."""
    if not any(layers.get("show_folds_all") or layers.get("highlight_fold") is not None
               for layers in cfg.data_layers):
        return []
    sizes = [len(rows) for rows in showcase_folds(setup)]
    return ["--- the data coloured by fold (data layers show_folds_all, highlight_fold) ---",
            f"  main fold sizes : " + ", ".join(f"D_{j + 1}: {m}" for j, m in enumerate(sizes)) + f" (sum {sum(sizes)} "
            f"= n = {setup.n})",
            "  fold colours    : common/plot_style.py FOLD_COLORS"
            ", none of the candidate colours (#F1A226, #2066A8, "
            "#8B5E3C, #8C2F3A, #555555), the CV blue (#2066A8) or the teal of D_test: "
            + ", ".join(f"fold {j + 1} {c} ({n})" for j, (c, n) in enumerate(zip(*fold_palette(cfg)))),
            "  highlight_fold j: fold j in its colour, the other four folds black; D_test is neither drawn nor "
            "opened by these layers"]


def plot_fits(observed: ObservedData, keys, slots: Slots, setup: ShowcaseSetup, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    ax.scatter(observed.distance, observed.pace, **D_POINT_KWARGS)
    handles, labels = draw_fits(ax, observed, keys, fit_grid(observed), slots)
    pace_axes(ax, setup)
    ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "pace", f"{stem(cfg)}_fits-{tags(slots, keys)}", cfg)


ASSESS_D_COLOR = "#C4C4C4"            # D in the assessment figure: light grey, behind everything
ASSESS_GAP_KWARGS = dict(color=TEST_POINT_KWARGS["facecolors"], lw=0.8, zorder=4)    # the error of a test point: teal


def plot_assess(observed: ObservedData, test_points: tuple, slots: Slots, layers: dict, setup: ShowcaseSetup,
                cfg: Config) -> list:
    """
    The assessment of k-NN(k_hat): D (light grey, if Config.assess_show_D), the k_hat fit refitted on all of D, D_test
    (teal dots) and a thin vertical teal segment from each test point to the fit (its error). test_points =
    (distance_test, pace_test) from the ONE opening of the assessment: this figure opens nothing.
    """
    distance_test, pace_test = test_points
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels, parts = [], [], []
    if cfg.assess_show_D:
        ax.scatter(observed.distance, observed.pace, **{**D_POINT_KWARGS, "color": ASSESS_D_COLOR, "zorder": 2})
        handles.append(Line2D([], [], marker="o", ls="", color=ASSESS_D_COLOR, mec="white", mew=0.6, ms=5.5))
        labels.append(r"$\mathcal{D}$")
    if layers.get("show_fit"):
        fit_handles, fit_labels = draw_fits(ax, observed, ("knn_hat",), fit_grid(observed), slots)
        handles += fit_handles
        labels += fit_labels
        parts.append("fit")
    if layers.get("show_test"):
        ax.scatter(distance_test, pace_test, **{**TEST_POINT_KWARGS, "zorder": 6})
        handles.append(Line2D([], [], marker="o", ls="", color=TEST_POINT_KWARGS["facecolors"], mec="white", mew=0.6,
                              ms=5.5))
        labels.append(r"$\mathcal{D}_\mathrm{test}$")
        parts.append("test")
    if layers.get("show_gaps"):
        if not layers.get("show_fit"):
            raise ValueError("show_gaps needs show_fit (the segment ends on the fit).")
        fitted = predict_candidates((slots.spec("knn_hat"),), observed.distance, observed.pace, distance_test)[0]
        ax.vlines(distance_test, np.minimum(pace_test, fitted), np.maximum(pace_test, fitted), **ASSESS_GAP_KWARGS)
        handles.append(Line2D([], [], **ASSESS_GAP_KWARGS))
        labels.append("error")
        parts.append("gaps")
    pace_axes(ax, setup)
    ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "pace", f"{stem(cfg)}_assess-" + "-".join(parts), cfg)


def curve_columns(grid: GridScores, cfg: Config) -> list:
    """Positions in the grid of the k shown on the curve figures: the selection grid up to curve_k_max."""
    return shared_curve_columns(grid, cfg.curve_k_max)


def curve_name(layers: dict, cfg: Config) -> str:
    return shared_curve_name(layers, cfg.one_se_style)


def plot_curve(grid: GridScores, layers: dict, setup: ShowcaseSetup, cfg: Config) -> list:
    """The Quest (showcase.draw_quest_curve, shared with the oracle's reveal figures) with its legend, saved."""
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels, on_axis, _ = draw_quest_curve(ax, grid, layers, cfg.curve_k_max, cfg.curve_y_limits, cfg.fit_ks,
                                                   cfg.one_se_style)
    if handles:
        # One narrow column in the free lower-left corner (below the training curve, left of x = 0.07); 8 pt, as the
        # tick labels, so that it stays small.
        ax.legend(handles, labels, loc="lower left",
                  **{**LEGEND_KWARGS, "fontsize": 8, "handlelength": 1.4, "labelspacing": 0.25, "borderpad": 0.3})
    name = f"{stem(cfg)}_{curve_name(layers, cfg)}"
    AXIS_POINTS.append(check_on_axis(name, on_axis, ax))
    return save(fig, "curve", name, cfg)


def curve_lines(grid: GridScores, cfg: Config) -> list:
    """Report section of the curve figures: training error and CV per k shown, and the check of the y limits."""
    cols = curve_columns(grid, cfg)
    top = max(max(grid.train[1 + j], grid.cv_mean[1 + j] + grid.cv_se[1 + j]) for j in cols)
    top = max(top, grid.train[0], grid.cv_mean[0], grid.cv_mean[-1])
    fold_top = float(grid.fold_mse[:, [0] + [1 + j for j in cols]].max())          # the folds (show_folds)
    top = max(top, fold_top)
    inside = bool(cfg.curve_y_limits[0] <= 0.0 and top <= cfg.curve_y_limits[1])
    bound = grid.cv_mean[1 + grid.k_hat_index] + grid.cv_se[1 + grid.k_hat_index]
    within = [k for j, k in enumerate(grid.grid) if grid.cv_mean[1 + j] <= bound]       # the whole grid, k-NN only
    rule_ok = bool(within and grid.k_one_se == max(within) and grid.k_hat in within)
    lines = [f"--- the Quest: training error and CV against 1/k (figure curve) ---",
             f"  k shown : the selection grid up to {cfg.curve_k_max}: {[grid.grid[j] for j in cols]}; k_hat = "
             f"{grid.k_hat} (star at 1/{grid.k_hat}, CV {grid.cv_mean[1 + grid.k_hat_index]:.4f}); one-SE bound = "
             f"minimum CV + its SE = {bound:.4f}",
             f"  marks   : filled dots at k = {list(cfg.fit_ks)} on the training curve and the CV curve "
             "(dark grey, brown, oxblood: the colours of the fits figure)",
             f"  y limits {cfg.curve_y_limits}; max(training, CV + SE, the line's points) = {top:.4f}: "
             f"{'inside' if inside else 'OUTSIDE (change curve_y_limits)'}; per-fold maximum {fold_top:.4f}",
             f"  on the y axis: OLS x training {grid.train[0]:.4f}, CV {grid.cv_mean[0]:.4f}; OLS log x CV "
             f"{grid.cv_mean[-1]:.4f}"]
    lines += [f"  one-SE rule : k_hat = {grid.k_hat} (minimum CV {grid.cv_mean[1 + grid.k_hat_index]:.4f}, SE "
              f"{grid.cv_se[1 + grid.k_hat_index]:.4f}); threshold = minimum + its SE = {bound:.4f}",
              f"                k within one SE (CV <= threshold), whole grid: {within} (from k = {min(within)} to k = "
              f"{max(within)}); shown on the figure: {[k for k in within if k <= cfg.curve_k_max]}",
              f"                one-SE choice (the largest of them, the simplest): k = {grid.k_one_se} (CV "
              f"{grid.cv_mean[1 + list(grid.grid).index(grid.k_one_se)]:.4f}); consistent with the largest k within one "
              f"SE and with k_hat inside: {'PASS' if rule_ok else 'FAIL'}"]
    # OLS on log x against the minimum of the k-NN curve and the one-SE band (slide "Model selection, take two").
    low = grid.cv_mean[1 + grid.k_hat_index]
    log_cv, se_hat = grid.cv_mean[-1], grid.cv_se[1 + grid.k_hat_index]
    lines += [f"  OLS on log x: CV {log_cv:.4f} against the minimum of the k-NN curve {low:.4f} (k_hat = {grid.k_hat}): "
              f"{'below' if log_cv < low else 'not below'} it by {low - log_cv:.4f}; one-SE band [{low:.4f}, "
              f"{bound:.4f}]: {'inside' if low <= log_cv <= bound else 'NOT inside'} the band ("
              f"{'below its lower edge' if log_cv < low else 'above its upper edge' if log_cv > bound else 'between its edges'}"
              f"); within one SE ({se_hat:.4f}) of the minimum: {'yes' if abs(log_cv - low) <= se_hat else 'no'}"]
    # The k each fold would choose alone (the minimum of its own validation MSE over the whole k grid; ties: the
    # smaller k), against k_hat from the mean over the folds: how much the choice depends on the folds.
    fold_khat = [grid.grid[int(np.argmin(grid.fold_mse[j, grid.knn_columns]))] for j in range(grid.fold_mse.shape[0])]
    lines.append("  per-fold k_hat (the minimum of each fold alone, over the k grid): "
                 + ", ".join(f"D_{j + 1}: k = {k}" for j, k in enumerate(fold_khat)) + f"; the mean over the folds: "
                 f"k_hat = {grid.k_hat}")
    return lines, inside


def scoreboard_name(layers: dict, assess, slots: Slots, cfg: Config) -> str:
    parts = [name for name, key in (("train", "show_train"), ("cv", "show_cv"), ("logd", "show_log_d"),
                                    ("winner", "show_winner")) if layers.get(key)]
    if layers.get("show_test"):
        parts.append("test_" + "_".join(slots.tag(key) for key in assess))
    return f"{stem(cfg)}_scores-" + "-".join(parts)


def plot_scoreboard(scores, slots: Slots, test_sq: dict, layers: dict, setup: ShowcaseSetup, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels, shown = draw_scoreboard(ax, scores, slots, layers, test_sq, setup.score_limits)
    if layers.get("show_test") and "ols_log_distance" in test_sq and "ols_log_distance" in shown:
        # the second assessment is the rerun: a two-line note under its slot (text: gone in the minimal version)
        ax.text(slots.keys.index("ols_log_distance"), 0.004, "protocol rerun with\n$\\log x$ in the candidate list",
                ha="center", va="bottom", fontsize=8)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    if handles:
        ax.legend(handles, labels, loc="upper right", **LEGEND_KWARGS)
    return save(fig, "scores", scoreboard_name(layers, cfg.assess, slots, cfg), cfg)


def plot_folds(scores, slots: Slots, n_shown: int, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    keys = slots.keys[:n_shown]
    x = np.arange(n_shown)
    for j in range(scores.fold_mse.shape[0]):
        ax.plot(x, scores.fold_mse[j, :n_shown], **FOLD_LINE_KWARGS)
    for i, key in enumerate(keys):
        ax.plot(i, scores.cv_mean[i], marker="o", ms=9, ls="", color=slots.style(key)["color"], zorder=5)
    handles = [Line2D([], [], **FOLD_LINE_KWARGS), Line2D([], [], marker="o", ms=8, ls="", color="black")]
    labels = ["one fold", "CV (mean of the folds)"]
    candidate_axis(ax, slots, keys, cfg.folds_y_limits, "validation MSE")
    ax.yaxis.set_major_locator(MultipleLocator(0.04))
    ax.legend(handles, labels, loc="upper right", **LEGEND_KWARGS)
    return save(fig, "folds", f"{stem(cfg)}_folds-{tags(slots, keys)}", cfg)


def share_bars(ax, shares: dict, keys, slots: Slots) -> None:
    """Bars of shares in the candidate slots; OLS on log x hatched (it shares the line's orange)."""
    for key in keys:
        i, color = slots.keys.index(key), slots.style(key)["color"]
        dashed = slots.style(key)["ls"] == "--"
        ax.bar(i, shares[key], width=BAR_WIDTH, color="white" if dashed else color, edgecolor=color,
               hatch="///" if dashed else None, lw=1.6, zorder=3)
        ax.text(i, shares[key] + 0.02, f"{100 * shares[key]:.0f}%", ha="center", va="bottom", fontsize=12)


def plot_refolds(refold_cv: np.ndarray, slots: Slots, n_shown: int, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    slots = slots.generic()                  # k_hat is chosen again on every assignment
    keys = slots.keys[:n_shown]
    wins = np.argmin(refold_cv[:, :n_shown], axis=1)
    share_bars(ax, {key: float(np.mean(wins == i)) for i, key in enumerate(keys)}, keys, slots)
    candidate_axis(ax, slots, keys, (0.0, 1.15), "share chosen")
    ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    return save(fig, "refolds", f"{stem(cfg)}_refolds-{tags(slots, keys)}", cfg)


def subset_axis(ax, cfg: Config) -> None:
    ax.set_xscale("log")
    ax.set_xlim(0.85 * min(cfg.subset_sizes), 1.15 * max(cfg.subset_sizes))
    ax.xaxis.set_major_locator(FixedLocator(cfg.subset_sizes))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"subset size $m$ (runners of $\mathcal{D}$)")


def subset_keys(slots: Slots, cfg: Config) -> tuple:
    return slots.keys if cfg.include_log_d else slots.keys[:slots.n_base]


def plot_subset_wins(subset_cv: dict, slots: Slots, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    slots = slots.generic()                  # k_hat is chosen again on every subset
    keys = subset_keys(slots, cfg)
    sizes = list(subset_cv)
    handles, labels = [], []
    for i, key in enumerate(keys):
        share = [float(np.mean(np.argmin(subset_cv[m][:, :len(keys)], axis=1) == i)) for m in sizes]
        style = dict(**LINE_KWARGS, **slots.style(key))
        ax.plot(sizes, share, **style)
        handles.append(Line2D([], [], **style))
        labels.append(slots.label(key))
    subset_axis(ax, cfg)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    ax.set_ylabel("share of subsets won")
    ax.legend(handles, labels, loc="center right", **LEGEND_KWARGS)
    suffix = "-with_olslogd" if cfg.include_log_d else ""
    return save(fig, "subsets_wins", f"{stem(cfg)}_subsets_wins{suffix}", cfg)


def plot_subset_cv(subset_cv: dict, slots: Slots, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    slots = slots.generic()                  # k_hat is chosen again on every subset
    keys = subset_keys(slots, cfg)
    sizes = np.array(list(subset_cv), dtype=float)
    handles, labels, tops = [], [], []
    for i, key in enumerate(keys):
        stats = np.array([mean_and_se(subset_cv[int(m)][:, i]) for m in sizes])
        style = dict(**LINE_KWARGS, **slots.style(key))
        ax.fill_between(sizes, stats[:, 0] - stats[:, 1], stats[:, 0] + stats[:, 1], color=style["color"],
                        alpha=BAND_ALPHA, lw=0, zorder=2)
        ax.plot(sizes, stats[:, 0], **style)
        handles.append(Line2D([], [], **style))
        labels.append(slots.label(key))
        tops.append(float((stats[:, 0] + stats[:, 1]).max()))
    subset_axis(ax, cfg)
    ax.set_ylim(*(cfg.subsets_cv_y_limits or (0.0, 1.1 * max(tops))))
    ax.yaxis.set_major_locator(MultipleLocator(0.04))
    ax.set_ylabel(r"5-fold CV (mean $\pm$ SE)")
    ax.legend(handles, labels, loc="upper right", **LEGEND_KWARGS)
    suffix = "-with_olslogd" if cfg.include_log_d else ""
    return save(fig, "subsets_cv", f"{stem(cfg)}_subsets_cv{suffix}", cfg)


def plot_residuals(observed: ObservedData, residuals: dict, bins: dict, layers: dict, slots: Slots,
                   setup: ShowcaseSetup, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    ax.axhline(0.0, color="black", lw=1.0, zorder=2)
    ax.scatter(observed.distance, residuals["ols_distance"], **RESIDUAL_POINT_KWARGS)
    handles = [Line2D([], [], marker="o", ls="", color="black", ms=4)]
    labels = [r"residual of OLS, $x$"]
    parts = ["olsd"]
    if layers.get("show_binned"):
        style = dict(**BINNED_KWARGS, **slots.style("ols_distance"))
        ax.plot(bins["ols_distance"].d_mean, bins["ols_distance"].residual_mean, **style)
        handles.append(Line2D([], [], **style))
        labels.append(r"binned mean, OLS, $x$")
        parts.append("binned")
    if layers.get("show_log_d"):
        style = dict(**{**BINNED_KWARGS, "mfc": "white"}, **slots.style("ols_log_distance"))
        ax.plot(bins["ols_log_distance"].d_mean, bins["ols_log_distance"].residual_mean, **style)
        handles.append(Line2D([], [], **style))
        labels.append(r"binned mean, OLS, $\log x$")
        parts.append("olslogd")
    ax.set_xlim(*setup.distance_limits)
    ax.set_ylim(*cfg.residual_limits)
    ax.yaxis.set_major_locator(MultipleLocator(0.4))
    ax.set_xlabel("distance (km)")
    ax.set_ylabel("residual (min/km)", labelpad=2)      # tick labels with a minus sign: 2 pt instead of 4
    ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "residuals", f"{stem(cfg)}_residuals-" + "-".join(parts), cfg)


LOGX_TICKS = (1, 2, 5, 10, 20, 40)       # km


def logx_axis(ax, cfg: Config) -> None:
    """x axis = distance on a log scale: fixed limits (Config.logx_x_limits), ticks at LOGX_TICKS, plain numbers."""
    ax.set_xscale("log")
    ax.set_xlim(*cfg.logx_x_limits)
    ax.xaxis.set_major_locator(FixedLocator(list(LOGX_TICKS)))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("distance (km), log scale")


def logx_fit_name(layers: dict) -> str:
    parts = [name for name, key in (("points", "show_points"), ("logx", "show_logx_fit"), ("line", "show_line_fit"))
             if layers.get(key)]
    return "_logx_fit-" + "-".join(parts)


def plot_logx_fit(observed: ObservedData, layers: dict, slots: Slots, setup: ShowcaseSetup, cfg: Config) -> list:
    """Pace against x on the log axis: D (black dots), OLS on log x (a straight line here, dashed orange), OLS on x (solid orange)."""
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels = [], []
    if layers.get("show_points"):
        ax.scatter(observed.distance, observed.pace, **D_POINT_KWARGS)
    keys = [key for key, layer in (("ols_log_distance", "show_logx_fit"), ("ols_distance", "show_line_fit"))
            if layers.get(layer)]
    if keys:
        grid = np.geomspace(observed.distance.min(), observed.distance.max(), 2000)   # even on the log axis
        handles, labels = draw_fits(ax, observed, keys, grid, slots)
        labels = [r"OLS, $\log x$" if key == "ols_log_distance" else r"OLS, $x$" for key in keys]
    pace_axes(ax, setup)
    logx_axis(ax, cfg)
    if handles:
        ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "logx_fit", f"{stem(cfg)}{logx_fit_name(layers)}", cfg)


def logx_residuals_name(layers: dict) -> str:
    parts = ["resid"] + [name for name, key in (("binned", "show_binned"), ("line", "show_line_residuals"))
                         if layers.get(key)]
    return "_logx_residuals-" + "-".join(parts)


def plot_logx_residuals(observed: ObservedData, residuals: dict, bins: dict, layers: dict, slots: Slots,
                        cfg: Config) -> list:
    """
    Residuals of the log x fit against x on the log axis (same y limits as the residuals figure), the zero line;
    show_binned: the mean residual in the quantile bins (thick line with dots); show_line_residuals: the line's
    residuals (orange dots) and binned means (solid orange), for contrast.
    """
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    ax.axhline(0.0, color="black", lw=1.0, zorder=2)
    handles, labels = [], []
    if layers.get("show_line_residuals"):
        orange = slots.style("ols_distance")["color"]
        ax.scatter(observed.distance, residuals["ols_distance"], **{**RESIDUAL_POINT_KWARGS, "color": orange,
                                                                    "zorder": RESIDUAL_POINT_KWARGS["zorder"] - 1})
        handles.append(Line2D([], [], marker="o", ls="", color=orange, ms=4))
        labels.append(r"residual of OLS, $x$")
        if layers.get("show_binned"):
            style = dict(**BINNED_KWARGS, **slots.style("ols_distance"))
            ax.plot(bins["ols_distance"].d_mean, bins["ols_distance"].residual_mean, **style)
            handles.append(Line2D([], [], **style))
            labels.append(r"binned mean, OLS, $x$")
    ax.scatter(observed.distance, residuals["ols_log_distance"], **RESIDUAL_POINT_KWARGS)
    handles.append(Line2D([], [], marker="o", ls="", color="black", ms=4))
    labels.append(r"residual of OLS, $\log x$")
    if layers.get("show_binned"):
        style = dict(**{**BINNED_KWARGS, "mfc": "white"}, **slots.style("ols_log_distance"))
        ax.plot(bins["ols_log_distance"].d_mean, bins["ols_log_distance"].residual_mean, **style)
        handles.append(Line2D([], [], **style))
        labels.append(r"binned mean, OLS, $\log x$")
    logx_axis(ax, cfg)
    ax.set_ylim(*cfg.residual_limits)
    ax.yaxis.set_major_locator(MultipleLocator(0.4))
    ax.set_ylabel("residual (min/km)", labelpad=2)
    ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "logx_residuals", f"{stem(cfg)}{logx_residuals_name(layers)}", cfg)


def logx_lines(coefficients: dict, bins: dict, cfg: Config) -> list:
    """Report section of the logx figures: the coefficients of both fits and the binned mean residuals."""
    (a0, a1), (b0, b1) = coefficients["ols_distance"], coefficients["ols_log_distance"]
    lines = ["--- OLS on log x against the line, on a log x axis (figures logx_fit, logx_residuals) ---",
             f"  x axis: distance on a log scale, limits {cfg.logx_x_limits} km, ticks {list(LOGX_TICKS)}; residual y "
             f"limits {cfg.residual_limits} as in the residuals figure",
             f"  OLS on x    : pace = {a0:.4f} + {a1:.5f} x   (min/km; x in km)",
             f"  OLS on log x: pace = {b0:.4f} + {b1:.4f} log x   (min/km; log = natural logarithm; a straight line "
             "on the log axis)"]
    for key, name in (("ols_log_distance", "OLS on log x"), ("ols_distance", "OLS on x")):
        table = bins[key]
        lines += [f"  binned mean residuals of {name} ({cfg.n_residual_bins} quantile bins of x, equal counts up to one):",
                  f"  {'bin':>5}{'n':>5}{'x min':>8}{'x max':>8}{'x mean':>8}{'mean residual':>15}{'SE':>8}"]
        lines += [f"  {int(r.bin):>5}{int(r.n):>5}{r.d_min:>8.2f}{r.d_max:>8.2f}{r.d_mean:>8.2f}"
                  f"{r.residual_mean:>+15.4f}{r.residual_se:>8.4f}" for r in table.itertuples()]
        lines.append(f"  largest |binned mean| of {name}: {float(np.abs(table.residual_mean).max()):.4f} min/km")
    return lines


AXIS_POINTS = []                     # one check result per curve PDF (reset in main())


def axis_point_lines() -> tuple:
    """(lines, ok): report section on the x position of the line's points in every curve PDF."""
    if not AXIS_POINTS:
        return [], True
    ok = all(not r["problems"] for r in AXIS_POINTS)
    lines = ["--- the line's points on the y axis (curve figures) ---",
             f"  x = the left x limit ({AXIS_POINTS[0]['left']:.4g}) exactly, no offset, clip_on False, above the left "
             "spine (zorder > 2.5), data transform only; same marker sizes as the k-NN marks (circle 9 pt, diamond 8 pt), the CV diamond "
             "above the training circle, both on the same vertical line"]
    for r in AXIS_POINTS:
        lines.append(f"  {r['name']}: {r['n']} artist(s) on the axis: {'PASS' if not r['problems'] else 'FAIL ' + str(r['problems'])}")
    lines.append(f"  verdict: {'PASS' if ok else 'FAIL'}")
    return lines, ok


OVERLAY = OverlayCheck()             # axes of every saved figure, by family (reset in main())


def save(fig, family: str, name: str, cfg) -> list:
    """Record the axes for the overlay check, then save_pdf (minimal option); returns the clipping warnings."""
    OVERLAY.record(family, name, fig)
    return save_pdf(fig, cfg.out_dir, name, minimal=cfg.minimal, keep_tick_labels=cfg.keep_tick_labels)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
WORDS = {2: "two", 3: "three", 4: "four"}


def khat_line(values: np.ndarray) -> str:
    """k_hat over repeated runs: median, 10-90 % range and the counts of every k chosen."""
    low, median, high = np.percentile(values, [10, 50, 90])
    counts = ", ".join(f"k = {k}: {int(np.sum(values == k))}" for k in sorted(set(values.tolist())))
    return f"median {median:g}, 10-90 %: {low:g} to {high:g}; chosen: {counts}"


def score_table_lines(scores, slots: Slots, n_shown: int) -> list:
    keys = slots.keys[:n_shown]
    K = scores.fold_mse.shape[0]
    order = np.argsort(scores.cv_mean[:n_shown], kind="stable")
    folds = ", ".join(f"D_{j + 1}" for j in range(K))
    lines = [f"  {'candidate':<18}{'train':>9}{'CV':>9}{'SE':>9}   per fold ({folds})"]
    for i in order:
        lines.append(f"  {slots.name(keys[i]):<18}{scores.train[i]:>9.4f}"
                     f"{scores.cv_mean[i]:>9.4f}{scores.cv_se[i]:>9.4f}   "
                     + ", ".join(f"{v:.4f}" for v in scores.fold_mse[:, i]))
    return lines


def paired_lines(scores, slots: Slots, n_shown: int) -> list:
    keys = slots.keys[:n_shown]
    w = winner(scores.cv_mean, n_shown)
    first = np.argmin(scores.fold_mse[:, :n_shown], axis=1)
    lines = [f"  winner {slots.name(keys[w])}: ranked first in {int(np.sum(first == w))} of "
             f"{len(first)} folds (fold winners: {', '.join(slots.tag(keys[i]) for i in first)})"]
    for i, key in enumerate(keys):
        if i == w:
            continue
        diff, se = paired_difference_se(scores.fold_mse, i, w)
        lines.append(f"  {slots.name(key):<18} - winner: {diff:+.4f} (paired SE {se:.4f}, "
                     f"{diff / se if se > 0 else float('inf'):.1f} SE; own SEs {scores.cv_se[i]:.4f} and "
                     f"{scores.cv_se[w]:.4f}); folds where it beats the winner: "
                     f"{int(np.sum(scores.fold_mse[:, i] < scores.fold_mse[:, w]))}")
    return lines


def refold_lines(refold_cv: np.ndarray, refold_khat, scores, slots: Slots, cfg: Config) -> list:
    lines = [f"  S = {cfg.n_refolds} new 5-fold assignments of the same D; share choosing each candidate:"]
    for n_shown in (slots.n_base, slots.n_slots):
        wins = np.argmin(refold_cv[:, :n_shown], axis=1)
        lines.append(f"    among {n_shown}: " + ", ".join(f"{slots.tag(key)} {np.mean(wins == i):.1%}"
                                                  for i, key in enumerate(slots.keys[:n_shown])))
    if refold_khat is not None:
        lines.append(f"  k_hat on each assignment (the minimum CV over the grid): " + khat_line(refold_khat)
                     + f" (the main folds: k_hat = {slots.k_hat})")
    lines.append(f"  CV mean of each candidate over the assignments: mean, sd (the spread due to the folds alone), "
                 f"min-max, and the main folds' value:")
    for i, key in enumerate(slots.keys):
        v = refold_cv[:, i]
        lines.append(f"    {slots.tag(key):<8} {v.mean():.4f}  sd {v.std(ddof=1):.4f}  {v.min():.4f}-{v.max():.4f}"
                     f"  (main folds {scores.cv_mean[i]:.4f})")
    return lines


def subset_lines(subset_cv: dict, subset_khat: dict, slots: Slots, setup: ShowcaseSetup, cfg: Config) -> list:
    n_base, n_slots = slots.n_base, slots.n_slots
    tag_list = [slots.tag(key) for key in slots.keys]
    wins_base = f"wins among {n_base} ({', '.join(tag_list[:n_base])})"
    wins_all = f"wins among {n_slots} (+ {tag_list[-1]})"
    lines = [f"  S = {cfg.n_subsets} subsets of D per size m (without replacement), 5-fold CV on each (a fresh fold "
             f"assignment per subset); m = n = {setup.n} is D itself with the {cfg.n_refolds} refolds instead",
             f"  {'m':>5}  {wins_base:<34}{wins_all:<38}"
             f"mean CV over subsets (SE): {', '.join(tag_list)}"]
    for m, cv in subset_cv.items():
        w3 = np.argmin(cv[:, :n_base], axis=1)
        w4 = np.argmin(cv, axis=1)
        s3 = " ".join(f"{np.mean(w3 == i):>5.0%}" for i in range(n_base))
        s4 = " ".join(f"{np.mean(w4 == i):>5.0%}" for i in range(n_slots))
        means = ", ".join("{:.4f} ({:.4f})".format(*mean_and_se(cv[:, i])) for i in range(n_slots))
        lines.append(f"  {m:>5}  {s3:<34}{s4:<38}{means}")
    # The candidate winning the most subsets among the base slots at each m, and the smallest m from which the
    # k-NN candidate (k = 5, or k_hat) is it at every larger size too.
    target = 2 if cfg.candidates == "three" else 1
    leaders = {m: int(np.argmax(np.bincount(np.argmin(cv[:, :n_base], axis=1), minlength=n_base)))
               for m, cv in subset_cv.items()}
    sizes = list(leaders)
    first = next((m for i, m in enumerate(sizes) if all(leaders[s] == target for s in sizes[i:])), None)
    leader = ", ".join(f"m = {m}: {slots.name(slots.keys[i])}" for m, i in leaders.items())
    what = "k = 5" if cfg.candidates == "three" else "k-NN(k_hat)"
    lines.append(f"  most subsets won among the {WORDS[n_base]}: {leader}")
    lines.append(f"  {what} wins the most subsets from m = {first} on" if first
                 else f"  {what} does not win the most subsets at the largest sizes")
    if cfg.candidates == "grid":
        lines.append("  k_hat on each subset (the minimum CV over the k grid of that size, k up to the smallest "
                     "training fold m - ceil(m / 5)):")
        for m in subset_cv:
            lines.append(f"    m = {m:>3}: grid up to k = {showcase_k_grid(m, setup.n_folds)[-1]:>3}; "
                         + khat_line(subset_khat[m]))
    return lines


def grid_lines(grid: GridScores, setup: ShowcaseSetup) -> list:
    """Step 3 of the grid mode: training error and CV of every k of the grid, k_hat and the one-SE choice."""
    best = grid.cv_mean[1 + grid.k_hat_index]
    bound = best + grid.cv_se[1 + grid.k_hat_index]
    lines = [f"  k grid: {list(grid.grid)}: K_CANDIDATES with k <= {setup.n - math.ceil(setup.n / setup.n_folds)}, "
             f"the smallest training fold of {setup.n_folds}-fold CV on n = {setup.n} "
             f"(SelectionSetup.k_grid); plotted against the flexibility 1/k on a log axis",
             f"  {'k':>5}{'1/k':>8}{'train':>9}{'CV':>9}{'SE':>9}"]
    for j, k in enumerate(grid.grid):
        mark = ("   <- k_hat (minimum CV)" if k == grid.k_hat else "") + (
            "   <- one-SE choice" if k == grid.k_one_se else "")
        lines.append(f"  {k:>5}{1 / k:>8.3f}{grid.train[1 + j]:>9.4f}{grid.cv_mean[1 + j]:>9.4f}"
                     f"{grid.cv_se[1 + j]:>9.4f}{mark}")
    lines += [f"  k_hat = {grid.k_hat} (CV {best:.4f}, SE {grid.cv_se[1 + grid.k_hat_index]:.4f}); one-SE choice "
              f"(the largest k with CV <= {bound:.4f} = minimum + its SE, a larger k being simpler; k-NN only): "
              f"k = {grid.k_one_se}",
              "  the CV of k-NN(k_hat) is the minimum over the grid, so it is optimistic by selection; the test set "
              "alone is clean"]
    return lines


def grid_steps(grid: GridScores, slots: Slots, scores, refold_cv, refold_khat, subset_cv, subset_khat,
               setup: ShowcaseSetup, cfg: Config) -> list:
    """Steps 2 to 5 of the grid mode."""
    k1 = 1 + grid.grid.index(1)
    return [
        "--- step 2: training error (each candidate fitted on all of D, MSE on D) ---",
        "  " + ", ".join(f"k = {k}: {grid.train[1 + j]:.4f}" for j, k in enumerate(grid.grid)) + f"; OLS x "
        f"{grid.train[0]:.4f}: by training error k = 1 is perfect ({grid.train[k1]:.4f}: each runner is its own "
        "nearest neighbour) and the error falls as the flexibility grows",
        "",
        "--- step 3: 5-fold CV of k-NN on the grid, the same folds as for the line ---",
        *grid_lines(grid, setup),
        f"  the two candidates (OLS x and k-NN(k_hat = {grid.k_hat})), sorted by CV:",
        *score_table_lines(scores, slots, 2),
        f"  winner among the two: {slots.name(slots.keys[winner(scores.cv_mean, 2)])}",
        "",
        "--- step 4: how sure are we? paired differences on the same folds (the two candidates) ---",
        *paired_lines(scores, slots, 2),
        *refold_lines(refold_cv, refold_khat, scores, slots, cfg),
        "",
        "--- step 5: would more data change the answer? subsets of D ---",
        *subset_lines(subset_cv, subset_khat, slots, setup, cfg),
    ]


def three_steps(scores, slots: Slots, refold_cv, subset_cv, setup: ShowcaseSetup, cfg: Config) -> list:
    """Steps 2 to 5 of the three mode (the Lecture 6 trio)."""
    return [
        "--- step 2: training error (each candidate fitted on all of D, MSE on D) ---",
        "  " + ", ".join(f"{slots.tag(k)} {scores.train[i]:.4f}" for i, k in enumerate(slots.keys[:3]))
        + ": by training error k = 1 is perfect (each runner is its own nearest neighbour)",
        "",
        "--- step 3: 5-fold CV of the three, sorted by CV ---",
        *score_table_lines(scores, slots, 3),
        f"  winner among the three: {slots.name(slots.keys[winner(scores.cv_mean, 3)])}",
        "",
        "--- step 4: how sure are we? paired differences on the same folds (three candidates) ---",
        *paired_lines(scores, slots, 3),
        *refold_lines(refold_cv, None, scores, slots, cfg),
        "",
        "--- step 5: would more data change the answer? subsets of D ---",
        *subset_lines(subset_cv, None, slots, setup, cfg),
    ]


def format_report(observed, scores, slots: Slots, grid, test_sq, refold_cv, refold_khat, subset_cv, subset_khat,
                  bins, coefficients, identity, view, seeds, typical, setup: ShowcaseSetup, cfg: Config,
                  warnings_: list, curve: list = ()) -> list:
    s = setup
    if grid is None:
        candidates_line = ("  candidates     : " + "; ".join(f"{slots.name(k)} [one-SE rank {SHOWCASE_RANKS[k]}]"
                                                             for k in slots.keys)
                           + " (k-NN has about n/k effective parameters, each OLS fit 2)")
        train_k1 = scores.train[1]
        cv_call = "one cross_validate call for all four; the three = its first three columns"
    else:
        candidates_line = (f"  candidates     : grid mode: OLS x; k-NN with k chosen by CV on the grid {list(grid.grid)} "
                           f"({len(grid.grid)} values: K_CANDIDATES with k <= "
                           f"{s.n - math.ceil(s.n / s.n_folds)}, the smallest training fold of {s.n_folds}-fold CV on "
                           f"n = {s.n}); k_hat = the k with the minimum CV (ties: the smaller k); the candidate chosen "
                           "= the argmin of the CV over OLS x and the whole grid, with one set of folds; OLS log x "
                           "joins in step 7 (k-NN has about n/k effective parameters, each OLS fit 2)")
        train_k1 = grid.train[1 + grid.grid.index(1)]
        cv_call = (f"one cross_validate call for OLS x, the {len(grid.grid)} k-NN and OLS log x; the slots = its "
                   "columns 0, k_hat and the last")
    lines = [
        "=== L8 showcase, Act 1: the protocol on one dataset, our view (after slide 18) ===",
        "  our view       : D and, at the logged places below, D_test; no true f, no oracle, no noise level",
        f"  data           : the distance-only runner model generated in memory (runner/src/showcase.py "
        "showcase_data); nothing written to runner/data/",
        f"  dataset        : {s.n_runners} runners, draw_dataset from default_rng([{s.random_seed}, {s.dataset_index}, "
        f"0]); D = the first n = {s.n}, D_test = the last n_test = round({s.test_fraction:g} x {s.n_runners}) = "
        f"{s.n_test}",
        f"  main folds     : K = {s.n_folds}, kfold_indices({s.n}, {s.n_folds}, default_rng([{s.random_seed}, "
        f"{s.dataset_index}, 1])), the same for every candidate; SE = sd over folds (ddof = 1) / sqrt(K)",
        candidates_line,
        f"  random_seed    : {s.random_seed}; ShowcaseSetup {s}",
        f"  figure         : PDF, {L6_FIGSIZE_CM[0]:g} x {L6_FIGSIZE_CM[1]:g} cm canvas, fixed margins {L6_MARGINS_CM}"
        f"{'; minimal (' + ('tick numbers only' if cfg.keep_tick_labels else 'no text') + ')' if cfg.minimal else ''}",
        "",
        "--- checks ---",
        f"  the {identity['n_ours']} runners = the slide 12 pool (L8_split_fraction.py, {identity['n_pool']} runners) "
        f"as a set: {'PASS' if identity['same_set'] else 'FAIL'}; in the same order (D = the pool's first {s.n}): "
        f"{identity['same_order']}",
        f"  training error of k = 1 is exactly 0: {'PASS' if train_k1 == 0.0 else 'FAIL'} "
        f"({train_k1!r})",
        f"  the main folds partition D: {'PASS' if partition_ok(showcase_folds(s), s.n) else 'FAIL'}; every "
        f"candidate uses them ({cv_call})",
        "  our view:",
        *view[1],
        "  new random streams (compared by generator state with the streams of the other L7 / L8 scripts):",
        *seeds[0],
        "",
        *([*curve, ""] if curve else []),
        *(three_steps(scores, slots, refold_cv, subset_cv, setup, cfg) if grid is None else
          grid_steps(grid, slots, scores, refold_cv, refold_khat, subset_cv, subset_khat, setup, cfg)),
        "",
        f"--- step 6: residuals of the line (OLS on x, fitted on all of D) in {cfg.n_residual_bins} quantile bins of "
        "distance ---",
        "  training residuals: legitimate for diagnosis, because the choice they suggest is judged by CV",
        f"  {'bin':>4}{'n':>4}{'distance (km)':>18}{'mean x':>8}{'OLS x':>16}{'OLS log x':>16}",
    ]
    for (_, a), (_, b) in zip(bins["ols_distance"].iterrows(), bins["ols_log_distance"].iterrows()):
        lines.append(f"  {int(a.bin):>4}{int(a.n):>4}{a.d_min:>9.1f} - {a.d_max:>5.1f}{a.d_mean:>8.1f}"
                     f"{a.residual_mean:>+9.3f} ({a.residual_se:.3f}){b.residual_mean:>+9.3f} ({b.residual_se:.3f})")
    signs = "".join("+" if v > 0 else "-" for v in bins["ols_distance"].residual_mean)
    lines += [f"  signs of the binned means of the line: {signs} (curved: a transformed feature such as log x "
              "is suggested)", "",
              f"--- step 7: OLS on log x joins, the same folds; {WORDS[slots.n_slots]} "
              "candidates sorted by CV ---",
              *score_table_lines(scores, slots, slots.n_slots),
              f"  winner among the {WORDS[slots.n_slots]}: {slots.name(slots.keys[winner(scores.cv_mean, slots.n_slots)])}",
              *paired_lines(scores, slots, slots.n_slots)]
    if grid is not None:
        i_log, i_knn = slots.keys.index("ols_log_distance"), slots.keys.index("knn_hat")
        diff, se = paired_difference_se(scores.fold_mse, i_log, i_knn)
        lines.append(f"  OLS log x - k-NN(k_hat = {slots.k_hat}), paired over the folds: {diff:+.4f} (paired SE "
                     f"{se:.4f}, {diff / se if se > 0 else float('inf'):.1f} SE); folds where log x is better: "
                     f"{int(np.sum(scores.fold_mse[:, i_log] < scores.fold_mse[:, i_knn]))} of "
                     f"{scores.fold_mse.shape[0]}")
    lines.append("")
    b0, b1 = coefficients["ols_log_distance"]
    a0, a1 = coefficients["ols_distance"]
    lines += ["--- OLS fits on all of D ---",
              f"  OLS on x    : pace = {a0:.4f} + {a1:.5f} x  (min/km; {60 * a1:.2f} s/km per km)",
              f"  OLS on log x: pace = {b0:.4f} + {b1:.4f} log x  (min/km): per doubling of the distance the pace "
              f"changes by b1 log 2 = {b1 * np.log(2):+.4f} min/km = {60 * b1 * np.log(2):+.1f} s/km",
              "", "--- step 8: assessment on D_test (each candidate fitted on all of D) ---"]
    for key, sq in test_sq.items():
        mean, se = mean_and_se(sq)
        lines.append(f"  {slots.name(key):<18} R_hat_test = {mean:.4f} (SE {se:.4f}, sd of the "
                     f"{len(sq)} squared errors / sqrt(n_test)); 95% interval {mean - 1.96 * se:.4f} to "
                     f"{mean + 1.96 * se:.4f}; its CV score {scores.cv_mean[slots.keys.index(key)]:.4f}")
        lines.append(f"  {'':<18} RMSE = sqrt(R_hat_test) = {math.sqrt(mean):.4f} min/km = {60 * math.sqrt(mean):.1f} s/km")
        if key == "ols_log_distance" and "knn_hat" in test_sq:
            lines.append(f"  {'':<18} ^ {RERUN_LABEL}")
    if "ols_log_distance" in test_sq and "knn_hat" in test_sq:
        lines.append(f"  NOTE: the second assessment is the {RERUN_LABEL}: in reality D_test is used twice, once to "
                     "assess k-NN(k_hat) and again after log x joined the candidates (a choice made after seeing "
                     "the residuals)")
    if len(test_sq) > 1:
        lines.append(f"  WARNING: {len(test_sq)} candidates assessed: D_test was used {len(test_sq)} times, so at "
                     "most one of these numbers is a clean assessment (slide 14: data that influences a choice is "
                     "not a test set)")
    lines += [f"  D_test displayed: {observed.test.n_displayed} (data figures)",
              f"  D_test used for assessment: {observed.test.n_opened}",
              "  D_test log (every opening of the sealed test set, in order):",
              *[f"    {i + 1}. {entry}" for i, entry in enumerate(observed.test.log)], ""]
    lines += typicality_lines(typical, slots, cfg)
    lines += ["", "--- overlay check: the PDFs of each family share the canvas, axes rectangle and limits ---",
              *OVERLAY.lines(show=("scores", "pace", "curve") if grid is not None else ("scores", "pace")),
              "", "  figure warnings: " + ("; ".join(warnings_) if warnings_ else "none")]
    return lines


def partition_ok(folds: list, n: int) -> bool:
    joined = np.concatenate(folds)
    return len(joined) == n and np.array_equal(np.sort(joined), np.arange(n))


def typicality_lines(rows: list, slots: Slots, cfg: Config) -> list:
    first = rows[0]
    grid_mode = cfg.candidates == "grid"
    tags_ = [slots.tag(key) for key in slots.keys]
    n_base, n_slots = slots.n_base, slots.n_slots
    target = "knn_hat" if grid_mode else "knn5"
    target_label = "k-NN(k_hat)" if grid_mode else "k = 5"
    header = (f"  {'dataset':>8}  {'CV ' + tags_[0]:>8}" + "".join(f"{t:>8}" for t in tags_[1:-1])
              + f"{tags_[-1]:>9}" + (f"{'k_hat':>7}" if grid_mode else "")
              + f"   winner of {n_base} / of {n_slots}")
    lines = [f"--- is dataset {first['dataset']} typical? the same analysis (our view) on the next "
             f"{cfg.n_typicality} datasets ---", header]
    for row in rows:
        lines.append(f"  {row['dataset']:>8}  " + "".join(f"{v:>8.4f}" for v in row["cv"][:-1])
                     + f"{row['cv'][-1]:>9.4f}" + (f"{row['k_hat']:>7}" if grid_mode else "")
                     + f"   {slots.tag(row['base'])} / {slots.tag(row['full'])}"
                     + ("   <- this one" if row is first else ""))
    others = rows[1:]
    share3 = np.mean([r["base"] == target for r in others])
    share4 = np.mean([r["full"] == "ols_log_distance" for r in others])
    flags = []
    if first["base"] != target:
        flags.append(f"the winner among the {WORDS[n_base]} is {first['base']}, not {target_label}")
    if first["full"] != "ols_log_distance":
        flags.append(f"the winner among the {WORDS[n_slots]} is {first['full']}, not OLS on log x")
    lines += [f"  next {len(others)} datasets: {target_label} wins among the {WORDS[n_base]} in {share3:.0%}, OLS on "
              f"log x among the {WORDS[n_slots]} in {share4:.0%}",
              "  verdict: " + ("ATYPICAL: " + "; ".join(flags) + " (no seed was searched)"
                               if flags else f"typical ({target_label} wins among the {WORDS[n_base]}, OLS on log x "
                               f"among the {WORDS[n_slots]}; no seed was searched)")]
    return lines


def candidate_table(scores, slots: Slots, grid, test_sq: dict, coefficients: dict) -> pd.DataFrame:
    """One row per candidate: the slots (three mode), or OLS x, every k of the grid and OLS log x (grid mode)."""
    if grid is None:
        names, source, row_of = list(slots.keys), scores, {key: key for key in slots.keys}
    else:
        names = [spec.key for spec in grid.specs]
        source, row_of = grid, {key: key for key in names}
        row_of["knn_hat"] = f"knn{grid.k_hat}"           # the slot "knn_hat" is the grid row of k_hat
    rows = []
    for i, key in enumerate(names):
        row = dict(candidate=key, train=source.train[i], cv_mean=source.cv_mean[i], cv_se=source.cv_se[i])
        row.update({f"fold_{j + 1}": source.fold_mse[j, i] for j in range(source.fold_mse.shape[0])})
        b = coefficients.get(key)
        row.update(intercept=b[0] if b is not None else np.nan, slope=b[1] if b is not None else np.nan)
        for test_key, sq in test_sq.items():
            if row_of[test_key] == key:
                row["test_mse"], row["test_se"] = mean_and_se(sq)
        if grid is not None:
            row["k_hat"] = key == f"knn{grid.k_hat}"
        rows.append(row)
    return pd.DataFrame(rows)


def main(cfg: Config = CONFIG) -> None:
    start = time.perf_counter()
    if cfg.candidates not in SHOWCASE_MODES:
        raise ValueError(f"candidates must be one of {SHOWCASE_MODES}, not {cfg.candidates!r}.")
    apply_style()
    apply_showcase_style()                # tick labels at 8 pt
    OVERLAY.families.clear()
    AXIS_POINTS.clear()
    plt.rcParams["figure.max_open_warning"] = 0       # about 20 figures stay open for plt.show()
    setup = cfg.showcase
    observed = showcase_data(setup)
    folds = showcase_folds(setup)
    slots, scores, grid = mode_scores(observed, folds, setup, cfg.candidates)
    train_k1 = scores.train[1] if grid is None else grid.train[1 + grid.grid.index(1)]
    if train_k1 != 0.0:
        raise RuntimeError(f"training error of k = 1 is {train_k1!r}, expected exactly 0 (ties in distance?).")
    view = our_view_check(observed)
    if not view[0]:
        raise RuntimeError("our-view check failed:\n" + "\n".join(view[1]))
    identity = pool_identity(setup)
    new_streams = {
        "dataset": [[setup.random_seed, setup.dataset_index, 0]],
        "main folds": [[setup.random_seed, setup.dataset_index, 1]],
        "refolds": [showcase_seed(setup.random_seed, setup.dataset_index, REFOLD_STREAM, s)
                    for s in range(cfg.n_refolds)],
        "subsets": [showcase_seed(setup.random_seed, setup.dataset_index, SUBSET_STREAM, m, s)
                    for m in cfg.subset_sizes if m != setup.n for s in range(cfg.n_subsets)],
    }
    seeds = seed_collisions(new_streams, setup.random_seed, shared={
        "dataset": f"the 200-runner pool of L8 slide 12 (seed {setup.random_seed}, dataset {setup.dataset_index})",
        "main folds": f"the fold stream of the 200-runner pool of L8 slide 12 (seed {setup.random_seed}, "
                      f"dataset {setup.dataset_index})"})
    refold_cv, refold_khat = refold_result = refolds(observed, setup, cfg)
    subset_cv, subset_khat = subsets(observed, refold_result, setup, cfg)
    ols_fits = dict(zip(("ols_distance", "ols_log_distance"),
                        predict_candidates((OLS_DISTANCE, OLS_LOG_DISTANCE), observed.distance, observed.pace,
                                           observed.distance)))
    residuals = {key: observed.pace - fit for key, fit in ols_fits.items()}
    bins = {key: binned_residuals(observed.distance, r, cfg.n_residual_bins) for key, r in residuals.items()}
    coefficients = ols_coefficients(observed)
    fit_sets = cfg.fit_sets if cfg.fit_sets is not None else FIT_SETS[cfg.candidates]
    fold_sets = cfg.fold_sets if cfg.fold_sets is not None else [slots.n_base, slots.n_slots]

    warnings_, plot = [], set(cfg.figures)
    unknown = plot - FIGURE_FAMILIES
    if unknown:
        raise ValueError(f"unknown figure families {sorted(unknown)}; use some of {sorted(FIGURE_FAMILIES)}.")
    curve, curve_ok = [], True
    if "curve" in plot and grid is not None:                   # the Quest: training error and CV against 1/k
        curve, curve_ok = curve_lines(grid, cfg)
        for layers in cfg.curve_layers:
            warnings_ += plot_curve(grid, layers, setup, cfg)
        axis_report, axis_ok = axis_point_lines()
        curve = [*curve, "", *axis_report]
        curve_ok = curve_ok and axis_ok
    if "data" in plot:                                         # the data figure: D_test drawn, nothing computed
        for layers in cfg.data_layers:
            warnings_ += plot_data(observed, layers, setup, cfg)
    if "fits" in plot:
        for keys in fit_sets:
            warnings_ += plot_fits(observed, keys, slots, setup, cfg)
    if "knn_hat" in cfg.assess and cfg.candidates != "grid":
        raise ValueError("assess = knn_hat needs candidates = 'grid' (k_hat is chosen on the grid).")
    # step 8: the one assessment, after every choice; the assessment figure draws these very test points
    test_sq, distance_test, pace_test = assess_with_test_set(observed, cfg.assess, slots)
    if "assess" in plot:
        if "knn_hat" not in cfg.assess:
            raise ValueError('the "assess" figures need "knn_hat" in Config.assess.')
        for layers in cfg.assess_layers:
            warnings_ += plot_assess(observed, (distance_test, pace_test), slots, layers, setup, cfg)
    if "scores" in plot:
        for layers in cfg.figure_set:
            warnings_ += plot_scoreboard(scores, slots, test_sq, layers, setup, cfg)
    if "folds" in plot:
        for n_shown in fold_sets:
            warnings_ += plot_folds(scores, slots, n_shown, cfg)
            warnings_ += plot_refolds(refold_cv, slots, n_shown, cfg)
    if "subsets" in plot:
        warnings_ += plot_subset_wins(subset_cv, slots, cfg) + plot_subset_cv(subset_cv, slots, cfg)
    if "residuals" in plot:
        for layers in cfg.residual_layers:
            warnings_ += plot_residuals(observed, residuals, bins, layers, slots, setup, cfg)
    logx_report = []
    if "logx" in plot:                                         # OLS on log x against the line, on a log x axis
        for layers in cfg.logx_fit_layers:
            warnings_ += plot_logx_fit(observed, layers, slots, setup, cfg)
        for layers in cfg.logx_residual_layers:
            warnings_ += plot_logx_residuals(observed, residuals, bins, layers, slots, cfg)
        logx_report = logx_lines(coefficients, bins, cfg)

    data_report = fold_lines(setup, cfg) if "data" in plot else []
    curve = [*curve, *([""] if curve and data_report else []), *data_report]     # report sections after the checks
    curve = [*curve, *([""] if curve and logx_report else []), *logx_report]
    typical = typicality(setup, cfg)
    table = candidate_table(scores, slots, grid, test_sq, coefficients)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.out_dir / f"{stem(cfg)}.csv", index=False, float_format="%.6g")
    text = "\n".join(format_report(observed, scores, slots, grid, test_sq, refold_cv, refold_khat, subset_cv,
                                   subset_khat, bins, coefficients, identity, view, seeds, typical, setup, cfg,
                                   warnings_, curve)) + "\n"
    print(text)
    (cfg.out_dir / f"{stem(cfg)}.txt").write_text(text)
    print(f"Saved table and report to {cfg.out_dir / stem(cfg)}.{{csv,txt}}")
    print(f"Runtime: {time.perf_counter() - start:.1f} s")
    if not seeds[1]:
        raise RuntimeError("a new random stream coincides with an existing one: see the report.")
    if observed.test.n_opened != 1:
        raise RuntimeError(f"D_test used for assessment {observed.test.n_opened} times, not once: see the report.")
    if not OVERLAY.ok():
        raise RuntimeError("the PDFs of a figure family do not share their axes: see the report.")
    if not curve_ok:
        raise RuntimeError("a curve leaves the y limits of the curve figures: see the report.")
    plt.show()


if __name__ == "__main__":
    main()
