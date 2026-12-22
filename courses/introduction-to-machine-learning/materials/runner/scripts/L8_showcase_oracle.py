"""
Lecture 8, slides 29-31, showcase Act 2: the reveal (quantities that
need the true f, which only the simulation knows).

Slide figures (the default figures and layer lists make exactly these;
minimal, tick numbers kept; results/, PDF, with the report and tables
L8_showcase_oracle.{txt,csv} and L8_showcase_oracle_replications.csv,
whose numbers are also on the drawn tables and dot-plot scale of slides
27-31 and 34):
    L8_reveal_data-all-truef-band_minimal.pdf     slide 29
    L8_reveal_fit-knnhat-truef-test_minimal.pdf   slides 30-31
The other families and layers (estimates, fits, curve, learning, k_hat,
optimism, those of the three-candidate protocol) are on no slide: add them to
Config.figures and the layer lists (commented out there).
The oracle's view of what L8_showcase.py (Act 1) did from our side: the line
against k-NN with k chosen by 5-fold CV on a grid (k_hat = 15 on our D),
k-NN(k_hat) refitted on D and assessed once on D_test (Config.assess =
["knn_hat"], as in L8_showcase.py). OLS on log x is not part of the main
story: it appears only at the very end, as a bridge (one number, report
only).

It uses the SAME dataset, folds and fitted candidates as L8_showcase.py
(runner/src/showcase.py: ShowcaseSetup, showcase_data, showcase_folds,
mode_scores, assess_on_test, draw_quest_curve; nothing is duplicated), and
adds what we could not see: the true f, the noise level sigma = 0.2 min/km
and the generalisation error of a fitted function,
    R(f_hat_D) = sigma^2 + mean (f_hat_D(x) - f(x))^2
over the oracle sample (n_oracle = 2000 distances from the model's own
distance distribution, default_rng([random_seed, 999999]); noise in
expectation, as in Lecture 7). The expected generalisation error (the
average of R(f_hat_D) over datasets D of size n) has no symbol: it is
written in words.

Which figures are made: Config.figures, the first block of the config,
lists the families to plot (delete a name to skip it; the report and the CSV
are always written). The reveal families (default):
    reveal_fit         the slide "how good were our estimates?": k-NN(k_hat
                       = 15) fitted on D and the true f (dotted), without
                       points, + D, + D_test; same canvas and axes as the
                       fits figures of L8_showcase.py (overlay checked;
                       Config.fit_layers);
    reveal_data        the 200 datapoints (all black, or D black and D_test
                       teal), the true f (black dotted) and the band f +- sigma
                       (light grey), on the canvas and axes of the L8_showcase
                       data figures (overlay checked); the report gives the
                       share of the datapoints inside f +- sigma and the mean
                       squared noise, for all 200, D and D_test
                       (Config.data_layers);
    reveal_fits        D (black dots), the line and k-NN(k_hat = 15) fitted
                       on D in their Act 1 styles, and the true f (black
                       dotted, fine grid); layers: fits only (overlays the
                       L8_showcase_fits PDFs, same canvas and axes; checked),
                       show_truth (Config.fits_layers);
    reveal_estimates   how good were our estimates? (for every key of
                       Config.estimates_keys: k-NN(k_hat), and OLS on log x,
                       the protocol rerun with log x, named
                       L8_reveal_estimates-olslogd-...) k-NN(k_hat = 15) fitted
                       on our D: training error, validation (5-fold CV +- SE),
                       test error (+- SE) and the truth R(f_hat_{D,k_hat}),
                       four points side by side (categorical x), the truth in
                       black, sigma^2 a dashed dark-red line ("irreducible
                       error"). Layers (one PDF per Config.estimates_layers
                       entry): none (overlays the Act 1 numbers: same canvas
                       and y axis as the scoreboard), show_truth,
                       show_noise;
    reveal_curve       the CV curve against the truth: the Act 1 curve figure
                       (the same code, canvas, axes, y limits and style, so
                       it overlays the L8_showcase_curve PDFs; checked) plus
                       show_R (R(f_hat_{D,k}) of every k of the grid, fitted
                       on our D, black), show_expected (the expected
                       generalisation error at n = 150 for every k, over the
                       R_bv = 500 datasets, black dashed), show_noise
                       (sigma^2) and the line's R and expected error as
                       points on the y axis;
    reveal_learning    what if we had more data? From the protocol
                       repetitions (pair: the line against k-NN(k_hat chosen
                       by CV on each repetition)): the expected generalisation
                       error against n (log axis, n = size of D) for both,
                       +- SE, sigma^2 dashed, in sigma^2 units (the axis says
                       so);
    reveal_khat        k_hat against n: median and 10-90 % band;
    reveal_optimism    the cost of choosing: against n, the mean of R(f_hat_D)
                       - CV score of the winner and of R(f_hat_D) - test error
                       of the winner (pair), +- SE, zero line.
Families of the three-candidate protocol (off by default; two family names
and three output stems end in "_legacy"): "scores", "fits", "cv_curve", "bv_curve",
"bias_variance" (they need nothing more), "wins", "learning_legacy" and
"optimism_legacy" (they need three_candidate_protocol = True, which also simulates
the three-, four- and triple-candidate protocols and writes their comparison
tables). Config.candidates = "three" (OLS on distance, k-NN with k = 1 and 5)
exists only for these families.

Report only (no figure): the numbers behind each figure (the four
estimates and (est - R) / sigma^2, the sample and sigma-implied test SE, the
mean squared noise of the test points against sigma^2; per k: CV, R and the
expected error, and which of R or the expected error the CV curve follows
more closely; both protocol tables; the optimism table); the bridge, one
number: R(f_hat_D) of OLS on log x fitted on our D, its CV and its expected
error at n = 150; the typicality of the test set, on the next
Config.n_typicality datasets, for k-NN(k_hat): test - R in sigma^2 units and
on how many of them the test error is further from R than ours.

Random streams (new ones end in the tag 8, see L8_showcase.py):
    dataset, main folds   as in L8_showcase.py: default_rng([seed,
                          dataset_index, 0]) and ([seed, dataset_index, 1]);
    oracle sample         default_rng([seed, 999999]) (as in Lecture 7);
    protocol, size n,     data default_rng([seed, 8, n, r, 0, 8]),
    repetition r          folds default_rng([seed, 8, n, r, 1, 8]): n
                          datapoints in D and n_test = round(n / 3) in D_test
                          (the same 75 / 25 split), draw_dataset;
    expected error r      the D of the protocol's repetition r at n = 150
    (R_bv = 500)          (data stream [seed, 8, 150, r, 0, 8]), for r <
                          R_bv: for r < R the datasets ARE the protocol's,
                          so the two agree exactly there (checked).
    typicality            the datasets dataset_index + 1 ... + n_typicality
                          of L8_showcase.py's typicality check.

Protocol per repetition (selection.run_protocol_khat): 5-fold CV on D of the
line and of k-NN for every k of the grid of that n, k_hat = the k with the
minimum CV, the winner of the pair (the line or k-NN(k_hat)) by minimum CV,
refitted on D; its test error on D_test and its R(f_hat_D); and R(f_hat_D)
of both. n in Config.n_values (12 ... 1000), R = 1000 repetitions for n <=
30, 200 for 50 <= n < 1000 and 100 from n = 1000. The streams do not depend
on R, so the first 200 repetitions of every n are the same whatever R.

Figures (12 x 8 cm, fixed margins in cm, common.plot_style L6 layout, tick
labels 8 pt; minimal = True: no text but the tick numbers, <name>_minimal.pdf,
as in L8_showcase.py). Names: L8_reveal_estimates-<layers>,
L8_reveal_curve-<layers>, L8_reveal_learning, L8_reveal_khat,
L8_reveal_optimism; those of the three-candidate protocol L8_reveal_scores-..., _fits_legacy-...,
_cv_curve-..., _bv_curve-..., _bias_variance-..., _wins-..., _learning_legacy,
_optimism_legacy-.... Errors in units of sigma^2 where the axis says so
(Config.units).

Output (results/): the PDFs, L8_showcase_oracle.csv (tables: the reveal, the
CV curve against the truth, the protocol per n, the bridge, the
typicality), L8_showcase_oracle_replications.csv (one row per repetition)
and L8_showcase_oracle.txt (settings, seeds, checks, the tables). The
runtime is printed on the console only.

Notation (L8 deck): D the data we fit and cross-validate on (n), D_test
held out (n_test); K = 5 folds, k neighbours; R(f_hat_D) the
generalisation error of the fitted function (never "MSE": MSE is the
empirical quantity), R_hat_test its estimate on D_test. Figure labels say x
and log x (code names keep d and log_distance).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator, ScalarFormatter

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.fitting import kfold_indices  # noqa: E402
from common.plot_style import (  # noqa: E402
    BIAS_VARIANCE_COLORS, L6_FIGSIZE_CM, L6_LEGEND_KWARGS, L6_MARGINS_CM, apply_style,
    new_figure_margins_cm, save_pdf, set_inv_k_axis,
)
from runner.src.analysis import RESULTS_DIR  # noqa: E402
from runner.src.generator import true_pace  # noqa: E402
from runner.src.selection import (  # noqa: E402
    DATA_STREAM, FOLD_STREAM, KNN_HAT, SHOWCASE_FOUR, SHOWCASE_KEYS, SHOWCASE_MODES, SHOWCASE_TAGS, SHOWCASE_THREE,
    SelectionSetup, Slots, draw_dataset, draw_oracle, grid_specs, make_slots, oracle_mse, oracle_rng,
    predict_candidates, run_protocol, run_protocol_khat, seed_collisions, showcase_k_grid,
)
from runner.src.showcase import (  # noqa: E402
    AXIS_ZORDER, CURVE_CV_COLOR, CURVE_FIT_KS, CURVE_K_MAX, CURVE_POINT_KWARGS, CURVE_Y_LIMITS, CV_MARKER, D_POINT_KWARGS, TEST_POINT_KWARGS,
    ERRORBAR_KWARGS, SCORE_YLABEL, TEST_MARKER, TRAIN_MARKER, GridScores, OverlayCheck, ShowcaseSetup,
    apply_showcase_style, assess_on_test, candidate_axis, check_on_axis, curve_columns, curve_name, cv_curve_axis,
    draw_cv_curve, draw_fits, draw_quest_curve, draw_scoreboard, fit_grid, mean_and_se, mode_scores, pace_axes,
    showcase_data, showcase_folds, showcase_rng, showcase_seed,
)


# The Act 1 layers of the reveal curve: the full-size slide of L8_showcase.py (its curve_layers, entry 4).
REVEAL_CURVE = dict(show_marks=True, show_cv=True, show_line_cv=True, show_regions=True)   # no training curve
ACT1_CURVE = dict(show_train=True, show_line_train=True, show_marks=True, show_cv=True, show_line_cv=True,
                  show_regions=True)


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # ==================================================================
    # WHAT TO PLOT (first block: edit this and the output format; the layer lists of each family are below)
    # ==================================================================
    # The figure families to make; delete a name to skip that family. The report and the CSV are always written.
    #   "reveal_fit"        k-NN(k_hat) fitted on D and the true f; + D; + D_test (fit_layers)
    #   "reveal_data"       the 200 datapoints, the true f and f +- sigma (data_layers)
    #   "reveal_fits"       D and the two fits (the Act 1 fits figure), + the true f (fits_layers)
    #   "reveal_estimates"  training / validation / test / truth, four points (estimates_layers)
    #   "reveal_curve"      the CV curve against the truth (curve_layers)
    #   "reveal_learning"   the expected error against n, the line against k-NN(k_hat)
    #   "reveal_khat"       k_hat against n (median and 10-90 % band)
    #   "reveal_optimism"   R - CV score and R - test error of the winner against n
    # Families of the three-candidate protocol (not made by default): "scores", "fits", "cv_curve",
    # "bv_curve", "bias_variance" and, with three_candidate_protocol = True, "wins", "learning_legacy", "optimism_legacy".
    # Default: the families on the slides. Also "reveal_fits", "reveal_estimates", "reveal_curve",
    # "reveal_learning", "reveal_khat", "reveal_optimism".
    figures: tuple = ("reveal_data", "reveal_fit")
    minimal: bool = True                # same layout, no text but the tick numbers; <name>_minimal.pdf (as in Act 1)
    keep_tick_labels: bool = True       # minimal only: keep the tick numbers and the categorical tick labels
    three_candidate_protocol: bool = False       # also simulate the three-, four- and triple-candidate protocols (slow)
    # ==================================================================
    # Must equal L8_showcase.py's (the same dataset, folds and axes).
    showcase: ShowcaseSetup = field(default_factory=ShowcaseSetup)
    candidates: str = "grid"            # "grid" or "three"; must equal L8_showcase.py's ("three": the three-candidate families only)
    assess: list = field(default_factory=lambda: ["knn_hat"])    # as in L8_showcase.py (must equal it)
    # reveal_estimates: one set of PDFs per key (slot keys of the grid mode). "ols_log_distance" is the protocol rerun
    # with log x in the candidate list (D_test used twice in reality, as L8_showcase.py's assess with both keys); its
    # PDFs are named L8_reveal_estimates-olslogd-<layers>. "knn_hat" must be listed.
    estimates_keys: list = field(default_factory=lambda: ["knn_hat", "ols_log_distance"])
    n_oracle: int = 2000
    # reveal_fit: one PDF per entry (the slide "how good were our estimates?"): the k_hat fit and the true f; layers
    # show_D (the points of D), show_test (the points of D_test). Styles as in the other reveal figures.
    fit_layers: list = field(default_factory=lambda: [
        dict(show_test=True),                     # slides 30-31: D_test only
        # Not on the slides:
        # dict(), dict(show_D=True), dict(show_D=True, show_test=True),
    ])
    # reveal_data: one PDF per entry. Layers: show_all (all 200 datapoints black, as Act 1's data-D-test-black) or
    # show_split (D black, D_test teal, as Act 1's data-D-test); show_truth (the true f, black dotted); show_noise_band
    # (f +- sigma, a light grey band behind the points).
    data_layers: list = field(default_factory=lambda: [
        dict(show_all=True, show_truth=True, show_noise_band=True),   # slide 29
        # Not on the slides:
        # dict(show_all=True), dict(show_all=True, show_truth=True), dict(show_split=True, show_truth=True),
    ])
    # reveal_fits: one PDF per entry; layer show_truth adds the true f (black dotted). Without it the figure is
    # L8_showcase.py's fits figure (the line and k-NN(k_hat)) and overlays it.
    fits_layers: list = field(default_factory=lambda: [dict(), dict(show_truth=True)])
    # reveal_estimates: one PDF per entry; layers show_truth, show_noise (the four estimates of k-NN(k_hat)).
    estimates_layers: list = field(default_factory=lambda: [
        dict(), dict(show_truth=True), dict(show_truth=True, show_noise=True),
    ])
    # reveal_curve: one PDF per entry. The Act 1 layers (the full-size slide of L8_showcase.py: show_train,
    # show_line_train, show_marks, show_cv, show_line_cv, show_regions) plus show_R (R(f_hat_{D,k}) of every k, and
    # the line's R on the y axis), show_expected (the expected generalisation error of every k at n = 150 and the
    # line's, on the y axis) and show_noise (sigma^2). The k shown, the y limits and the marked k equal L8_showcase.py's.
    curve_k_max: int = CURVE_K_MAX
    curve_y_limits: tuple = CURVE_Y_LIMITS
    fit_ks: tuple = None                # the k marked on the curves: None = (1, k_hat, 50), the colours of the fits figure
    curve_layers: list = field(default_factory=lambda: [
        dict(REVEAL_CURVE, show_R=True),
        dict(REVEAL_CURVE, show_R=True, show_expected=True),
        dict(REVEAL_CURVE, show_R=True, show_expected=True, show_noise=True),
    ])
    n_typicality: int = 20              # the next datasets, for the typicality of the test set (report only)
    # The "scores" family (three-candidate protocol): one PDF per entry; the L8_showcase.py layers plus show_oracle and show_noise.
    figure_set: list = field(default_factory=lambda: [
        dict(show_cv=True, show_log_d=True, show_winner=True, show_test=True, show_oracle=True),
        dict(show_cv=True, show_log_d=True, show_winner=True, show_test=True, show_oracle=True, show_noise=True),
    ])
    # Candidate keys per PDF (with the true f); None: the slots of the mode (FIT_SETS).
    fit_sets: list = None
    # The "cv_curve" family (grid mode): one PDF per entry; the layers (show_train, show_cv, show_line,
    # show_khat, show_log_d) plus show_oracle (R of k-NN for every k), show_noise, show_R_levels.
    three_candidate_curve_layers: list = field(default_factory=lambda: [
        dict(show_train=True, show_cv=True, show_line=True, show_khat=True, show_oracle=True),
        dict(show_train=True, show_cv=True, show_line=True, show_khat=True, show_oracle=True, show_noise=True),
        dict(show_train=True, show_cv=True, show_line=True, show_khat=True, show_log_d=True, show_oracle=True,
             show_noise=True, show_R_levels=True),
    ])
    # 10. bias-variance at n = the size of D: R_bv datasets; one PDF per entry (the number of slots shown: three
    # mode 3 = the three, 4 = all four; grid mode 2 = the line and k-NN(k_hat), 3 = + log d; None: both).
    n_bv: int = 500
    bv_sets: list = None
    # Grid mode, the bias-variance curves against 1/k: one PDF per entry, layers among "bias2", "variance",
    # "total" (sigma^2 + bias^2 + variance) and "ols" (the totals of the line and of OLS log d, levels).
    bv_curve_layers: list = field(default_factory=lambda: [
        ["bias2"], ["bias2", "variance"], ["bias2", "variance", "total"], ["bias2", "variance", "total", "ols"],
    ])
    bv_y_max: float = 3.0               # in sigma^2 units (scaled if units = "mse"); room for the legend
    # 11. the protocol repeated.
    n_values: list = field(default_factory=lambda: [12, 20, 30, 50, 100, 150, 300, 1000])
    n_replications: int = 200
    n_replications_small: int = 1000    # up to n = small_n_up_to (the noisy small-n end)
    small_n_up_to: int = 30
    n_replications_large: int = 100     # from n = large_n_from on
    large_n_from: int = 1000
    optimism_sets: list = None          # protocol sets (three mode: three, four; grid mode: pair, triple)
    optimism_y_limits: tuple = (-0.3, 1.1)   # in sigma^2 units (scaled if units = "mse")
    units: str = "sigma2"               # "sigma2" (errors / sigma^2) or "mse" (min^2/km^2), learning / optimism figures
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

PROTOCOL_INDEX = 8                     # the leading 8 of the protocol streams [seed, 8, n, r, stream, 8]
# The candidate sets of the protocol: name -> slot keys. "three" and "four" are the three-candidate protocol's,
# "pair" and "triple" the grid mode's (OLS d and k-NN(k_hat), then + OLS log d). With three_candidate_protocol the grid mode
# also simulates "three" and "four" for the side-by-side comparison. PRIMARY: the (base, full) sets of the figures and tables of the mode.
SET_KEYS = {"three": SHOWCASE_KEYS[:3], "four": SHOWCASE_KEYS, "pair": ("ols_distance", KNN_HAT),
            "triple": ("ols_distance", KNN_HAT, "ols_log_distance")}
ACTIVE_SETS = {"three": ("three", "four"), "grid": ("pair", "triple", "three", "four")}
PRIMARY = {"three": ("three", "four"), "grid": ("pair", "triple")}
SET_NAMES = {"three": "three", "four": "four", "pair": "two", "triple": "three"}     # words in labels
FIT_SETS = {"three": [("ols_distance", "knn1", "knn5"), ("ols_distance", "knn1", "knn5", "ols_log_distance")],
            "grid": [("ols_distance", "knn_hat"), ("ols_distance", "knn_hat", "ols_log_distance")]}


def stem(cfg) -> str:
    """Output stem of the tables and report."""
    return "L8_showcase_oracle" if cfg.candidates == "grid" else "L8_showcase_three_oracle"


def reveal_prefix(cfg) -> str:
    """Prefix of the figure names: L8_reveal (grid mode) or L8_reveal_three."""
    return "L8_reveal" if cfg.candidates == "grid" else "L8_reveal_three"


def active_sets(cfg) -> tuple:
    """The protocol sets simulated: the pair only (grid mode, the default), or all of ACTIVE_SETS (three-candidate protocol)."""
    return ACTIVE_SETS[cfg.candidates] if cfg.three_candidate_protocol or cfg.candidates == "three" else ("pair",)


def r_keys(cfg) -> tuple:
    """The candidates whose R(f_hat_D) the protocol records: the line and k-NN(k_hat) (grid mode, default), or all."""
    if cfg.candidates == "grid" and not cfg.three_candidate_protocol:
        return ("ols_distance", KNN_HAT)
    return SHOWCASE_KEYS + ((KNN_HAT,) if cfg.candidates == "grid" else ())


def slot_tag(key: str) -> str:
    return "knnhat" if key == KNN_HAT else SHOWCASE_TAGS[key]
NOISE_COLOR = BIAS_VARIANCE_COLORS["noise"]           # #8C2F3A
NOISE_LINE_KWARGS = dict(color=NOISE_COLOR, ls="--", lw=1.4, zorder=3)
ORACLE_BAR_KWARGS = dict(color="black", lw=2.6, zorder=8)
ORACLE_CURVE_KWARGS = dict(color="black", lw=2.0, marker="o", ms=4.5, zorder=6)
ORACLE_HALF_WIDTH = 0.36
TRUE_F_KWARGS = dict(color="black", ls=":", lw=2.0, zorder=6)
LINE_KWARGS = dict(lw=2.0, marker="o", ms=4.5, zorder=4)
BAND_ALPHA = 0.2
BAR_WIDTH = 0.6
REFERENCE_TICK_KWARGS = dict(color="black", lw=2.2, zorder=6)
LIMIT_LINE_KWARGS = dict(lw=1.2, ls=":", zorder=2)
BV_LAYER_LABELS = {"bias2": "bias$^2$", "variance": "variance", "total": "total"}   # total: sigma^2 + bias^2 + variance
LEGEND_KWARGS = {**L6_LEGEND_KWARGS, "fontsize": 12, "frameon": True, "framealpha": 1.0, "edgecolor": "none",
                 "facecolor": "white"}
OPTIMISM_COLORS = {"cv": CURVE_CV_COLOR, "test": TEST_POINT_KWARGS["facecolors"]}   # Act 1 CV blue, D_test teal
SET_LINESTYLES = {"three": "-", "four": "--", "pair": "-", "triple": "--"}

# Preliminary scratch scan (10-fold CV, test 100: NOT these settings; sanity reference only, nothing is tuned to
# reproduce it). Expected generalisation error / sigma^2 at n = 12, 30, 100; win shares; optimism / sigma^2.
SCAN_EXPECTED = {12: dict(ols_distance=2.07, knn1=2.25, knn5=2.47, ols_log_distance=1.19),
                 30: dict(ols_distance=1.77, knn1=2.05, knn5=1.36, ols_log_distance=1.08),
                 100: dict(ols_distance=1.68, knn1=2.00, knn5=1.21, ols_log_distance=1.03)}
SCAN_WINS = [("three", 12, "ols_distance", 0.55), ("three", 30, "knn5", 0.75), ("three", 100, "knn5", 0.99),
             ("four", 12, "ols_log_distance", 0.78), ("four", 100, "ols_log_distance", 0.98)]
SCAN_OPTIMISM = {12: 0.4, 30: 0.1, 50: 0.0}
TOLERANCE_ERROR = 0.15                 # sigma^2 units: larger differences are flagged
TOLERANCE_SHARE = 0.15


def rounded(value: float) -> str:
    """A numerical-noise check value as '< 1e-15' (or the value to one digit above that), identical across machines."""
    return "< 1e-15" if value < 1e-15 else f"{value:.0e}"


def sigma2() -> float:
    return SelectionSetup().noise_sd ** 2


def scale(cfg: Config) -> float:
    """Divide errors by this for the figures: sigma^2 (units "sigma2") or 1 (units "mse")."""
    return sigma2() if cfg.units == "sigma2" else 1.0


def error_label(cfg: Config, what: str) -> str:
    return f"{what} / $\\sigma^2$" if cfg.units == "sigma2" else f"{what} (min$^2$/km$^2$)"


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------
def protocol_dataset(setup: ShowcaseSetup, n: int, r: int) -> tuple:
    """(Dataset, folds) of repetition r at size n: n in D, round(n / 3) in D_test; streams [seed, 8, n, r, 0|1, 8]."""
    n_test = int(round(n * setup.test_fraction / (1 - setup.test_fraction)))
    data = draw_dataset(SelectionSetup(n_dev=n, n_test=n_test),
                        showcase_rng(setup.random_seed, PROTOCOL_INDEX, n, r, DATA_STREAM))
    folds = kfold_indices(n, setup.n_folds, showcase_rng(setup.random_seed, PROTOCOL_INDEX, n, r, FOLD_STREAM))
    return data, folds


def replications_for(n: int, cfg: Config) -> int:
    """R at size n: n_replications_small up to small_n_up_to, n_replications_large from large_n_from on."""
    if n <= cfg.small_n_up_to:
        return cfg.n_replications_small
    return cfg.n_replications_large if n >= cfg.large_n_from else cfg.n_replications


def run_sets(data, folds, oracle: tuple, n: int, cfg: Config) -> dict:
    """
    {set name: (ProtocolResult, k_hat or None)} of one repetition: "three" and "four" (run_protocol with the old
    candidates), and in the grid mode "pair" and "triple" (run_protocol_khat on the k grid of n runners).
    """
    noise_sd = SelectionSetup().noise_sd
    out = {}
    if cfg.candidates == "three" or cfg.three_candidate_protocol:
        out = {name: (run_protocol(data, folds, specs, *oracle, noise_sd), None)
               for name, specs in (("three", SHOWCASE_THREE), ("four", SHOWCASE_FOUR))}
    if cfg.candidates == "grid":
        grid = showcase_k_grid(n, cfg.showcase.n_folds)
        out["pair"] = run_protocol_khat(data, folds, grid, False, *oracle, noise_sd)
        if cfg.three_candidate_protocol:
            out["triple"] = run_protocol_khat(data, folds, grid, True, *oracle, noise_sd)
    return out


def simulate_protocol(oracle: tuple, cfg: Config) -> tuple:
    """
    (one row per (n, r), worst, worst_grid): worst = max |CV of the three - first three CV columns of the four|
    over all repetitions (three-candidate protocol, else 0); worst_grid (grid mode with it, else None) the same for the pair
    and the triple.
    """
    setup = cfg.showcase
    rows, worst, worst_grid = [], 0.0, 0.0
    for n in cfg.n_values:
        for r in range(replications_for(n, cfg)):
            data, folds = protocol_dataset(setup, n, r)
            results = run_sets(data, folds, oracle, n, cfg)
            if "three" in results:
                worst = max(worst, float(np.max(np.abs(results["three"][0].cv_mean - results["four"][0].cv_mean[:3]))))
            row = dict(n=n, r=r, n_test=len(data.pace_test))
            for name, (res, _) in results.items():
                w = res.winner
                row.update({f"{name}_winner": res.candidates.specs[w].key, f"{name}_cv": float(res.cv_mean[w]),
                            f"{name}_test": float(res.test_sq_errors.mean()), f"{name}_R": float(res.oracle[w])})
            if "four" in results:
                four = results["four"][0]
                for i, key in enumerate(SHOWCASE_KEYS):
                    row[f"cv_{key}"] = float(four.cv_mean[i])
                    row[f"R_{key}"] = float(four.oracle[i])
            if cfg.candidates == "grid":
                pair, k_pair = results["pair"]
                if "triple" in results:
                    triple, k_triple = results["triple"]
                    worst_grid = max(worst_grid, float(np.max(np.abs(pair.cv_mean - triple.cv_mean[:2]))))
                    if k_pair != k_triple:
                        raise RuntimeError(f"n = {n}, r = {r}: k_hat differs between the pair ({k_pair}) and the "
                                           f"triple ({k_triple}).")
                row.update({"R_ols_distance": float(pair.oracle[0]), f"cv_{KNN_HAT}": float(pair.cv_mean[1]),
                            f"R_{KNN_HAT}": float(pair.oracle[1]), "k_hat": k_pair})
            rows.append(row)
    return pd.DataFrame(rows), worst, (worst_grid if cfg.candidates == "grid" and cfg.three_candidate_protocol else None)


def summarise_protocol(reps: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    s2 = sigma2()
    rows = []
    for n, sub in reps.groupby("n", sort=True):
        row = dict(table="protocol", n=n, n_test=int(sub.n_test.iloc[0]), replications=len(sub))
        for name in active_sets(cfg):
            for key in SET_KEYS[name]:
                row[f"share_{name}_{key}"] = float(np.mean(sub[f"{name}_winner"] == key))
            for what, values in (("optimism_cv", sub[f"{name}_R"] - sub[f"{name}_cv"]),
                                 ("optimism_test", sub[f"{name}_R"] - sub[f"{name}_test"]),
                                 ("R_winner", sub[f"{name}_R"])):
                row[f"{what}_{name}_mean"], row[f"{what}_{name}_se"] = (v / s2 for v in mean_and_se(values))
        for key in r_keys(cfg):
            row[f"R_{key}_mean"], row[f"R_{key}_se"] = (v / s2 for v in mean_and_se(sub[f"R_{key}"]))
        if cfg.candidates == "grid":
            row["k_hat_median"], row["k_hat_p10"], row["k_hat_p90"] = (
                float(v) for v in np.percentile(sub["k_hat"], [50, 10, 90]))
        rows.append(row)
    return pd.DataFrame(rows)


def bias_variance(oracle: tuple, cfg: Config, specs) -> dict:
    """
    sigma^2 + bias^2 + variance of the candidates specs (three mode: the four; grid mode: the line, k-NN for
    every k of the grid, OLS log d) at n = the size of D, over R_bv datasets (the D of the protocol's
    repetitions at that n), averaged over the oracle points (ddof = 0, so mean (f_hat - f)^2 = bias^2 +
    variance exactly).
    """
    setup = cfg.showcase
    specs = tuple(specs)
    oracle_distance, oracle_true = oracle
    predictions = np.empty((cfg.n_bv, len(specs), len(oracle_distance)))
    for r in range(cfg.n_bv):
        data, _ = protocol_dataset(setup, setup.n, r)
        predictions[r] = predict_candidates(specs, data.distance_dev, data.pace_dev, oracle_distance)
    mean_fit = predictions.mean(axis=0)
    bias2 = np.mean((mean_fit - oracle_true) ** 2, axis=-1)
    variance = np.mean(predictions.var(axis=0), axis=-1)
    mse = np.mean((predictions - oracle_true) ** 2, axis=(0, -1))
    R_each = sigma2() + np.mean((predictions - oracle_true) ** 2, axis=-1)          # (R_bv, n_candidates)
    # k-NN only: the "design part" of the variance, the variance over datasets of the neighbour average of f
    # (k-NN fitted on the noise-free f at the distances of D), and the "noise part", the variance of f_hat minus
    # that average (sigma^2 / k in expectation), as in L7_bias_variance_knn.py.
    knn_rows = [i for i, spec in enumerate(specs) if spec.family == "knn"]
    neighbour_f = np.empty((cfg.n_bv, len(knn_rows), len(oracle_distance)))
    for r in range(cfg.n_bv):
        data, _ = protocol_dataset(setup, setup.n, r)
        f_dev = true_pace(data.distance_dev, SelectionSetup().runner_config())
        neighbour_f[r] = predict_candidates([specs[i] for i in knn_rows], data.distance_dev, f_dev,
                                            oracle_distance)
    design = dict(zip(knn_rows, np.mean(neighbour_f.var(axis=0), axis=-1)))
    noise_part = dict(zip(knn_rows, np.mean((predictions[:, knn_rows] - neighbour_f).var(axis=0), axis=-1)))
    return dict(specs=specs, bias2=bias2, variance=variance, mse=mse, total=sigma2() + bias2 + variance,
                R_each=R_each, identity=float(np.max(np.abs(mse - bias2 - variance))), design=design,
                noise_part=noise_part)


def bv_index(bv: dict, slots: Slots, key: str) -> int:
    """Row of the decomposition of the candidate with this slot key (k-NN(k_hat): the row of k = k_hat)."""
    target = slots.spec(key)
    return next(i for i, spec in enumerate(bv["specs"]) if (spec.family, spec.k) == (target.family, target.k))


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def tags(slots: Slots, keys) -> str:
    return "-".join(slots.tag(key) for key in keys)


def reveal_name(layers: dict, assess, slots: Slots, cfg: Config) -> str:
    parts = [name for name, key in (("train", "show_train"), ("cv", "show_cv"), ("logd", "show_log_d"),
                                    ("winner", "show_winner")) if layers.get(key)]
    if layers.get("show_test"):
        parts.append("test_" + "_".join(slots.tag(key) for key in assess))
    parts += [name for name, key in (("oracle", "show_oracle"), ("noise", "show_noise")) if layers.get(key)]
    return f"{reveal_prefix(cfg)}_scores-" + "-".join(parts)


def plot_reveal_scores(scores, slots: Slots, test_sq: dict, R: np.ndarray, layers: dict, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels, shown = draw_scoreboard(ax, scores, slots, layers, test_sq, cfg.showcase.score_limits)
    if layers.get("show_oracle"):
        for key in shown:
            i = slots.keys.index(key)
            ax.plot([i - ORACLE_HALF_WIDTH, i + ORACLE_HALF_WIDTH], [R[i], R[i]], **ORACLE_BAR_KWARGS)
        handles.append(Line2D([], [], **ORACLE_BAR_KWARGS))
        labels.append(r"$R(\hat f_\mathcal{D})$")
    if layers.get("show_noise"):
        # Labelled on the line, at the left (slots 0-1 have nothing that low), to keep the legend narrow.
        ax.axhline(sigma2(), **NOISE_LINE_KWARGS)
        ax.text(0.015, sigma2(), r"irreducible error $\sigma^2$", transform=ax.get_yaxis_transform(), ha="left",
                va="bottom", fontsize=12, color=NOISE_COLOR)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    if handles:
        ax.legend(handles, labels, loc="upper right", **LEGEND_KWARGS)    # one column, above the low right slots
    return save(fig, "scores", reveal_name(layers, cfg.assess, slots, cfg), cfg)


def plot_reveal_fits(observed, keys, slots: Slots, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    ax.scatter(observed.distance, observed.pace, **D_POINT_KWARGS)
    grid = fit_grid(observed)
    handles, labels = draw_fits(ax, observed, keys, grid, slots)
    ax.plot(grid, true_pace(grid, SelectionSetup().runner_config()), **TRUE_F_KWARGS)
    handles.append(Line2D([], [], **TRUE_F_KWARGS))
    labels.append("true $f$")
    pace_axes(ax, cfg.showcase)
    ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "pace", f"{reveal_prefix(cfg)}_fits_legacy-{tags(slots, keys)}", cfg)


def cv_curve_reveal_name(layers: dict, cfg: Config) -> str:
    parts = [name for name, key in (("train", "show_train"), ("cv", "show_cv"), ("line", "show_line"),
                                    ("khat", "show_khat"), ("logd", "show_log_d"), ("oracle", "show_oracle"),
                                    ("noise", "show_noise"), ("levels", "show_R_levels")) if layers.get(key)]
    return f"{reveal_prefix(cfg)}_cv_curve-" + "-".join(parts)


def plot_reveal_cv_curve(grid: GridScores, R_curve: np.ndarray, R_levels: dict, layers: dict, cfg: Config) -> list:
    """Grid mode: the Act 1 CV curve (same axes) with R(f_hat_{D,k}) for every k, sigma^2 and the true R of the OLS fits."""
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels = draw_cv_curve(ax, grid, layers)
    cv_curve_axis(ax, grid.grid)
    if layers.get("show_oracle"):
        ax.plot(1.0 / np.asarray(grid.grid, dtype=float), R_curve, **ORACLE_CURVE_KWARGS)
        handles.append(Line2D([], [], **ORACLE_CURVE_KWARGS))
        labels.append(r"$R(\hat f_{\mathcal{D},k})$")
    if layers.get("show_noise"):
        ax.axhline(sigma2(), **NOISE_LINE_KWARGS)
        handles.append(Line2D([], [], **NOISE_LINE_KWARGS))
        labels.append(r"$\sigma^2$")
    if layers.get("show_R_levels"):
        for key, label in (("ols_distance", r"$R$, OLS, $x$"), ("ols_log_distance", r"$R$, OLS, $\log x$")):
            style = dict(color="black", ls="-" if key == "ols_distance" else "--", lw=1.4, zorder=2)
            ax.axhline(R_levels[key], **style)
            handles.append(Line2D([], [], **style))
            labels.append(label)
    if handles:
        ax.legend(handles, labels, loc="upper right", bbox_to_anchor=(1.0, 0.99), ncol=2,
                  **{**LEGEND_KWARGS, "fontsize": 10, "columnspacing": 0.8})
    return save(fig, "cv_curve", cv_curve_reveal_name(layers, cfg), cfg)


def plot_bv_curve(bv: dict, layers: list, cfg: Config) -> list:
    """Grid mode: bias^2, variance and the total of k-NN against 1/k at n = size of D (the L7 decomposition)."""
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    unit, s2 = scale(cfg), sigma2()
    knn = [i for i, spec in enumerate(bv["specs"]) if spec.family == "knn"]
    ks = [bv["specs"][i].k for i in knn]
    handles, labels = [], []
    for layer in ("bias2", "variance", "total"):
        if layer in layers:
            style = dict(color=BIAS_VARIANCE_COLORS[layer], **LINE_KWARGS)
            ax.plot(1.0 / np.asarray(ks, dtype=float), bv[layer][knn] / unit, **style)
            handles.append(Line2D([], [], **style))
            labels.append(BV_LAYER_LABELS[layer])
    if "ols" in layers:
        for key, row in (("ols_distance", 0), ("ols_log_distance", len(bv["specs"]) - 1)):
            style = dict(lw=2.0, color=BIAS_VARIANCE_COLORS[key], ls="-" if key == "ols_distance" else "--")
            ax.axhline(bv["total"][row] / unit, zorder=3, **style)
            handles.append(Line2D([], [], **style))
            labels.append(r"OLS, $x$" if key == "ols_distance" else r"OLS, $\log x$")
    ax.axhline(s2 / unit, **NOISE_LINE_KWARGS)
    ax.text(0.01, 1.03 * s2 / unit, r"$\sigma^2$", transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=12, color=NOISE_COLOR)
    set_inv_k_axis(ax, ks)
    ax.set_ylim(0.0, cfg.bv_y_max * s2 / unit)
    ax.yaxis.set_major_locator(MultipleLocator(0.5 if cfg.units == "sigma2" else 0.02))
    ax.set_ylabel(error_label(cfg, "expected error"))
    if handles:
        ax.legend(handles, labels, loc="upper right", ncol=1 if len(handles) <= 2 else 2,
                  **{**LEGEND_KWARGS, "columnspacing": 0.8})
    return save(fig, "bv_curve", f"{reveal_prefix(cfg)}_bv_curve-" + "-".join(layers), cfg)


def reference_level(spec) -> float:
    """In sigma^2 units: the large-n limit 1 + 1/k of k-NN and 1 + 2/n of OLS on log d (p = 2 parameters)."""
    return 1.0 + 1.0 / spec.k if spec.family == "knn" else None


def plot_bias_variance(bv: dict, slots: Slots, n_shown: int, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    keys = slots.keys[:n_shown]
    unit, s2 = scale(cfg), sigma2()
    for i, key in enumerate(keys):
        row = bv_index(bv, slots, key)
        bottom = 0.0
        for part, value in (("noise", s2), ("bias2", bv["bias2"][row]), ("variance", bv["variance"][row])):
            ax.bar(i, value / unit, bottom=bottom, width=BAR_WIDTH, color=BIAS_VARIANCE_COLORS[part], lw=0, zorder=3)
            bottom += value / unit
    for i, key in enumerate(keys):
        spec = slots.spec(key)
        level = (1.0 + 2.0 / cfg.showcase.n) if spec.family == "ols_log_distance" else reference_level(spec)
        if level is not None:
            ax.plot([i - BAR_WIDTH / 2 - 0.08, i + BAR_WIDTH / 2 + 0.08], [level * s2 / unit] * 2,
                    **REFERENCE_TICK_KWARGS)
    handles = [Patch(color=BIAS_VARIANCE_COLORS[part]) for part in ("variance", "bias2", "noise")]
    labels = ["variance", "bias$^2$", r"$\sigma^2$"]
    handles.append(Line2D([], [], **REFERENCE_TICK_KWARGS))
    labels.append(r"$\sigma^2(1 + 1/k)$, $\sigma^2(1 + 2/n)$")
    candidate_axis(ax, slots, keys, (0.0, cfg.bv_y_max * s2 / unit), error_label(cfg, "expected error"))
    ax.yaxis.set_major_locator(MultipleLocator(0.5 if cfg.units == "sigma2" else 0.02))
    ax.legend(handles, labels, loc="upper right", ncol=2, **{**LEGEND_KWARGS, "columnspacing": 0.8})
    return save(fig, "bias_variance", f"{reveal_prefix(cfg)}_bias_variance-{tags(slots, keys)}", cfg)


def n_axis(ax, cfg: Config) -> None:
    ax.set_xscale("log")
    ax.set_xlim(0.8 * min(cfg.n_values), 1.25 * max(cfg.n_values))
    ax.xaxis.set_major_locator(FixedLocator([v for v in (12, 30, 100, 300, 1000)
                                             if min(cfg.n_values) <= v <= max(cfg.n_values)]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"size $n$ of $\mathcal{D}$")


def plot_wins(summary: pd.DataFrame, name: str, slots: Slots, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    slots = slots.generic()                  # k_hat is chosen again on every repetition
    handles, labels = [], []
    for key in SET_KEYS[name]:
        style = dict(**LINE_KWARGS, **slots.style(key))
        ax.plot(summary.n, summary[f"share_{name}_{key}"], **style)
        handles.append(Line2D([], [], **style))
        labels.append(slots.label(key))
    n_axis(ax, cfg)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1.0]))
    ax.set_ylabel("share of datasets won")
    ax.legend(handles, labels, loc="center right", **LEGEND_KWARGS)
    suffix = name if cfg.candidates == "three" else SET_NAMES[name]
    return save(fig, "wins", f"{reveal_prefix(cfg)}_wins-{suffix}", cfg)


def plot_learning_three_candidate(summary: pd.DataFrame, slots: Slots, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    slots = slots.generic()
    unit, s2 = scale(cfg), sigma2()
    handles, labels = [], []
    for key in (SHOWCASE_KEYS if cfg.candidates == "three" else SET_KEYS["triple"]):
        mean, se = summary[f"R_{key}_mean"] * s2 / unit, summary[f"R_{key}_se"] * s2 / unit
        style = dict(**LINE_KWARGS, **slots.style(key))
        ax.fill_between(summary.n, mean - se, mean + se, color=style["color"], alpha=BAND_ALPHA, lw=0, zorder=2)
        ax.plot(summary.n, mean, **style)
        handles.append(Line2D([], [], **style))
        labels.append(slots.label(key))
    if cfg.candidates == "three":                    # the large-n limits sigma^2 (1 + 1/k) of k = 1 and k = 5
        for key, level in (("knn1", 2.0), ("knn5", 1.2)):
            ax.axhline(level * s2 / unit, color=slots.style(key)["color"], **LIMIT_LINE_KWARGS)
    ax.axhline(s2 / unit, **NOISE_LINE_KWARGS)
    handles.append(Line2D([], [], **NOISE_LINE_KWARGS))
    labels.append(r"$\sigma^2$")
    n_axis(ax, cfg)
    ax.set_ylim(0.8 * s2 / unit, 2.8 * s2 / unit)
    ax.yaxis.set_major_locator(MultipleLocator(0.4 if cfg.units == "sigma2" else 0.02))
    ax.set_ylabel(error_label(cfg, "expected error"))
    ax.legend(handles, labels, loc="upper right", ncol=2, **{**LEGEND_KWARGS, "columnspacing": 0.8})
    return save(fig, "learning_legacy", f"{reveal_prefix(cfg)}_learning_legacy", cfg)


def plot_optimism_three_candidate(summary: pd.DataFrame, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    unit, s2 = scale(cfg), sigma2()
    handles, labels = [], []
    ax.axhline(0.0, color="black", lw=1.0, zorder=1)
    sets = cfg.optimism_sets if cfg.optimism_sets is not None else list(PRIMARY[cfg.candidates])
    for name in sets:
        for what, label in (("cv", r"$R(\hat f_\mathcal{D})$ $-$ CV"), ("test", r"$R(\hat f_\mathcal{D})$ $-$ test")):
            mean = summary[f"optimism_{what}_{name}_mean"] * s2 / unit
            se = summary[f"optimism_{what}_{name}_se"] * s2 / unit
            style = dict(**LINE_KWARGS, color=OPTIMISM_COLORS[what], ls=SET_LINESTYLES[name])
            ax.fill_between(summary.n, mean - se, mean + se, color=style["color"], alpha=BAND_ALPHA, lw=0, zorder=2)
            ax.plot(summary.n, mean, **style)
            handles.append(Line2D([], [], **style))
            labels.append(f"{label}, {SET_NAMES[name]}" if len(sets) > 1 else label)
    n_axis(ax, cfg)
    ax.set_ylim(*(v * s2 / unit for v in cfg.optimism_y_limits))
    # Ticks at 0 and above only (no minus sign, so the label stays on the canvas); the zero line is drawn.
    ax.yaxis.set_major_locator(MultipleLocator(0.5 if cfg.units == "sigma2" else 0.02))
    ax.set_ylim(*(v * s2 / unit for v in cfg.optimism_y_limits))
    ax.set_ylabel(error_label(cfg, "difference"))
    ax.legend(handles, labels, loc="upper right", ncol=1, **LEGEND_KWARGS)
    suffix = "-".join(sets) if cfg.candidates == "three" else "-".join(SET_NAMES[name] for name in sets)
    return save(fig, "optimism_legacy", f"{reveal_prefix(cfg)}_optimism_legacy-{suffix}", cfg)


# ----------------------------------------------------------------------
# The reveal figures (grid mode): estimates, curve against the truth, learning, k_hat, optimism
# ----------------------------------------------------------------------
LABELS = {"ols_distance": r"OLS, $x$", KNN_HAT: r"$k$-NN, $\hat k$ by CV"}     # figure labels: x, not d
ESTIMATE_NAMES = ("training", "validation", "test", "truth")                  # x tick labels, positions 0 ... 3
TRUTH_MARKER = dict(marker="o", ms=8, color="black", ls="", zorder=7, clip_on=False)
R_CURVE_KWARGS = dict(color="black", lw=2.6, marker="o", ms=3.5, mec="white", mew=0.5, zorder=6)   # thicker than the training curve
EXPECTED_CURVE_KWARGS = dict(color="black", lw=1.6, ls="--", zorder=6)
CURVE_LEGEND_KWARGS = {**LEGEND_KWARGS, "fontsize": 8, "handlelength": 1.4, "labelspacing": 0.25, "borderpad": 0.3}


NOISE_BAND_KWARGS = dict(color="#808080", alpha=0.35, lw=0, zorder=1)       # f +- sigma, behind the points
NOISE_BAND_EDGE_KWARGS = dict(color="#808080", lw=0.8, zorder=1.5)           # its thin edges: visible where dots cover it
DATA_TRUTH_KWARGS = TRUE_F_KWARGS                                         # the true f of reveal_data: as everywhere (dotted) ...
DATA_TRUTH_HALO_KWARGS = dict(color="white", lw=4.6, zorder=5.9)            # ... on a white halo, readable over black dots


def plot_reveal_data(observed, layers: dict, cfg: Config) -> list:
    """
    The datapoints on the canvas and axes of Act 1's data figures (pace_axes): show_all (all 200 black, no legend of
    its own) or show_split (D black, D_test teal, legend as in Act 1), then show_truth (the true f, dotted) and
    show_noise_band (f +- sigma, light grey, behind the points), both on a fine grid over the range of the data.
    D_test is opened here by the oracle (the data figure of Act 1 opens it too).
    """
    if bool(layers.get("show_all")) == bool(layers.get("show_split")):
        raise ValueError("a reveal_data layer needs exactly one of show_all and show_split.")
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    distance_test, pace_test = observed.test.open("oracle: the reveal_data figure draws D_test")
    handles, labels = [], []
    if layers.get("show_all"):
        ax.scatter(observed.distance, observed.pace, **D_POINT_KWARGS)
        ax.scatter(distance_test, pace_test, **D_POINT_KWARGS)
        part = "all"
    else:
        ax.scatter(observed.distance, observed.pace, **D_POINT_KWARGS)
        ax.scatter(distance_test, pace_test, **TEST_POINT_KWARGS)
        handles += [Line2D([], [], marker="o", ls="", color="black", mec="white", mew=0.6, ms=5.5),
                    Line2D([], [], marker="o", ls="", color=TEST_POINT_KWARGS["facecolors"], mec="white", mew=0.6,
                           ms=5.5)]
        labels += [r"$\mathcal{D}$", r"$\mathcal{D}_\mathrm{test}$"]
        part = "split"
    parts = [part]
    everything = np.concatenate([observed.distance, distance_test])
    grid = np.linspace(everything.min(), everything.max(), 2000)
    f = true_pace(grid, SelectionSetup().runner_config())
    if layers.get("show_noise_band"):
        sd = SelectionSetup().noise_sd
        ax.fill_between(grid, f - sd, f + sd, **NOISE_BAND_KWARGS)
        ax.plot(grid, f - sd, **NOISE_BAND_EDGE_KWARGS)
        ax.plot(grid, f + sd, **NOISE_BAND_EDGE_KWARGS)
        handles.append(Patch(color=NOISE_BAND_KWARGS["color"], alpha=NOISE_BAND_KWARGS["alpha"], lw=0))
        labels.append(r"$f \pm \sigma$")
    if layers.get("show_truth"):
        ax.plot(grid, f, **DATA_TRUTH_HALO_KWARGS)
        ax.plot(grid, f, **DATA_TRUTH_KWARGS)
        handles.append(Line2D([], [], **DATA_TRUTH_KWARGS))
        labels.append("true $f$")
        parts.append("truef")
    if layers.get("show_noise_band"):
        parts.append("band")
    pace_axes(ax, cfg.showcase)
    if handles:
        ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "pace", "L8_reveal_data-" + "-".join(parts), cfg)


def data_noise_lines(observed) -> list:
    """Report of reveal_data: the share of the datapoints inside f +- sigma and the mean squared noise, by part."""
    sd = SelectionSetup().noise_sd
    config = SelectionSetup().runner_config()
    distance_test, pace_test = observed.test.open("oracle: the noise of the datapoints (report only)")
    parts = {"D": (observed.distance, observed.pace), "D_test": (distance_test, pace_test)}
    parts = {"all": (np.concatenate([observed.distance, distance_test]), np.concatenate([observed.pace, pace_test])),
             **parts}
    lines = [f"  {'part':<8}{'n':>5}{'inside f +- sigma':>20}{'mean squared noise':>20}{'/ sigma^2':>11}",
             f"  (expected about 68 % inside, mean squared noise sigma^2 = {sd ** 2:g}; D_test: about 0.026)"]
    for name, (distance, pace) in parts.items():
        noise = pace - true_pace(distance, config)
        inside = int(np.sum(np.abs(noise) <= sd))
        lines.append(f"  {name:<8}{len(noise):>5}{f'{inside} ({inside / len(noise):.1%})':>20}"
                     f"{float(np.mean(noise ** 2)):>20.4f}{float(np.mean(noise ** 2)) / sd ** 2:>11.2f}")
    return lines


FITS_KEYS = ("ols_distance", KNN_HAT)                      # the candidates of the Act 1 fits figure (grid mode)


def plot_reveal_fit(observed, slots: Slots, layers: dict, cfg: Config) -> list:
    """
    The slide "how good were our estimates?": k-NN(k_hat) fitted on all of D (showcase.draw_fits, its Act 1 style) and
    the true f (TRUE_F_KWARGS, as in reveal_fits), on the canvas and axes of Act 1's fits figures; show_D adds the
    points of D (black), show_test those of D_test (teal; opened here by the oracle).
    """
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels, parts = [], [], []
    grid = fit_grid(observed)
    if layers.get("show_D"):
        ax.scatter(observed.distance, observed.pace, **D_POINT_KWARGS)
        parts.append("D")
    if layers.get("show_test"):
        distance_test, pace_test = observed.test.open("oracle: the reveal_fit figure draws D_test")
        ax.scatter(distance_test, pace_test, **TEST_POINT_KWARGS)
        parts.append("test")
    handles, labels = draw_fits(ax, observed, (KNN_HAT,), grid, slots)
    ax.plot(grid, true_pace(grid, SelectionSetup().runner_config()), **TRUE_F_KWARGS)
    handles.append(Line2D([], [], **TRUE_F_KWARGS))
    labels.append("true $f$")
    if layers.get("show_D"):
        handles.append(Line2D([], [], marker="o", ls="", color="black", mec="white", mew=0.6, ms=5.5))
        labels.append(r"$\mathcal{D}$")
    if layers.get("show_test"):
        handles.append(Line2D([], [], marker="o", ls="", color=TEST_POINT_KWARGS["facecolors"], mec="white", mew=0.6,
                              ms=5.5))
        labels.append(r"$\mathcal{D}_\mathrm{test}$")
    pace_axes(ax, cfg.showcase)
    ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "pace", "L8_reveal_fit-" + "-".join([slots.tag(KNN_HAT), "truef"] + parts), cfg)


def plot_reveal_fits_layers(observed, slots: Slots, layers: dict, cfg: Config) -> list:
    """
    D (black dots) and the line and k-NN(k_hat) fitted on all of D, in their Act 1 styles (showcase.draw_fits, the
    same canvas and axes as L8_showcase.py's fits figure); show_truth adds the true f, a black dotted line on the
    same fine grid as the fits.
    """
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    ax.scatter(observed.distance, observed.pace, **D_POINT_KWARGS)
    grid = fit_grid(observed)
    handles, labels = draw_fits(ax, observed, FITS_KEYS, grid, slots)
    labels = [LABELS["ols_distance"] if key == "ols_distance" else label for key, label in zip(FITS_KEYS, labels)]
    name = "L8_reveal_fits-" + tags(slots, FITS_KEYS)
    if layers.get("show_truth"):
        ax.plot(grid, true_pace(grid, SelectionSetup().runner_config()), **TRUE_F_KWARGS)
        handles.append(Line2D([], [], **TRUE_F_KWARGS))
        labels.append("true $f$")
        name += "-truef"
    pace_axes(ax, cfg.showcase)
    ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
    return save(fig, "pace", name, cfg)


def estimates_name(layers: dict, key: str = KNN_HAT) -> str:
    """L8_reveal_estimates-<layers> for k-NN(k_hat) (no tag), -<tag>-<layers> for any other key."""
    parts = ([] if key == KNN_HAT else [SHOWCASE_TAGS.get(key, key)]) + ["train", "cv", "test"] + [name for name, key in (("truth", "show_truth"), ("noise", "show_noise"))
                                       if layers.get(key)]
    return "L8_reveal_estimates-" + "-".join(parts)


def plot_reveal_estimates(estimates: dict, slots: Slots, layers: dict, cfg: Config, key: str = KNN_HAT) -> list:
    """
    How good were our estimates? The candidate key (k-NN(k_hat) by default, or OLS on log x, any assessed key) fitted on D: training error (open circle), validation = 5-fold CV +- SE
    (filled circle), test error +- SE (diamond), the truth R (black), four points on a categorical x axis. Same
    canvas and y axis as the Act 1 scoreboard (so the first PDF overlays its numbers); the x axis has four slots.
    """
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    color = slots.style(key)["color"]
    ax.plot(0, estimates["training"][0], mec=color, **TRAIN_MARKER)
    ax.errorbar(1, estimates["validation"][0], yerr=estimates["validation"][1], color=color, **CV_MARKER,
                **ERRORBAR_KWARGS)
    ax.errorbar(2, estimates["test"][0], yerr=estimates["test"][1], color=color, mfc=color, **TEST_MARKER,
                **ERRORBAR_KWARGS)
    shown = ESTIMATE_NAMES[:3]
    if layers.get("show_truth"):
        ax.plot(3, estimates["truth"][0], **TRUTH_MARKER)
        shown = ESTIMATE_NAMES
    if layers.get("show_noise"):
        ax.axhline(sigma2(), **NOISE_LINE_KWARGS)
        # Above the line between validation and truth: the points of those two sit clear of it.
        ax.text(2.0, 1.03 * sigma2(), "irreducible error", ha="center", va="bottom", fontsize=12, color=NOISE_COLOR)
    ax.set_xlim(-0.5, len(ESTIMATE_NAMES) - 0.5)
    ax.set_ylim(*cfg.showcase.score_limits)
    ax.set_xticks(range(len(shown)))
    ax.set_xticklabels(shown)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(SCORE_YLABEL, labelpad=2)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    return save(fig, "estimates", estimates_name(layers, key), cfg)


def reveal_curve_name(layers: dict) -> str:
    extra = [name for name, key in (("R", "show_R"), ("expected", "show_expected"), ("noise", "show_noise"))
             if layers.get(key)]
    return "L8_reveal_" + "-".join([curve_name(layers)] + extra)


def plot_reveal_curve(grid: GridScores, truth: dict, layers: dict, cfg: Config, fit_ks: tuple) -> tuple:
    """
    The Act 1 curve figure (showcase.draw_quest_curve: the same code, canvas, axes, y limits and style as
    L8_showcase.py's curve PDFs) plus, by layer: show_R (R(f_hat_{D,k}) of every k shown, black; the line's R as a
    black dot on the y axis), show_expected (the expected generalisation error of every k, black dashed; the line's
    a white dot with a black border on the y axis), show_noise (sigma^2). truth = the arrays of main().
    Returns (warnings, check_on_axis result).
    """
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels, on_axis, axis_plot = draw_quest_curve(ax, grid, layers, cfg.curve_k_max, cfg.curve_y_limits,
                                                           fit_ks)
    cols = curve_columns(grid, cfg.curve_k_max)
    inv_k = 1.0 / np.array([grid.grid[j] for j in cols], dtype=float)
    point = {**CURVE_POINT_KWARGS, "zorder": AXIS_ZORDER - 0.2}
    if layers.get("show_R"):
        ax.plot(inv_k, truth["R"][cols], **R_CURVE_KWARGS)
        axis_plot(truth["R_line"], **point, mfc="black", mec="white", mew=0.5)
        handles.append(Line2D([], [], **R_CURVE_KWARGS))
        labels.append(r"true error $R$, $k$-NN")
    if layers.get("show_expected"):
        ax.plot(inv_k, truth["expected"][cols], **EXPECTED_CURVE_KWARGS)
        axis_plot(truth["expected_line"], **point, mfc="white", mec="black", mew=1.2)
        handles.append(Line2D([], [], **EXPECTED_CURVE_KWARGS))
        labels.append(r"expected error, $k$-NN")
    if layers.get("show_noise"):
        ax.axhline(sigma2(), **NOISE_LINE_KWARGS)
        handles.append(Line2D([], [], **NOISE_LINE_KWARGS))
        labels.append("irreducible error")
    if handles:
        # The free space above the curves, between "underfitting" and "overfitting" (the lower left of Act 1's legend
        # is crossed by the truth curves).
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.89), ncol=2,
                  **{**CURVE_LEGEND_KWARGS, "columnspacing": 0.8})
    name = reveal_curve_name(layers)
    return save(fig, "curve", name, cfg), check_on_axis(name, on_axis, ax), check_marks(name, ax, fit_ks, layers)


def check_marks(name: str, ax, fit_ks: tuple, layers: dict) -> dict:
    """The show_marks dots of one figure: single-point, zorder 6 markers; each x must equal 1 / k of fit_ks (two per k
    with show_cv: the CV diamond; one more per k with show_train)."""
    if not layers.get("show_marks"):
        return dict(name=name, n=0, problems=[])
    xs = sorted(float(l.get_xdata()[0]) for l in ax.lines
                if l.get_zorder() == 6 and len(l.get_xdata()) == 1 and l.get_marker() in ("o", "D")
                and l.get_markeredgecolor() == "white" and l.get_markersize() >= 8)
    expected = sorted(1.0 / k for k in fit_ks for _ in range(bool(layers.get("show_train")) + bool(layers.get("show_cv"))))
    problems = [] if len(xs) == len(expected) and np.allclose(xs, expected, rtol=0, atol=1e-12) else [
        f"mark x {xs} differs from 1/k of {list(fit_ks)}"]
    return dict(name=name, n=len(xs), problems=problems)


def plot_reveal_learning(summary: pd.DataFrame, slots: Slots, cfg: Config) -> list:
    """The expected generalisation error against n (log axis) of the line and of k-NN(k_hat), +- SE, in sigma^2 units."""
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    slots = slots.generic()
    unit, s2 = scale(cfg), sigma2()
    handles, labels = [], []
    for key in ("ols_distance", KNN_HAT):
        mean, se = summary[f"R_{key}_mean"] * s2 / unit, summary[f"R_{key}_se"] * s2 / unit
        style = dict(**LINE_KWARGS, **slots.style(key))
        ax.fill_between(summary.n, mean - se, mean + se, color=style["color"], alpha=BAND_ALPHA, lw=0, zorder=2)
        ax.plot(summary.n, mean, **style)
        handles.append(Line2D([], [], **style))
        labels.append(LABELS[key])
    ax.axhline(s2 / unit, **NOISE_LINE_KWARGS)
    handles.append(Line2D([], [], **NOISE_LINE_KWARGS))
    labels.append("irreducible error")
    n_axis(ax, cfg)
    ax.set_ylim(0.8 * s2 / unit, 2.8 * s2 / unit)
    ax.yaxis.set_major_locator(MultipleLocator(0.4 if cfg.units == "sigma2" else 0.02))
    ax.set_ylabel(error_label(cfg, "expected error"))
    ax.legend(handles, labels, loc="upper right", **LEGEND_KWARGS)
    return save(fig, "learning", "L8_reveal_learning", cfg)


def plot_reveal_khat(summary: pd.DataFrame, slots: Slots, cfg: Config) -> list:
    """k_hat (chosen by CV on each repetition) against n: the median and the 10-90 % band over the repetitions."""
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    color = slots.generic().style(KNN_HAT)["color"]
    ax.fill_between(summary.n, summary.k_hat_p10, summary.k_hat_p90, color=color, alpha=BAND_ALPHA, lw=0, zorder=2)
    ax.plot(summary.n, summary.k_hat_median, color=color, **LINE_KWARGS)
    n_axis(ax, cfg)
    ax.set_yscale("log")
    ticks = [1, 2, 5, 10, 20, 50, 100]
    ax.set_ylim(0.8, 1.25 * max(summary.k_hat_p90.max(), 20))
    ax.yaxis.set_major_locator(FixedLocator([t for t in ticks if t <= ax.get_ylim()[1]]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(r"$\hat k$ (median, 10-90 %)")
    return save(fig, "khat", "L8_reveal_khat", cfg)


def plot_reveal_optimism(summary: pd.DataFrame, cfg: Config) -> list:
    """The cost of choosing, against n (pair): mean of R(f_hat_D) - CV score of the winner and of R - test error."""
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    unit, s2 = scale(cfg), sigma2()
    handles, labels = [], []
    ax.axhline(0.0, color="black", lw=1.0, zorder=1)
    for what, label in (("cv", r"$R(\hat f_\mathcal{D})$ $-$ CV"), ("test", r"$R(\hat f_\mathcal{D})$ $-$ test")):
        mean = summary[f"optimism_{what}_pair_mean"] * s2 / unit
        se = summary[f"optimism_{what}_pair_se"] * s2 / unit
        style = dict(**LINE_KWARGS, color=OPTIMISM_COLORS[what], ls="-")
        ax.fill_between(summary.n, mean - se, mean + se, color=style["color"], alpha=BAND_ALPHA, lw=0, zorder=2)
        ax.plot(summary.n, mean, **style)
        handles.append(Line2D([], [], **style))
        labels.append(label)
    n_axis(ax, cfg)
    ax.yaxis.set_major_locator(MultipleLocator(0.5 if cfg.units == "sigma2" else 0.02))
    ax.set_ylim(*(v * s2 / unit for v in cfg.optimism_y_limits))
    ax.set_ylabel(error_label(cfg, "difference"))
    ax.legend(handles, labels, loc="upper right", **LEGEND_KWARGS)
    return save(fig, "optimism", "L8_reveal_optimism", cfg)


OVERLAY = OverlayCheck()             # axes of every saved figure, by family (reset in main())


def save(fig, family: str, name: str, cfg) -> list:
    """Record the axes for the overlay check, then save_pdf (minimal option); returns the clipping warnings."""
    OVERLAY.record(family, name, fig)
    return save_pdf(fig, cfg.out_dir, name, minimal=cfg.minimal, keep_tick_labels=cfg.keep_tick_labels)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def reveal_lines(scores, slots: Slots, test_sq: dict, R: np.ndarray) -> list:
    s2 = sigma2()
    w = 12 if slots.mode == "three" else 14                       # "k-NN k_hat=15" is 13 characters
    lines = [f"  {'candidate':<{w}}{'CV':>9}{'test':>9}{'R(f_D)':>9}{'(CV-R)/s2':>11}{'(test-R)/s2':>13}"]
    for i, key in enumerate(slots.keys):
        test = mean_and_se(test_sq[key])[0] if key in test_sq else None
        lines.append(f"  {slots.name(key):<{w}}{scores.cv_mean[i]:>9.4f}"
                     + (f"{test:>9.4f}" if test is not None else f"{'-':>9}")
                     + f"{R[i]:>9.4f}{(scores.cv_mean[i] - R[i]) / s2:>+11.2f}"
                     + (f"{(test - R[i]) / s2:>+13.2f}" if test is not None else f"{'-':>13}"))
    for key, sq in test_sq.items():
        _, se = mean_and_se(sq)
        implied = np.sqrt(2.0) * s2 / np.sqrt(len(sq))
        lines.append(f"  test SE of {slots.name(key)}: sample {se:.4f} (sd of the {len(sq)} squared errors / "
                     f"sqrt(n_test)); implied by sigma, sqrt(2) sigma^2 / sqrt(n_test) = {implied:.4f} (the SE if the "
                     "errors were pure N(0, sigma^2) noise)")
    best = int(np.argmin(R))
    lines.append(f"  true leaderboard (R): " + " < ".join(slots.name(slots.keys[i]) for i in np.argsort(R))
                 + f"; CV picked {slots.name(slots.keys[int(np.argmin(scores.cv_mean))])}, the best in hindsight "
                 f"is {slots.name(slots.keys[best])}")
    return lines


def curve_lines(grid: GridScores, R_curve: np.ndarray, R_levels: dict) -> list:
    """Grid mode: the CV curve of Act 1 next to R(f_hat_{D,k}) for every k of the grid, k_hat against the best k."""
    s2 = sigma2()
    best = int(np.argmin(R_curve))
    lines = [f"  every k of the grid fitted on all of D: training error and 5-fold CV (our view) next to the oracle "
             f"error R(f_hat_{{D,k}}); sigma^2 = {s2:g}; the line: CV {grid.cv_mean[0]:.4f}, R {R_levels['ols_distance']:.4f}; "
             f"OLS log d: CV {grid.cv_mean[-1]:.4f}, R {R_levels['ols_log_distance']:.4f}",
             f"  {'k':>5}{'1/k':>8}{'train':>9}{'CV':>9}{'R':>9}{'(CV-R)/s2':>11}"]
    for j, k in enumerate(grid.grid):
        mark = ("   <- k_hat (minimum CV)" if k == grid.k_hat else "") + (
            "   <- minimum R, the best k in hindsight" if j == best else "")
        lines.append(f"  {k:>5}{1 / k:>8.3f}{grid.train[1 + j]:>9.4f}{grid.cv_mean[1 + j]:>9.4f}{R_curve[j]:>9.4f}"
                     f"{(grid.cv_mean[1 + j] - R_curve[j]) / s2:>+11.2f}{mark}")
    lines.append(f"  k_hat = {grid.k_hat} (R {R_curve[grid.k_hat_index]:.4f}); the best k in hindsight is "
                 f"{grid.grid[best]} (R {R_curve[best]:.4f}); CV at k_hat {grid.cv_mean[1 + grid.k_hat_index]:.4f} "
                 f"against its R: R - CV = {(R_curve[grid.k_hat_index] - grid.cv_mean[1 + grid.k_hat_index]) / s2:+.2f} "
                 f"sigma^2 on this dataset (the minimum of {len(grid.grid)} CV values tends to be optimistic, "
                 "R - CV > 0, on average: see the protocol below)")
    return lines


def bv_lines(bv: dict, slots: Slots, cfg: Config, protocol_check: float) -> list:
    s2, n = sigma2(), cfg.showcase.n
    log_d_level = 1.0 + 2.0 / n
    lines = [f"  R_bv = {cfg.n_bv} datasets of n = {n} (the D of the protocol's repetitions at n = {n}); averaged over "
             f"the {cfg.n_oracle} oracle points; in units of sigma^2 = {s2:g}",
             f"  {'candidate':<12}{'bias^2':>9}{'variance':>10}{'total':>9}{'reference':>11}{'var / (s2/k)':>14}"
             f"{'noise part':>12}{'design part':>13}"]
    for i, spec in enumerate(bv["specs"]):
        k = spec.k
        ref = log_d_level if spec.family == "ols_log_distance" else reference_level(spec)
        lines.append(f"  {spec.name:<12}{bv['bias2'][i] / s2:>9.3f}{bv['variance'][i] / s2:>10.3f}"
                     f"{bv['total'][i] / s2:>9.3f}"
                     + (f"{ref:>11.3f}" if ref is not None else f"{'-':>11}")
                     + (f"{bv['variance'][i] / (s2 / k):>14.3f}{bv['noise_part'][i] / s2:>12.3f}"
                        f"{bv['design'][i] / s2:>13.4f}" if k else f"{'-':>14}"))
    lines += [f"  references: k-NN large-n limit sigma^2 (1 + 1/k) (2 for k = 1, 1.2 for k = 5); OLS on log d "
              f"sigma^2 (1 + 2/n) = {log_d_level:.4f} at n = {n} (2 parameters, the bias of log d "
              "neglected); the line keeps its bias whatever n",
              "  k-NN variance / (sigma^2/k), measured: "
              + ", ".join(f"k = {bv['specs'][i].k}: {bv['variance'][i] / (s2 / bv['specs'][i].k):.3f}"
                          for i in bv["design"]),
              f"  identity mean (f_hat - f)^2 = bias^2 + variance (ddof = 0): max |difference| {rounded(bv['identity'])} "
              f"({'PASS' if bv['identity'] < 1e-12 else 'FAIL'})",
              f"  the same datasets as the protocol at n = {n}: mean R(f_hat_D) over the first repetitions agrees "
              f"with the protocol's to {rounded(protocol_check)} ({'PASS' if protocol_check < 1e-12 else 'FAIL'})"]
    if cfg.candidates == "grid":
        knn_rows = [i for i, spec in enumerate(bv["specs"]) if spec.family == "knn"]
        low = min(knn_rows, key=lambda i: bv["total"][i])
        lines.append(f"  the k-NN total sigma^2 + bias^2 + variance is smallest at k = {bv['specs'][low].k} (the "
                     f"decomposition at the fixed k = k_hat = {slots.k_hat} of the main folds is the middle bar)")
    return lines


def protocol_lines(summary: pd.DataFrame, slots: Slots, cfg: Config) -> list:
    base, full = PRIMARY[cfg.candidates]
    keys_b, keys_f = SET_KEYS[base], SET_KEYS[full]
    lines = [f"  K = {cfg.showcase.n_folds}, n_test = round(n / 3); R = {cfg.n_replications_small} repetitions up to "
             f"n = {cfg.small_n_up_to}, {cfg.n_replications} below n = {cfg.large_n_from}, "
             f"{cfg.n_replications_large} from n = {cfg.large_n_from}; errors in units of sigma^2",
             "  (the streams do not depend on R: the first 200 repetitions of every n are those of any other R)"]
    if cfg.candidates == "grid":
        lines.append("  grid mode: k_hat is chosen on each repetition's 5 folds, over the k grid of that n "
                     "(K_CANDIDATES with k <= n - ceil(n / 5))")
    lines.append(f"  {'n':>5}{'n_test':>7}{'R':>5}   wins among {len(keys_b)} ({' '.join(slot_tag(k) for k in keys_b)})"
                 f"   wins among {len(keys_f)} (+ {slot_tag(keys_f[-1])})")
    for _, row in summary.iterrows():
        w3 = " ".join(f"{row[f'share_{base}_{k}']:>5.0%}" for k in keys_b)
        w4 = " ".join(f"{row[f'share_{full}_{k}']:>5.0%}" for k in keys_f)
        lines.append(f"  {int(row.n):>5}{int(row.n_test):>7}{int(row.replications):>5}   {w3:<30}{w4}")
    lines += ["", "  expected generalisation error of each candidate (mean of R(f_hat_D) over repetitions, SE):",
              f"  {'n':>5}" + "".join(f"{slot_tag(k):>16}" for k in keys_f)]
    for _, row in summary.iterrows():
        lines.append(f"  {int(row.n):>5}" + "".join(f"{row[f'R_{k}_mean']:>9.3f} ({row[f'R_{k}_se']:.3f})"
                                                     for k in keys_f))
    lines += ["", "  the winner: R(f_hat_D) - its CV score (optimism of the reported CV) and R(f_hat_D) - its test "
              "error, mean (SE):",
              f"  {'n':>5}{f'{len(keys_b)}: R - CV':>18}{f'{len(keys_b)}: R - test':>18}{f'{len(keys_b)}: R':>9}"
              f"{f'{len(keys_f)}: R - CV':>18}{f'{len(keys_f)}: R - test':>18}{f'{len(keys_f)}: R':>9}"]
    for _, row in summary.iterrows():
        cells = []
        for name in (base, full):
            cells += [f"{row[f'optimism_cv_{name}_mean']:>+10.3f} ({row[f'optimism_cv_{name}_se']:.3f})",
                      f"{row[f'optimism_test_{name}_mean']:>+10.3f} ({row[f'optimism_test_{name}_se']:.3f})",
                      f"{row[f'R_winner_{name}_mean']:>9.3f}"]
        lines.append(f"  {int(row.n):>5}" + "".join(cells))
    if cfg.candidates == "grid":
        lines += ["", "  k_hat over the repetitions: median (10-90 %), the grid of each n:",
                  f"  {'n':>5}{'largest k':>11}{'k_hat':>18}"]
        for _, row in summary.iterrows():
            lines.append(f"  {int(row.n):>5}{showcase_k_grid(int(row.n), cfg.showcase.n_folds)[-1]:>11}"
                         f"{row.k_hat_median:>10g} ({row.k_hat_p10:g}-{row.k_hat_p90:g})")
    return lines


def comparison_lines(summary: pd.DataFrame, cv_consistency: tuple) -> list:
    """Grid mode: the optimism of the winner's CV score, R(f_hat_D) - CV, of the grid candidates next to the three-candidate version."""
    lines = ["  the optimism of the winner's CV score, mean (SE) of R(f_hat_D) - CV in units of sigma^2: the "
             "three-candidate version (OLS d, k = 1, k = 5; + OLS log d) next to the grid version (OLS d, k-NN(k_hat); "
             "+ OLS log d), the same datasets and folds:",
             f"  {'n':>5}{'three: line,k=1,k=5':>24}{'grid: line, k-NN(k_hat)':>26}{'four: + log d':>20}"
             f"{'grid: + log d':>20}"]
    for _, row in summary.iterrows():
        cells = [f"{row[f'optimism_cv_{name}_mean']:>+8.3f} ({row[f'optimism_cv_{name}_se']:.3f})"
                 for name in ("three", "pair", "four", "triple")]
        lines.append(f"  {int(row.n):>5}{cells[0]:>24}{cells[1]:>26}{cells[2]:>20}{cells[3]:>20}")
    lines += ["  the same for the test error, R(f_hat_D) - test (mean, SE): see the CSV (optimism_test_<set>_mean / _se)",
              "  expected error of the winner R(f_hat_D) / sigma^2 (mean): " + "; ".join(
                  f"n = {int(row.n)}: three {row.R_winner_three_mean:.3f}, grid {row.R_winner_pair_mean:.3f}, "
                  f"four {row.R_winner_four_mean:.3f}, grid + log d {row.R_winner_triple_mean:.3f}"
                  for _, row in summary.iterrows())]
    return lines


def scan_lines(summary: pd.DataFrame) -> list:
    """Comparison with the preliminary scan; large differences flagged (not tuned away)."""
    by_n = summary.set_index("n")
    lines, flags = ["  (scan: 10-fold CV, test 100; these settings differ, so some difference is expected)"], 0
    for n, ref in SCAN_EXPECTED.items():
        if n not in by_n.index:
            continue
        cells = []
        for key, value in ref.items():
            ours, se = by_n.loc[n, f"R_{key}_mean"], by_n.loc[n, f"R_{key}_se"]
            flag = abs(ours - value) > TOLERANCE_ERROR
            flags += flag
            cells.append(f"{SHOWCASE_TAGS[key]} {ours:.2f} +- {se:.2f} (scan {value:.2f})"
                         + (f" LARGE, {abs(ours - value) / se:.1f} SE" if flag else ""))
        lines.append(f"  expected error / sigma^2, n = {n}: " + ", ".join(cells))
    for name, n, key, value in SCAN_WINS:
        if n in by_n.index:
            ours = by_n.loc[n, f"share_{name}_{key}"]
            flag = abs(ours - value) > TOLERANCE_SHARE
            flags += flag
            lines.append(f"  share won by {make_slots('three').name(key)} among the {name}, n = {n}: {ours:.0%} (scan about "
                         f"{value:.0%}){' LARGE' if flag else ''}")
    for n, value in SCAN_OPTIMISM.items():
        if n in by_n.index:
            ours, se = by_n.loc[n, "optimism_cv_three_mean"], by_n.loc[n, "optimism_cv_three_se"]
            ours4, se4 = by_n.loc[n, "optimism_cv_four_mean"], by_n.loc[n, "optimism_cv_four_se"]
            flag = abs(ours - value) > TOLERANCE_ERROR and abs(ours4 - value) > TOLERANCE_ERROR
            flags += flag
            lines.append(f"  optimism of the winner's CV / sigma^2, n = {n}: {ours:+.2f} +- {se:.2f} (three), "
                         f"{ours4:+.2f} +- {se4:.2f} (four) (scan about {value:.1f}){' LARGE' if flag else ''}")
    lines.append(f"  large differences (beyond {TOLERANCE_ERROR} sigma^2 or {TOLERANCE_SHARE:.0%}): {flags}")
    return lines


def estimates_lines(estimates: dict, noise_sq: np.ndarray, n_test: int, slots: Slots, key: str = KNN_HAT) -> list:
    """Report of reveal_estimates: the four numbers, (estimate - R) / sigma^2, the test SE, the noise of D_test."""
    s2 = sigma2()
    truth = estimates["truth"][0]
    lines = [f"  {slots.name(key)} fitted on all of D; sigma^2 = {s2:g} (min/km)^2"
             + (" (the protocol rerun with log x in the candidate list: D_test used twice in reality)"
                if key == "ols_log_distance" else ""),
             f"  {'estimate':<24}{'value':>9}{'SE':>9}{'(est - R) / s2':>16}"]
    for name, label in (("training", "training error"), ("validation", "validation (5-fold CV)"),
                        ("test", f"test (n_test = {n_test})")):
        value, se = estimates[name]
        lines.append(f"  {label:<24}{value:>9.4f}{(f'{se:.4f}' if np.isfinite(se) else ''):>9}"
                     f"{(value - truth) / s2:>+16.2f}")
    lines.append(f"  {'truth R(f_hat_D)':<24}{truth:>9.4f}{'':>9}{0.0:>16.2f}")
    sample_se = estimates["test"][1]
    implied = np.sqrt(2.0) * s2 / np.sqrt(n_test)
    lines += [f"  test SE: sample {sample_se:.4f} (sd of the {n_test} squared errors / sqrt(n_test)); implied by sigma, "
              f"sqrt(2) sigma^2 / sqrt(n_test) = {implied:.4f} (the SE if the errors were pure N(0, sigma^2) noise)",
              f"  the noise of the {n_test} test points: mean squared noise {float(np.mean(noise_sq)):.4f} against "
              f"sigma^2 = {s2:g} (expected about 0.026); the test error is the squared noise plus the "
              "squared estimation error, so a test set with little noise reads low"]
    return lines


def curve_reveal_lines(grid: GridScores, truth: dict, cfg: Config) -> list:
    """Report of reveal_curve: per k CV, R and the expected error (n = size of D), and which of R / expected CV follows."""
    s2 = sigma2()
    cv = grid.cv_mean[grid.knn_columns]
    lines = [f"  every k of the grid, fitted on all of D (R) or on {cfg.n_bv} datasets of the same size (expected "
             f"error); sigma^2 = {s2:g}; k shown on the figure: k <= {cfg.curve_k_max}",
             f"  {'k':>5}{'CV':>9}{'R':>9}{'expected':>10}{'(CV-R)/s2':>11}{'(CV-exp)/s2':>13}"]
    for j, k in enumerate(grid.grid):
        mark = "   <- k_hat" if k == grid.k_hat else ""
        lines.append(f"  {k:>5}{cv[j]:>9.4f}{truth['R'][j]:>9.4f}{truth['expected'][j]:>10.4f}"
                     f"{(cv[j] - truth['R'][j]) / s2:>+11.2f}{(cv[j] - truth['expected'][j]) / s2:>+13.2f}{mark}")
    lines.append(f"  {'line':>5}{grid.cv_mean[0]:>9.4f}{truth['R_line']:>9.4f}{truth['expected_line']:>10.4f}"
                 f"{(grid.cv_mean[0] - truth['R_line']) / s2:>+11.2f}"
                 f"{(grid.cv_mean[0] - truth['expected_line']) / s2:>+13.2f}   (OLS on x)")
    shown = np.array([k <= cfg.curve_k_max for k in grid.grid])
    for label, mask in (("the whole grid", np.ones(len(grid.grid), dtype=bool)), (f"k <= {cfg.curve_k_max}", shown)):
        to_r = float(np.mean(np.abs(cv - truth["R"])[mask]))
        to_e = float(np.mean(np.abs(cv - truth["expected"])[mask]))
        if abs(to_e - to_r) < 0.05 * max(to_e, to_r):
            verdict = (f"a tie (the two differ by {abs(to_e - to_r):.4f}, under 5 %): the CV curve follows "
                       + ("the expected error" if to_e < to_r else "R") + " marginally more closely")
        elif to_e < to_r:
            verdict = ("the CV curve follows the expected error more closely (ESL 7.12: CV estimates the expected "
                       "error better than the error of the one fitted function)")
        else:
            verdict = ("NOT as expected: the CV curve follows R (the error of the function fitted on our D) more "
                       "closely than the expected error")
        lines.append(f"  mean |CV - R| = {to_r:.4f}, mean |CV - expected| = {to_e:.4f} over {label} "
                     f"({to_r / s2:.2f} and {to_e / s2:.2f} sigma^2): {verdict}")
    best_r, best_e = grid.grid[int(np.argmin(truth["R"]))], grid.grid[int(np.argmin(truth["expected"]))]
    lines.append(f"  minimum of R at k = {best_r}, of the expected error at k = {best_e}, of CV at k_hat = {grid.k_hat}")
    return lines


def pair_lines(summary: pd.DataFrame, cfg: Config) -> list:
    """Report of reveal_learning / reveal_khat / reveal_optimism: the protocol tables of the pair."""
    lines = [f"  K = {cfg.showcase.n_folds}, n_test = round(n / 3); R = {cfg.n_replications_small} repetitions up to "
             f"n = {cfg.small_n_up_to}, {cfg.n_replications} below n = {cfg.large_n_from}, "
             f"{cfg.n_replications_large} from n = {cfg.large_n_from}; errors in units of sigma^2; k_hat is chosen on "
             "each repetition's 5 folds, over the k grid of that n (K_CANDIDATES with k <= n - ceil(n / 5))",
             "  (the streams do not depend on R: the first 200 repetitions of every n are those of any other R)",
             "", "  expected generalisation error (mean of R(f_hat_D) over the repetitions, SE) and the share of "
             "repetitions won by each (winner of the pair = minimum CV):",
             f"  {'n':>5}{'n_test':>7}{'R':>5}{'line':>16}{'k-NN(k_hat)':>16}{'line wins':>11}{'k-NN wins':>11}"]
    for _, row in summary.iterrows():
        lines.append(f"  {int(row.n):>5}{int(row.n_test):>7}{int(row.replications):>5}"
                     f"{row.R_ols_distance_mean:>9.3f} ({row.R_ols_distance_se:.3f})"
                     f"{row.R_knn_hat_mean:>9.3f} ({row.R_knn_hat_se:.3f})"
                     f"{row.share_pair_ols_distance:>11.0%}{row.share_pair_knn_hat:>11.0%}")
    lines += ["", "  k_hat over the repetitions: median (10-90 %), the grid of each n:",
              f"  {'n':>5}{'largest k':>11}{'k_hat':>18}"]
    for _, row in summary.iterrows():
        lines.append(f"  {int(row.n):>5}{showcase_k_grid(int(row.n), cfg.showcase.n_folds)[-1]:>11}"
                     f"{row.k_hat_median:>10g} ({row.k_hat_p10:g}-{row.k_hat_p90:g})")
    lines += ["", "  the cost of choosing: for the winner of the pair, R(f_hat_D) - its CV score and R(f_hat_D) - its "
              "test error, mean (SE), and R of the winner:",
              f"  {'n':>5}{'R - CV':>18}{'R - test':>18}{'R of winner':>13}"]
    for _, row in summary.iterrows():
        lines.append(f"  {int(row.n):>5}{row.optimism_cv_pair_mean:>+10.3f} ({row.optimism_cv_pair_se:.3f})"
                     f"{row.optimism_test_pair_mean:>+10.3f} ({row.optimism_test_pair_se:.3f})"
                     f"{row.R_winner_pair_mean:>13.3f}")
    return lines


def bridge_lines(bridge: dict, n: int) -> list:
    s2 = sigma2()
    return [f"  OLS on log x fitted on our D (not part of the main story): R(f_hat_D) = {bridge['R']:.4f} "
            f"({bridge['R'] / s2:.3f} sigma^2; expected about 0.043), its 5-fold CV = {bridge['cv']:.4f} (expected "
            f"about 0.049), its expected generalisation error at n = {n} over {bridge['n_datasets']} datasets = "
            f"{bridge['expected'] / s2:.3f} sigma^2 (+- {bridge['expected_se'] / s2:.3f}; about 1.03)"]


def test_typicality(setup: ShowcaseSetup, cfg: Config, oracle: tuple, ours: tuple) -> list:
    """
    Rows (dataset, k_hat, test, R) of k-NN(k_hat) on the next n_typicality datasets (the typicality check of
    L8_showcase.py): the CV-chosen k-NN fitted on D, its test error on D_test and its R(f_hat_D).
    """
    rows = [dict(dataset=setup.dataset_index, k_hat=ours[0], test=ours[1], R=ours[2])]
    for i in range(1, cfg.n_typicality + 1):
        index = setup.dataset_index + i
        observed = showcase_data(setup, index)
        slots, _, grid = mode_scores(observed, showcase_folds(setup, index), setup, "grid")
        test = float(np.mean(assess_on_test(observed, [KNN_HAT], slots)[KNN_HAT]))
        R = float(oracle_mse(predict_candidates((slots.spec(KNN_HAT),), observed.distance, observed.pace, oracle[0])[0],
                             oracle[1], SelectionSetup().noise_sd))
        rows.append(dict(dataset=index, k_hat=grid.k_hat, test=test, R=R))
    return rows


def typicality_lines(rows: list) -> list:
    s2 = sigma2()
    ours, others = rows[0], rows[1:]
    gap = np.array([(r["test"] - r["R"]) / s2 for r in others])
    ours_gap = (ours["test"] - ours["R"]) / s2
    further = int(np.sum(np.abs(gap) > abs(ours_gap)))
    lines = [f"  k-NN(k_hat) on the next {len(others)} datasets: test error - R(f_hat_D), in sigma^2 units",
             f"  {'dataset':>8}{'k_hat':>7}{'test':>9}{'R':>9}{'(test-R)/s2':>13}"]
    for r in rows:
        lines.append(f"  {r['dataset']:>8}{r['k_hat']:>7}{r['test']:>9.4f}{r['R']:>9.4f}{(r['test'] - r['R']) / s2:>+13.2f}"
                     + ("   <- ours" if r is ours else ""))
    lines.append(f"  ours: {ours_gap:+.2f} sigma^2; the others: mean {gap.mean():+.2f}, sd {gap.std(ddof=1):.2f}; the "
                 f"test error is further from R than ours on {further} of {len(others)} datasets")
    return lines


FAMILIES = {"reveal_fit", "reveal_data", "reveal_fits", "reveal_estimates", "reveal_curve", "reveal_learning", "reveal_khat", "reveal_optimism"}
THREE_CANDIDATE_FAMILIES = {"scores", "fits", "cv_curve", "bv_curve", "bias_variance", "wins", "learning_legacy",
                            "optimism_legacy"}
NEEDS_THREE_CANDIDATE_PROTOCOL = {"wins", "learning_legacy", "optimism_legacy"}


def reference_signatures(grid: GridScores, observed, slots: Slots, test_sq: dict, cfg: Config) -> OverlayCheck:
    """
    The axes of the Act 1 figures to overlay, drawn with the shared Act 1 code and L8_showcase.py's own settings
    (the Act 1 curve with the layers of ACT1_CURVE; the Act 1 scoreboard with its CV layer), recorded in a separate
    OverlayCheck: the reveal figures are compared with them (rectangle on the canvas and the limits).
    """
    reference = OverlayCheck()
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    draw_quest_curve(ax, grid, ACT1_CURVE, CURVE_K_MAX, CURVE_Y_LIMITS, CURVE_FIT_KS)
    reference.record("curve", "Act 1 curve", fig)
    plt.close(fig)
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    draw_scoreboard(ax, grid.slot_scores(), slots, dict(show_cv=True), test_sq, cfg.showcase.score_limits)
    ax.yaxis.set_major_locator(MultipleLocator(0.02))
    reference.record("estimates", "Act 1 scoreboard", fig)
    plt.close(fig)
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)       # the Act 1 fits figure (L8_showcase.py plot_fits)
    ax.scatter(observed.distance, observed.pace, **D_POINT_KWARGS)
    draw_fits(ax, observed, FITS_KEYS, fit_grid(observed), slots)
    pace_axes(ax, cfg.showcase)
    reference.record("pace", "Act 1 fits", fig)
    plt.close(fig)
    return reference


def overlay_vs_act1(reference: OverlayCheck) -> tuple:
    """(lines, ok): the reveal curve PDFs against the Act 1 curve (all of the signature), the estimates PDFs against
    the Act 1 scoreboard (canvas rectangle, y limits and scale; the x axis differs by design: four categories)."""
    lines, ok = [], True
    for family, parts in (("curve", slice(None)), ("pace", slice(None)), ("estimates", None)):
        if family not in OVERLAY.families:
            continue
        ref = reference.families[family][0][1]
        for name, signature in OVERLAY.families[family]:
            same = (signature == ref) if parts is not None else (signature[0] == ref[0] and signature[2] == ref[2]
                                                                 and signature[4] == ref[4])
            ok &= same
            lines.append(f"  {name}: {'PASS' if same else 'FAIL'}")
        lines.append(f"  (Act 1 {family} reference: axes (x0, y0, w, h) cm, xlim, ylim, scales = {ref})")
    return lines, ok


def main(cfg: Config = CONFIG) -> None:
    start = time.perf_counter()
    if cfg.candidates not in SHOWCASE_MODES:
        raise ValueError(f"candidates must be one of {SHOWCASE_MODES}, not {cfg.candidates!r}.")
    plot = set(cfg.figures)
    unknown = plot - FAMILIES - THREE_CANDIDATE_FAMILIES
    if unknown:
        raise ValueError(f"unknown figure families {sorted(unknown)}; use some of {sorted(FAMILIES | THREE_CANDIDATE_FAMILIES)}.")
    if cfg.candidates != "grid" and (plot & FAMILIES or not cfg.three_candidate_protocol):
        raise ValueError('candidates = "three" is for the three-candidate families only, with three_candidate_protocol = True.')
    if plot & NEEDS_THREE_CANDIDATE_PROTOCOL and not cfg.three_candidate_protocol:
        raise ValueError(f"{sorted(plot & NEEDS_THREE_CANDIDATE_PROTOCOL)} need three_candidate_protocol = True.")
    if KNN_HAT not in cfg.assess and cfg.candidates == "grid":
        raise ValueError('Config.assess must contain "knn_hat" (the reveal assesses k-NN(k_hat), as L8_showcase.py).')
    apply_style()
    apply_showcase_style()                # tick labels at 8 pt
    OVERLAY.families.clear()
    plt.rcParams["figure.max_open_warning"] = 0
    setup, s2 = cfg.showcase, sigma2()
    noise_sd = SelectionSetup().noise_sd
    runner_config = SelectionSetup().runner_config()
    oracle = draw_oracle(SelectionSetup(n_oracle=cfg.n_oracle), oracle_rng(setup.random_seed))

    # The dataset, folds, scores and assessment of L8_showcase.py, and R of every candidate fitted on D.
    observed = showcase_data(setup)
    slots, scores, grid = mode_scores(observed, showcase_folds(setup), setup, cfg.candidates)
    test_sq = assess_on_test(observed, cfg.assess, slots)
    R = oracle_mse(predict_candidates(slots.specs, observed.distance, observed.pace, oracle[0]), oracle[1], noise_sd)
    truth = estimates = bridge = None
    if grid is not None:                  # R of the line, of k-NN for every k of the grid and of OLS log x on D
        R_all = oracle_mse(predict_candidates(grid.specs, observed.distance, observed.pace, oracle[0]), oracle[1],
                           noise_sd)
        R_curve = R_all[grid.knn_columns]
        R_levels = {"ols_distance": float(R_all[0]), "ols_log_distance": float(R_all[-1])}
        i_hat = slots.keys.index(KNN_HAT)
        # the noise of the test points: D_test opened by the oracle only, to compare with sigma^2 (report only)
        distance_test, pace_test = observed.test.open("oracle: the noise of the test points (report only)")
        noise_sq = (pace_test - true_pace(distance_test, runner_config)) ** 2
        missing = [key for key in cfg.estimates_keys if key not in slots.keys]
        if missing or KNN_HAT not in cfg.estimates_keys:
            raise ValueError(f"estimates_keys must contain knn_hat and slots of the grid mode {list(slots.keys)}.")
        test_est = assess_on_test(observed, cfg.estimates_keys, slots)    # the oracle's own (logged) opening
        estimates_all = {}
        for key in cfg.estimates_keys:    # one set of four estimates per key
            i = slots.keys.index(key)
            estimates_all[key] = dict(training=(float(scores.train[i]), np.nan),
                                      validation=(float(scores.cv_mean[i]), float(scores.cv_se[i])),
                                      test=mean_and_se(test_est[key]), truth=(float(R[i]), np.nan))
        estimates = estimates_all[KNN_HAT]

    # The protocol repeated, then the expected generalisation errors at the size of D (and, three-candidate, the decomposition).
    reps, cv_consistency, cv_consistency_grid = simulate_protocol(oracle, cfg)
    summary = summarise_protocol(reps, cfg)
    bv_specs = SHOWCASE_FOUR if grid is None else grid_specs(grid.grid)
    bv = bias_variance(oracle, cfg, bv_specs)
    shared_reps = min(cfg.n_bv, replications_for(setup.n, cfg))
    if grid is not None:
        R_each = bv["R_each"]
        truth = dict(R=R_curve, R_line=R_levels["ols_distance"], expected=R_each[:, grid.knn_columns].mean(axis=0),
                     expected_se=R_each[:, grid.knn_columns].std(axis=0, ddof=1) / np.sqrt(len(R_each)),
                     expected_line=float(R_each[:, 0].mean()))
        bridge = dict(R=R_levels["ols_log_distance"], cv=float(grid.cv_mean[-1]),
                      expected=float(R_each[:, -1].mean()),
                      expected_se=float(R_each[:, -1].std(ddof=1) / np.sqrt(len(R_each))), n_datasets=len(R_each))
    if setup.n in cfg.n_values:           # the first repetitions of the protocol are the bias-variance datasets
        protocol_R = reps[reps.n == setup.n].sort_values("r")[[f"R_{k}" for k in r_keys(cfg)[:1]]].to_numpy()[:, 0]
        column = 0 if grid is not None else bv_index(bv, slots, r_keys(cfg)[0])
        protocol_check = float(np.max(np.abs(protocol_R[:shared_reps] - bv["R_each"][:shared_reps, column])))
    else:
        protocol_check = float("nan")

    warnings_, on_axis_checks, mark_checks, reference = [], [], [], None
    fit_ks = cfg.fit_ks if cfg.fit_ks is not None else (1, grid.k_hat, 50) if grid is not None else ()
    if grid is not None and plot & {"reveal_curve", "reveal_estimates", "reveal_fits", "reveal_data", "reveal_fit"}:
        reference = reference_signatures(grid, observed, slots, test_sq, cfg)
    if "reveal_fit" in plot:
        for layers in cfg.fit_layers:
            warnings_ += plot_reveal_fit(observed, slots, layers, cfg)
    if "reveal_data" in plot:
        for layers in cfg.data_layers:
            warnings_ += plot_reveal_data(observed, layers, cfg)
    if "reveal_fits" in plot:
        for layers in cfg.fits_layers:
            warnings_ += plot_reveal_fits_layers(observed, slots, layers, cfg)
    if "reveal_estimates" in plot:
        for key in cfg.estimates_keys:
            for layers in cfg.estimates_layers:
                warnings_ += plot_reveal_estimates(estimates_all[key], slots, layers, cfg, key)
    if "reveal_curve" in plot:
        for layers in cfg.curve_layers:
            found, check, marks = plot_reveal_curve(grid, truth, layers, cfg, fit_ks)
            warnings_ += found
            on_axis_checks.append(check)
            mark_checks.append(marks)
    if "reveal_learning" in plot:
        warnings_ += plot_reveal_learning(summary, slots, cfg)
    if "reveal_khat" in plot:
        warnings_ += plot_reveal_khat(summary, slots, cfg)
    if "reveal_optimism" in plot:
        warnings_ += plot_reveal_optimism(summary, cfg)
    # the three-candidate families
    fit_sets = cfg.fit_sets if cfg.fit_sets is not None else FIT_SETS[cfg.candidates]
    bv_sets = cfg.bv_sets if cfg.bv_sets is not None else [slots.n_base, slots.n_slots]
    if "cv_curve" in plot and grid is not None:
        for layers in cfg.three_candidate_curve_layers:
            warnings_ += plot_reveal_cv_curve(grid, R_curve, R_levels, layers, cfg)
    if "scores" in plot:
        for layers in cfg.figure_set:
            warnings_ += plot_reveal_scores(scores, slots, test_sq, R, layers, cfg)
    if "fits" in plot:
        for keys in fit_sets:
            warnings_ += plot_reveal_fits(observed, keys, slots, cfg)
    if "bv_curve" in plot and grid is not None:
        for layers in cfg.bv_curve_layers:
            warnings_ += plot_bv_curve(bv, layers, cfg)
    if "bias_variance" in plot:
        for n_shown in bv_sets:
            warnings_ += plot_bias_variance(bv, slots, n_shown, cfg)
    if "wins" in plot:
        for name in PRIMARY[cfg.candidates]:
            warnings_ += plot_wins(summary, name, slots, cfg)
    if "learning_legacy" in plot:
        warnings_ += plot_learning_three_candidate(summary, slots, cfg)
    if "optimism_legacy" in plot:
        warnings_ += plot_optimism_three_candidate(summary, cfg)

    typical = (test_typicality(setup, cfg, oracle, (grid.k_hat, estimates["test"][0], estimates["truth"][0]))
               if grid is not None else None)
    overlay_lines, overlay_ok = (overlay_vs_act1(reference) if reference is not None else ([], True))
    axis_ok = all(not c["problems"] for c in on_axis_checks + mark_checks)

    new_streams = {
        "dataset": [[setup.random_seed, setup.dataset_index, 0]],
        "main folds": [[setup.random_seed, setup.dataset_index, 1]],
        "protocol data": [showcase_seed(setup.random_seed, PROTOCOL_INDEX, n, r, DATA_STREAM)
                          for n in cfg.n_values for r in range(replications_for(n, cfg))],
        "protocol folds": [showcase_seed(setup.random_seed, PROTOCOL_INDEX, n, r, FOLD_STREAM)
                           for n in cfg.n_values for r in range(replications_for(n, cfg))],
        "expected-error datasets": [showcase_seed(setup.random_seed, PROTOCOL_INDEX, setup.n, r, DATA_STREAM)
                                    for r in range(cfg.n_bv)],
        "typicality datasets and folds": [[setup.random_seed, setup.dataset_index + i, stream]
                                          for i in range(1, cfg.n_typicality + 1) for stream in (0, 1)],
    }
    seeds = seed_collisions(new_streams, setup.random_seed, shared={
        "dataset": "as in L8_showcase.py", "main folds": "as in L8_showcase.py",
        "expected-error datasets": f"by design the protocol data streams at n = {setup.n} for r < "
                                   f"{replications_for(setup.n, cfg)}, new streams beyond",
        "typicality datasets and folds": "as in L8_showcase.py's typicality check (datasets "
                                         f"{setup.dataset_index + 1}-{setup.dataset_index + cfg.n_typicality} of seed "
                                         f"{setup.random_seed}, data and folds)"})
    check_lines = [
        f"  the expected-error datasets are the protocol's at n = {setup.n}: R of the line over the first "
        f"{shared_reps} repetitions agrees to {rounded(protocol_check)} ({'PASS' if protocol_check < 1e-12 else 'FAIL'})",
        f"  identity mean (f_hat - f)^2 = bias^2 + variance (ddof = 0): max |difference| {rounded(bv['identity'])} "
        f"({'PASS' if bv['identity'] < 1e-12 else 'FAIL'})"]
    if cfg.three_candidate_protocol or cfg.candidates == "three":
        check_lines.append(f"  the CV of the three equals the first three columns of the four's (same folds), every "
                           f"repetition: max |difference| {cv_consistency:.1e} "
                           f"({'PASS' if cv_consistency == 0 else 'FAIL'})")
    if cv_consistency_grid is not None:
        check_lines.append(f"  the CV of the pair equals the first two columns of the triple's (same folds, same "
                           f"k_hat), every repetition: max |difference| {cv_consistency_grid:.1e} "
                           f"({'PASS' if cv_consistency_grid == 0 else 'FAIL'})")
    lines = [
        "=== L8 showcase, Act 2: the reveal (ORACLE VIEW: uses the true f, which is unknown in practice) ===",
        f"  dataset, folds : as L8_showcase.py: ShowcaseSetup {setup}",
        *([f"  candidates     : grid mode (OLS on x; k-NN with k chosen by CV on the grid {list(grid.grid)}, "
           f"k_hat = {grid.k_hat} on the main folds)"] if grid is not None else []),
        f"  assessed       : {', '.join(cfg.assess)} (as in L8_showcase.py)",
        f"  figures        : {sorted(plot)}",
        f"  oracle         : sigma = {noise_sd:g} min/km; R(f_hat_D) = sigma^2 + mean (f_hat_D - f)^2 over "
        f"n_oracle = {cfg.n_oracle} points, default_rng([{setup.random_seed}, 999999])",
        f"  protocol       : n in {cfg.n_values}; data default_rng([{setup.random_seed}, 8, n, r, 0, 8]), folds "
        f"default_rng([{setup.random_seed}, 8, n, r, 1, 8])",
        f"  figure         : PDF, {L6_FIGSIZE_CM[0]:g} x {L6_FIGSIZE_CM[1]:g} cm canvas, fixed margins "
        f"{L6_MARGINS_CM}; units {cfg.units}"
        f"{'; minimal (' + ('tick numbers only' if cfg.keep_tick_labels else 'no text') + ')' if cfg.minimal else ''}",
        "",
        "--- checks ---",
        *check_lines,
        "  new random streams (compared by generator state with the streams of the other L7 / L8 scripts):",
        *seeds[0],
        *([""] + ["--- the datapoints against f +- sigma (reveal_data) ---"] + data_noise_lines(observed)
          if grid is not None else []),
        *([""] + ["--- how good were our estimates? (reveal_estimates) ---"]
          + [line for i, key in enumerate(cfg.estimates_keys)
             for line in ([""] if i else []) + estimates_lines(estimates_all[key], noise_sq, len(pace_test), slots, key)]
          if grid is not None else []),
        *([""] + ["--- the CV curve against the truth (reveal_curve) ---"] + curve_reveal_lines(grid, truth, cfg)
          if grid is not None else []),
        "",
        "--- what if we had more data? the protocol repeated (reveal_learning, reveal_khat, reveal_optimism) ---",
        *(pair_lines(summary, cfg) if grid is not None else []),
        *([""] + ["--- the bridge: OLS on log x (one number, no figure) ---"] + bridge_lines(bridge, setup.n)
          if grid is not None else []),
        *([""] + [f"--- is the test set typical? k-NN(k_hat) on the next {cfg.n_typicality} datasets (no figure) ---"]
          + typicality_lines(typical) if typical else []),
    ]
    if plot & THREE_CANDIDATE_FAMILIES or cfg.three_candidate_protocol:
        lines += ["", "=== three-candidate sections (the three-candidate / log d protocol) ===",
                  f"--- step 9: each candidate fitted on all of D ---", *reveal_lines(scores, slots, test_sq, R),
                  *([""] + curve_lines(grid, R_curve, R_levels) if grid is not None else []),
                  "", f"--- step 10: the decomposition at n = {setup.n}: sigma^2 + bias^2 + variance ---",
                  *bv_lines(bv, slots, cfg, protocol_check)]
        if cfg.three_candidate_protocol:
            lines += ["", "--- step 11: the protocol repeated, the sets of the three-candidate protocol ---",
                      *protocol_lines(summary, slots, cfg)]
            if grid is not None:
                lines += ["", "--- grid against three candidates: the optimism of the winner's CV score ---",
                          *comparison_lines(summary, cv_consistency_grid), "",
                          "--- comparison with the preliminary scan (the three-candidate protocol) ---",
                          *scan_lines(summary)]
    lines += [
        "",
        "--- overlay check against Act 1 (L8_showcase.py): the curve, fits and data PDFs share all the axes of the Act "
        "1 curve, fits and data figures (canvas, rectangle, limits, scales); the estimates PDFs the canvas, rectangle and y axis of the Act 1 "
        "scoreboard (their x axis has four categories) ---",
        *(overlay_lines or ["  nothing to compare (no reveal_curve, reveal_fit, reveal_fits, reveal_data or reveal_estimates figure)"]),
        *OVERLAY.lines(show=()),
        f"  verdict: {'PASS' if overlay_ok and OVERLAY.ok() else 'FAIL'}",
        "",
        "--- the points on the y axis (reveal_curve): x = the left x limit, clip_on False, above the spine ---",
        *[f"  {c['name']}: {c['n']} artist(s): {'PASS' if not c['problems'] else 'FAIL ' + str(c['problems'])}"
          for c in on_axis_checks],
        "",
        f"--- the marked k (reveal_curve, show_marks): k = {list(fit_ks)}; each dot's x must equal 1/k ---",
        *[f"  {c['name']}: {c['n']} dot(s): {'PASS' if not c['problems'] else 'FAIL ' + str(c['problems'])}"
          for c in mark_checks],
        "",
        "  figure warnings: " + ("; ".join(warnings_) if warnings_ else "none"),
    ]
    tables = []
    if grid is not None:
        for key in cfg.estimates_keys:
            tables.append(pd.DataFrame(dict(
                table="reveal", candidate=key, estimate=list(ESTIMATE_NAMES),
                value=[estimates_all[key][name][0] for name in ESTIMATE_NAMES],
                se=[estimates_all[key][name][1] for name in ESTIMATE_NAMES])))
        names = [spec.key for spec in grid.specs]
        tables.append(pd.DataFrame(dict(
            table="cv_curve", candidate=names, k=[np.nan, *grid.grid, np.nan], train=grid.train, cv_mean=grid.cv_mean,
            cv_se=grid.cv_se, R=R_all,
            expected=[truth["expected_line"], *truth["expected"], bridge["expected"]],
            expected_se=[np.nan, *truth["expected_se"], bridge["expected_se"]])))
        tables.append(pd.DataFrame(dict(table="typicality", dataset=[r["dataset"] for r in typical],
                                        k_hat=[r["k_hat"] for r in typical], test_mse=[r["test"] for r in typical],
                                        R=[r["R"] for r in typical])))
    tables.append(pd.DataFrame(dict(table="bias_variance", candidate=[spec.key for spec in bv["specs"]], n=setup.n,
                                    bias2=bv["bias2"], variance=bv["variance"], total=bv["total"])))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([*tables, summary]).to_csv(cfg.out_dir / f"{stem(cfg)}.csv", index=False, float_format="%.6g")
    reps.to_csv(cfg.out_dir / f"{stem(cfg)}_replications.csv", index=False, float_format="%.6g")
    text = "\n".join(lines) + "\n"
    print(text)
    (cfg.out_dir / f"{stem(cfg)}.txt").write_text(text)
    print(f"Saved tables and report to {cfg.out_dir / stem(cfg)}{{.csv,_replications.csv,.txt}}")
    print(f"Runtime: {time.perf_counter() - start:.1f} s")
    if not seeds[1]:
        raise RuntimeError("a new random stream coincides with an existing one: see the report.")
    if not (OVERLAY.ok() and overlay_ok):
        raise RuntimeError("the reveal figures do not overlay the Act 1 ones: see the report.")
    if not axis_ok:
        raise RuntimeError("a point of the reveal curve is not on the y axis: see the report.")
    plt.show()


if __name__ == "__main__":
    main()
