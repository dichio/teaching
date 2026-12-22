"""
Lecture 9, slides 11-16 and 22 (basis functions, regression example; slide
12's figure is reused on Lecture 10, slide 4): pace against age on the
runner age data, fitted by least squares on three bases (steps,
polynomials, Gaussian bumps), with training error and 5-fold
cross-validation against each basis's knob.

Slide figures (the default FIGURE_SET makes exactly these, minimal = True:
<stem>_minimal.pdf in results/, with one report; the axis labels and
legends are added on the slides):
    L9_age_data                          L9 slide 11: the 150 runners
    L9_age_poly-d1-20                    L9 slide 12, L10 slide 4: the
                                         polynomials d = 1 and 20, plain
                                         lines
    L9_age_poly-d6                       L9 slide 13: d = 6, the CV choice
    L9_age_poly_cv-train-cv              L9 slide 13: training MSE and CV
                                         MSE +- SE against d = 1..12
    L9_age_step-n3-points-cuts-fit       L9 slide 14: 3 equal intervals
                                         (rigid), cut points and fit
    L9_age_step-n15-points-cuts-fit      L9 slide 15: 15 intervals, the CV
                                         choice (chosen, brown)
    L9_age_gauss_fit-M15-points-components-fit
                                         L9 slide 16: M = 15 Gaussians, s =
                                         5 y, the components and their sum
                                         drawn in the chosen colour (role
                                         "chosen" set in the FIGURE_SET
                                         entry: the set the slide shows;
                                         the CV minimum is M = 7)
    L9_age_poly-d1-6-20                  L9 slide 22: d = 1, 6, 20, plain
                                         lines (the hallmark of overfitting)
Every family is built in layers on the same canvas and axes, so its PDFs
overlay; the names list the layers:
    L9_age_step-n<k>-<layers>            k equally spaced intervals, k = 3
                                         (rigid), the CV choice (15), 25
                                         (flexible); layers points, cuts,
                                         fit in the role colour
    L9_age_step-n<k>-n<l>-n<m>           the three step fits overlaid
    L9_age_poly-d<degrees>               least squares on the polynomial
                                         basis, one curve per degree, in
                                         the role colours
    L9_age_poly_cv-<layers>              layers train, cv, best, onese
    L9_age_poly_cv_wide-<layers>         the same curves on d = 1..20
    L9_age_gauss_bases-M<M>              the Gaussian basis functions
    L9_age_gauss_fit-M<M>-<layers>       layers points, components, fit,
                                         sparse (the bumps with < 2 runners
                                         within +- s: none with these data);
                                         axis from -3:00, see Layout
Not on the slides (commented out in FIGURE_SET): the other step
and polynomial figures and overlays, L9_age_poly_cv_wide (its CV table is
always computed and written to the report and the CSV), the Gaussian
figures of M = 7 (the CV minimum, set="chosen") and M = 36 (flexible),
L9_age_step_cv-<layers> and L9_age_gauss_cv-<layers> (training and CV MSE
against the number of intervals and of Gaussians: the CV error over M has
its minimum at M = 7 (0.308) and rises gently after about M = 12: 0.337 at
M = 15, 0.39 at 20, 0.49 at 28, 0.62 at 36), the one-SE Gaussian set
(set="onese") and the age categories L9_age_step-<layers> (step_cuts =
20, 35, 45, 55, 65).

Non-default setting: emphasise_chosen = True draws the chosen fit of an
overlay thick, stem suffix -emph; no slide figure uses it.

Data: data/runner_age.csv (make_runner_age.py), n = 150 runners, the
columns age_years and pace_min_per_km ONLY (runner/src/age.py
load_age_data; the true-pace column is never read: there is no oracle,
no true function and no bias-variance in Lecture 9, cross-validation only).

Method (runner/src/age.py fit_basis_model, common/basis.py). Every fit is
least squares (lambda = 0) of the pace on a basis phi_1, ..., phi_M of the
age plus an intercept:
    steps        phi_j = indicator of the j-th age interval (the first
                 interval is the intercept): the fit is the mean pace of
                 each interval. The knob is n_intervals, the number of
                 equally spaced intervals (= cut points + 1): the cut
                 points are np.linspace(age_min, age_max, n_intervals +
                 1)[1:-1], from the youngest and the oldest age of the data
                 the model is fitted on (inside CV: the training fold); the
                 first and the last interval are open-ended, so every
                 validation age has a level. Empty intervals (a training
                 fold can leave one without any runner): the cut point at
                 the left edge of each empty interval is removed, i.e. it
                 merges with its left neighbour (the first interval, with
                 its right neighbour), repeated until none is empty; the
                 report counts the merged intervals per n_intervals, in the
                 full fit and in each training fold. n_intervals = 1 is
                 the overall mean;
    polynomial   phi_j = z^j, j = 1..d, z the standardised age (training
                 mean and sd, ddof = 0); with standardise_basis = True the
                 columns z^j are standardised too (it changes nothing for
                 least squares, which the report checks; it matters for
                 ridge, L9_regularisation.py);
    Gaussian     phi_j(a) = exp(-(a - mu_j)^2 / (2 s^2)), centres mu_j
                 evenly spaced in years, one width s (years); built on the
                 age in years (the centres are fixed ages; least squares
                 does not depend on the units). NO intercept: f(a) =
                 sum_j beta_j phi_j(a), so each component beta_j phi_j
                 starts from 0 and the bumps carry the level themselves.
                 ONE KNOB, M, the number of bumps: the centres are
                 np.linspace(12, 82, M) (gauss_cv_range) and the width is the
                 spacing, s = 70 / (M - 1) years, so M sets everything. The
                 CV scan over M = 4..36 (gauss_cv_n_centres) is always
                 computed and reported; "chosen" is the CV minimum (M = 7,
                 s = 11.7 y), "flexible" is M = 36 (gauss_flexible_n_centres,
                 s = 2 y); the same rule as the degree and the number of
                 intervals.
Cross-validation: 5 folds, ONE assignment for every model and knob value,
kfold_indices(150, 5, default_rng([random_seed, 9, 1])); inside each fold
every standardisation uses the training part only. CV error = mean over
the folds of the validation MSE, SE = sd over the folds / sqrt(5)
(common/fitting.py cv_summary), one-SE rule one_se_choice (the simplest
model within one SE of the minimum: the lowest degree, the fewest
Gaussians, the fewest intervals; for M = 7, 0.308 +- 0.038, it is M = 5). The "chosen" polynomial degree and the
"chosen" number of intervals drawn are the CV minimum (the report says if
the degree is not expected_cv_degree = 6, or if the number of intervals
is 3 or 25, the other two step fits). The step CV curve runs over
n_intervals = 1..30 (minimum at 15); the roles of the step fits are rigid
3, chosen the CV minimum, flexible 25. The polynomial CV curve runs over
d = 1..12 (minimum at d = 6); the d = 20 fit, drawn as "flexible"
(poly_extra_roles), is the least-squares fit of L9_regularisation.py at
lambda = 0 (poly_fits' flexible d = 15 colours the d = 15 variants).

Colours (common/plot_style.py): knob values by ROLE (ROLE_COLORS: baseline
orange, rigid oxblood, chosen brown, flexible dark grey); training error
black, CV error grey with +- 1 SE bars, the one-SE band light grey, the CV
minimum a black star, the one-SE choice an open star, a CV value above the
error axis a small grey triangle on its top edge (values in the report);
runners black with a white edge; in an overlay of fits the chosen one can be
thick (chosen_lw) and the others thin (other_lw), colours unchanged: off by
default (emphasise_chosen = False, as on the slides); with it on, the step
overlay and the polynomial overlays of several degrees are emphasised (the
thick one is d = 6 when it appears; an overlay without it stays thin; a
single-degree figure is not an overlay); emphasise in a FIGURE_SET entry
departs from the default and adds -emph (or -plain) to the stem;
scaffolding (basis functions, components beta_j phi_j, cut points) thin
light grey.

Layout: 12 x 8 cm, the L6 fixed margins (common/plot_style.py), tick
labels 8 pt as the L8 showcase. Age axis 10 to 82 and pace axis from
AgeSetup.pace_limits (3:00 to 10:00, M:SS), fixed: fits are drawn over the
range of the data only (min to max age, no extrapolation) and clipped at
the pace limits (no autoscaling), the error
axes are fixed too. The Gaussian fits use their own pace axis
(gauss_fit_limits, -3:00 to 10:00, with a thin line at 0), so that the
components, which start from 0 and can be negative, are on the canvas:
they overlay each other but not the other pace figures. minimal = True writes <stem>_minimal.pdf without any
text (keep_tick_labels = True keeps the tick numbers), same canvas.

Output (results/): the PDFs (gitignored), L9_age_basis.txt (settings,
seeds, every table, the checks) and L9_age_basis.csv (the CV tables;
tracked). No randomness beyond the fold assignment.

Notation (docs/notations.md; settled for Lecture 9): x = a the age, y the
pace, phi_j the basis functions, M their number (without the intercept),
beta the coefficients, d the polynomial degree, s the Gaussian width, n
observations, K folds. Code: age, pace, degree, n_centres, width.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MultipleLocator

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.basis import grid_centres, polynomial_basis  # noqa: E402
from common.data_io import Report  # noqa: E402
from common.fitting import fit_standardiser  # noqa: E402
from common.plot_style import ROLE_COLORS, SCAFFOLD_KWARGS, OverlayCheck, apply_style, draw_error_curves, save_pdf  # noqa: E402
from runner.src.age import (  # noqa: E402
    AGE_DATA_PATH, AGE_STREAM, CHOSEN_LW, FOLD_STREAM, LEGEND_KWARGS, OTHER_LW, AgeSetup, age_axis, age_folds,
    age_pace_axes, apply_age_style, cap_for_plot, curve_ages, draw_fit, draw_runners, emphasis_style, emphasis_suffix,
    error_axis, fit_ages, fit_basis_model, gaussians, knob_scores, load_age_data, new_age_figure, polynomial, score_lines, scores_table, steps, stream_lines,
)
from runner.src.analysis import RESULTS_DIR, format_pace_mmss  # noqa: E402

STEM = "L9_age"


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    setup: AgeSetup = AgeSetup()               # seed, folds, the age and pace axes (shared with L9_regularisation.py)
    standardise_basis: bool = True             # standardise the polynomial columns (no effect on least squares)
    # Steps: n_intervals equally spaced intervals between the youngest and the oldest age of the fitted data.
    # CV over n_intervals = 1..30 (the first two values are above the MSE axis); (role, n_intervals) of the fits
    # drawn, in build order ("cv" = the minimum CV error; Config values, change them if the CV minimum is 3 or 25).
    step_n_intervals: tuple = tuple(range(1, 31))
    step_fits: tuple = (("rigid", 3), ("chosen", "cv"), ("flexible", 25))
    step_cv_limits: tuple = (0.0, 0.9)         # MSE axis of L9_age_step_cv (fixed; CV beyond it is clipped)
    # Overlays of fits: with emphasise_chosen the chosen fit is thick (chosen_lw), the others thin (other_lw), colours
    # unchanged (the step overlay and the polynomial overlays of several degrees; a polynomial overlay without the
    # chosen degree stays thin; a single-degree figure is unchanged). Off, as on the slides; a figure_set entry can
    # set emphasise=True (stem suffix -emph).
    emphasise_chosen: bool = False
    chosen_lw: float = CHOSEN_LW
    other_lw: float = OTHER_LW
    # Age categories (not on the slides, family "step_categories"): cut points (years), after the World Athletics /
    # French federation (FFA) boundaries: under 20, 20-35, then 10-year groups, 65+ one interval.
    step_cuts: tuple = (20, 35, 45, 55, 65)
    # step_cuts: tuple = (18, 23, 35, 45, 55, 65, 75)                                  # World Athletics / FFA
    # step_cuts: tuple = (14, 16, 18, 20, 23, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80)   # every FFA category
    # step_cuts: tuple = (20, 30, 40, 50, 60, 70, 80)                                   # plain decades
    # Polynomials. (role, degree) of the fits drawn, in build order; "cv" = the degree with the minimum CV error.
    poly_fits: tuple = (("baseline", 1), ("rigid", 2), ("chosen", "cv"), ("flexible", 15))
    # Roles of other degrees drawn in an overlay (the report's "fits drawn" line lists poly_fits only): d = 20 as the
    # flexible fit of the overlay d = 1, 2, 20.
    poly_extra_roles: tuple = (("flexible", 20),)
    expected_cv_degree: int = 6                # reported if CV chooses another degree
    cv_degrees: tuple = tuple(range(1, 13))    # d = 1..12
    cv_degrees_wide: tuple = tuple(range(1, 21))   # d = 1..20: always in the report and the CSV; family poly_cv_wide
    poly_cv_limits: tuple = (0.0, 0.9)         # MSE axis of L9_age_poly_cv (fixed; CV beyond it is clipped)
    # Gaussians (no intercept), ONE knob M: centres np.linspace(*gauss_cv_range, M), width s = their spacing
    # = (hi - lo) / (M - 1) years. The CV scan over gauss_cv_n_centres is always computed; the "chosen" set is its
    # minimum, the "flexible" set is gauss_flexible_n_centres (spacing 2 y); a figure_set entry can set role.
    gauss_cv_n_centres: tuple = tuple(range(4, 37))   # M = 4..36
    gauss_cv_range: tuple = (12.0, 82.0)
    gauss_flexible_n_centres: int = 36
    # Pace axis of L9_age_gauss_fit: below 0 so that the negative components are on the canvas; (0.0, 10.0) hides
    # them. The components of the flexible set are clipped either way.
    gauss_fit_limits: tuple = (-3.0, 10.0)
    gauss_cv_limits: tuple = (0.0, 0.9)        # MSE axis of L9_age_gauss_cv
    sparse_count: int = 2                      # a bump is "without data" with fewer runners than this within +- s
    error_tick_step: float = 0.2
    mark_one_se_choice: bool = True            # the open star of the "onese" layer (False: the band only)
    minimal: bool = True                       # True: no text; <stem>_minimal.pdf (the slide figures)
    keep_tick_labels: bool = True              # minimal keeps the tick numbers (as the L8 showcase)
    data_path: Path = AGE_DATA_PATH
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry. "set" (Gaussians) = "chosen" (the CV minimum over M), "flexible" (gauss_flexible_n_centres),
# "onese" (the one-SE choice) or a number of bumps M, with an optional "role" (its colour); degrees: numbers or "cv".
# Default: exactly the slide figures (minimal = True).
FIGURE_SET = [
    dict(family="data"),                                                          # L9 slide 11
    dict(family="poly", degrees=(1, 20)),                                         # L9 slide 12, L10 slide 4
    dict(family="poly", degrees=("cv",)),                                         # L9 slide 13 (d = 6)
    dict(family="poly_cv", layers=("train", "cv")),                               # L9 slide 13
    dict(family="step", n=3, layers=("points", "cuts", "fit")),                   # L9 slide 14
    dict(family="step", n="cv", layers=("points", "cuts", "fit")),                # L9 slide 15 (n = 15)
    dict(family="gauss_fit", set=15, role="chosen", layers=("points", "components", "fit")),    # L9 slide 16
    dict(family="poly", degrees=(1, "cv", 20)),                                   # L9 slide 22 (d = 1, 6, 20)
    # Not on the slides:
    # *[dict(family="step", n=n, layers=layers) for n in (3, "cv", 25)
    #   for layers in (("points", "cuts"), ("points", "cuts", "fit"))],          # (n3, n15 -cuts-fit above)
    # dict(family="step_overlay", ns=(3, "cv", 25)),
    # dict(family="step_overlay", ns=(3, "cv", 25), emphasise=True),             # the chosen fit thick (stem ...-emph)
    # dict(family="step", n=3, layers=("points", "fit")),                          # without the cut lines
    # dict(family="poly", degrees=(1,)),
    # dict(family="poly", degrees=(2,)),
    # dict(family="poly", degrees=(15,)),
    # dict(family="poly", degrees=(7,)),
    # dict(family="poly", degrees=(1, 2)),
    # dict(family="poly", degrees=(1, 2, "cv")),
    # dict(family="poly", degrees=(1, 2, "cv", 15)),
    # dict(family="poly", degrees=(1, 2, 20)),
    # dict(family="poly", degrees=(1, 2, "cv", 15), emphasise=True),            # d = 6 thick (stem ...-emph)
    # dict(family="poly_cv", layers=("train",)),
    # dict(family="poly_cv", layers=("train", "cv", "best")),
    # dict(family="poly_cv", layers=("train", "cv", "best", "onese")),
    # dict(family="poly_cv", layers=("train", "cv", "onese")),
    # *[dict(family="poly_cv_wide", layers=layers)                                 # the same curve to d = 20
    #   for layers in (("train",), ("train", "cv"), ("train", "cv", "best"), ("train", "cv", "best", "onese"))],
    # set="chosen" is M = 7, the CV minimum (the slide shows M = 15, set in its FIGURE_SET entry).
    # dict(family="gauss_bases", set="chosen"),
    # dict(family="gauss_bases", set="flexible"),
    # dict(family="gauss_fit", set="chosen", layers=("points", "components")),
    # dict(family="gauss_fit", set="chosen", layers=("points", "components", "fit")),
    # dict(family="gauss_fit", set="chosen", layers=("points", "fit")),
    # dict(family="gauss_fit", set="flexible", layers=("points", "fit")),
    # dict(family="gauss_fit", set="flexible", layers=("points", "components", "fit")),   # the flexible components
    # dict(family="gauss_fit", set="flexible", layers=("points", "fit", "sparse")),       # empty with these data
    # dict(family="gauss_bases", set=15),                                                 # M = 15, s = 5 (slide 16)
    # dict(family="gauss_fit", set=15, role="chosen", layers=("points", "components")),
    # dict(family="gauss_fit", set=15, role="chosen", layers=("points", "fit")),
    # dict(family="gauss_bases", set="onese"),                                            # the one-SE choice (M = 5)
    # dict(family="gauss_fit", set="onese", layers=("points", "components", "fit")),
    # dict(family="gauss_fit", set="onese", layers=("points", "fit")),
    # dict(family="gauss_cv", layers=("train",)),
    # dict(family="gauss_cv", layers=("train", "cv")),
    # dict(family="gauss_cv", layers=("train", "cv", "best")),
    # dict(family="gauss_cv", layers=("train", "cv", "best", "onese")),
    # dict(family="step_cv", layers=("train",)),                                    # CV against n_intervals
    # dict(family="step_cv", layers=("train", "cv")),
    # dict(family="step_cv", layers=("train", "cv", "best")),
    # dict(family="step_cv", layers=("train", "cv", "best", "onese")),
    # dict(family="step_categories", layers=("points", "cuts")),                     # the age categories (step_cuts)
    # dict(family="step_categories", layers=("points", "cuts", "fit")),
]


# ----------------------------------------------------------------------
# Models and scores
# ----------------------------------------------------------------------
def poly_fitter(degree: int, cfg: Config):
    """fitter(age, pace) -> the least-squares polynomial of this degree (standardised age; columns as cfg says)."""
    return lambda age, pace: fit_basis_model(age, pace, polynomial(degree), penalty=0.0, standardise_input=True,
                                             standardise_basis=cfg.standardise_basis)


def equal_cuts(age: np.ndarray, n_intervals: int) -> tuple:
    """
    (cuts, n_merged): the cut points of n_intervals equally spaced intervals between the youngest and the oldest of
    these ages, np.linspace(age_min, age_max, n_intervals + 1)[1:-1], after removing the empty intervals: while some
    interval holds no age, the cut point at its left edge is removed (the first interval: its right edge), so it
    merges with its left (first: right) neighbour. n_merged = the number of cut points removed.
    """
    age = np.asarray(age, dtype=float)
    cuts = list(np.linspace(age.min(), age.max(), n_intervals + 1)[1:-1])
    n_merged = 0
    while cuts:
        counts = np.bincount(np.searchsorted(cuts, age, side="right"), minlength=len(cuts) + 1)   # as step_basis
        empty = np.flatnonzero(counts == 0)
        if len(empty) == 0:
            break
        del cuts[max(int(empty[0]) - 1, 0)]       # left edge of interval j is cuts[j - 1]; the first interval: cuts[0]
        n_merged += 1
    return np.array(cuts), n_merged


def step_fitter(n_intervals: int):
    """fitter(age, pace) -> least squares on n_intervals equal intervals of THESE ages (the training fold in CV)."""
    return lambda age, pace: fit_basis_model(age, pace, steps(equal_cuts(age, n_intervals)[0]))


def step_merges(age: np.ndarray, folds: list, n_intervals: int) -> tuple:
    """(merged in the full fit, [merged in each training fold]): the cut points removed as above."""
    in_fold = [np.setdiff1d(np.arange(len(age)), fold) for fold in folds]
    return equal_cuts(age, n_intervals)[1], [equal_cuts(age[train], n_intervals)[1] for train in in_fold]


def gauss_spec(n_centres: int, cfg: Config) -> dict:
    """The Gaussian set of M = n_centres bumps: centres np.linspace(lo, hi, M), width s = spacing = (hi - lo)/(M - 1)."""
    lo, hi = cfg.gauss_cv_range
    spacing = (hi - lo) / (n_centres - 1)
    return dict(n_centres=int(n_centres), first=lo, last=hi, spacing=spacing, width=spacing)


def gauss_centres(spec: dict) -> np.ndarray:
    """The centres of a Gaussian set (gauss_spec): spec["n_centres"] evenly spaced from `first` to `last`."""
    return grid_centres(spec["first"], spec["last"], spec["n_centres"])


def gauss_choice(which, cfg: Config, scan, role: str = None) -> tuple:
    """
    (spec, role) of a figure_set "set": "chosen" (the CV minimum of the scan), "flexible"
    (cfg.gauss_flexible_n_centres), "onese" (the one-SE choice, drawn in the chosen colour) or a number of bumps M
    (the role of the same M if it is the chosen or the flexible one, else none: drawn black). A role given by the
    figure_set entry overrides it (slide 16: M = 15 drawn as "chosen").
    """
    n_centres = list(cfg.gauss_cv_n_centres)
    chosen, one_se = n_centres[scan.best], n_centres[scan.one_se]
    m = {"chosen": chosen, "flexible": cfg.gauss_flexible_n_centres, "onese": one_se}.get(which, which)
    if role is None:
        role = "chosen" if which == "onese" or m == chosen else ("flexible" if m == cfg.gauss_flexible_n_centres else None)
    return gauss_spec(m, cfg), role


def gauss_fitter(centres: np.ndarray, width: float):
    """fitter(age, pace) -> least squares on the Gaussian bumps, no intercept (raw age, columns not standardised)."""
    return lambda age, pace: fit_basis_model(age, pace, gaussians(centres, width), penalty=0.0, intercept=False)


def gauss_cv_fitters(cfg: Config) -> list:
    """One fitter per M of gauss_cv_n_centres: M evenly spaced centres over gauss_cv_range, s = their spacing."""
    lo, hi = cfg.gauss_cv_range
    return [gauss_fitter(grid_centres(lo, hi, m), (hi - lo) / (m - 1)) for m in cfg.gauss_cv_n_centres]


def gauss_tag(spec: dict) -> str:
    return f"M{spec['n_centres']}"


def resolve_degree(degree, cv_degree: int) -> int:
    return cv_degree if degree == "cv" else int(degree)


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
OVERLAY = OverlayCheck()             # axes of every saved figure, by family (reset in main())
WARNINGS = []                        # clipping warnings of save_pdf (reset in main())
SAVED = []                           # the stems written (reset in main())


def save(fig, family: str, stem: str, cfg: Config) -> None:
    """Record the axes for the overlay check, then save_pdf (minimal option)."""
    OVERLAY.record(family, stem, fig)
    WARNINGS.extend(save_pdf(fig, cfg.out_dir, stem, minimal=cfg.minimal, keep_tick_labels=cfg.keep_tick_labels))
    SAVED.append(stem)


def pace_figure(age, pace, show_points: bool, cfg: Config):
    """(fig, ax): the pace-against-age canvas with the fixed axes and, optionally, the runners."""
    fig, ax = new_age_figure()
    age_pace_axes(ax, cfg.setup)
    if show_points:
        draw_runners(ax, age, pace)
    return fig, ax


def plot_data(age, pace, cfg: Config) -> None:
    fig, _ = pace_figure(age, pace, True, cfg)
    save(fig, "pace", f"{STEM}_data", cfg)


def resolve_n(n, cv_n: int) -> int:
    return cv_n if n == "cv" else int(n)


def step_role_color(n: int, cv_n: int, cfg: Config) -> str:
    """The role colour of a number of intervals (rigid, chosen, flexible); black if it has no role."""
    roles = {resolve_n(m, cv_n): role for role, m in cfg.step_fits}
    return ROLE_COLORS.get(roles.get(n), "black")


def interval_label(n: int) -> str:
    return f"{n} interval" + ("" if n == 1 else "s")


def plot_step(age, pace, n, layers: tuple, cv_n: int, cfg: Config) -> None:
    """
    The step function on n equally spaced intervals (n or "cv"): layers points, cuts (thin grey verticals at the
    cut points of that fit), fit (the levels, in the role colour of n, over the data range).
    """
    k = resolve_n(n, cv_n)
    fig, ax = pace_figure(age, pace, "points" in layers, cfg)
    if "cuts" in layers:
        for cut in equal_cuts(age, k)[0]:
            ax.axvline(cut, **SCAFFOLD_KWARGS)
    if "fit" in layers:
        line = draw_fit(ax, step_fitter(k)(age, pace), fit_ages(age, cfg.setup), cfg.setup,
                        color=step_role_color(k, cv_n, cfg))
        ax.legend([line], [interval_label(k)], loc="upper center", **LEGEND_KWARGS)
    save(fig, "pace", f"{STEM}_step-n{k}-" + "-".join(layers), cfg)


def plot_step_overlay(age, pace, ns: tuple, cv_n: int, cfg: Config, emphasise: bool = None) -> None:
    """
    The step fits of several numbers of intervals over the runners, each in its role colour (no cut lines). With
    emphasise (default cfg.emphasise_chosen) the CV-chosen fit is thick and the others thin.
    """
    emphasise = cfg.emphasise_chosen if emphasise is None else emphasise
    ks = [resolve_n(n, cv_n) for n in ns]
    chosen = [m for role, m in cfg.step_fits if role == "chosen"]
    fig, ax = pace_figure(age, pace, True, cfg)
    handles = [draw_fit(ax, step_fitter(k)(age, pace), fit_ages(age, cfg.setup), cfg.setup,
                        color=step_role_color(k, cv_n, cfg),
                        **emphasis_style(k == resolve_n(chosen[0], cv_n) if chosen else False, emphasise,
                                         cfg.chosen_lw, cfg.other_lw)) for k in ks]
    ax.legend(handles, [interval_label(k) for k in ks], loc="upper center", ncols=len(ks), columnspacing=1.0,
              **LEGEND_KWARGS)
    save(fig, "pace", f"{STEM}_step-" + "-".join(f"n{k}" for k in ks)
         + emphasis_suffix(emphasise, cfg.emphasise_chosen), cfg)


def plot_step_categories(age, pace, layers: tuple, cfg: Config) -> None:
    """Not on the slides: the step function on the age categories step_cuts: layers points, cuts, fit (brown)."""
    fig, ax = pace_figure(age, pace, "points" in layers, cfg)
    if "cuts" in layers:
        for cut in cfg.step_cuts:
            ax.axvline(cut, **SCAFFOLD_KWARGS)
    if "fit" in layers:
        model = fit_basis_model(age, pace, steps(cfg.step_cuts))
        line = draw_fit(ax, model, fit_ages(age, cfg.setup), cfg.setup, color=ROLE_COLORS["chosen"])
        ax.legend([line], ["step function"], loc="upper center", **LEGEND_KWARGS)
    save(fig, "pace", f"{STEM}_step-" + "-".join(layers), cfg)


def plot_poly(age, pace, degrees: tuple, cv_degree: int, cfg: Config, emphasise: bool = None) -> None:
    """
    Least-squares polynomials of the given degrees over the runners, each in the colour of its role. With emphasise
    (default cfg.emphasise_chosen) the CV-chosen degree is thick and the others thin (an overlay without it: all thin).
    A single degree is not an overlay: never emphasised, whatever the setting.
    """
    emphasise = cfg.emphasise_chosen if emphasise is None else emphasise
    overlay = len(degrees) > 1
    roles = {resolve_degree(d, cv_degree): role for role, d in (*cfg.poly_fits, *cfg.poly_extra_roles)}
    fig, ax = pace_figure(age, pace, True, cfg)
    handles, labels = [], []
    for degree in (resolve_degree(d, cv_degree) for d in degrees):
        color = ROLE_COLORS.get(roles.get(degree), "black")      # a degree outside poly_fits has no role: black
        handles.append(draw_fit(ax, poly_fitter(degree, cfg)(age, pace), fit_ages(age, cfg.setup), cfg.setup,
                                color=color, **emphasis_style(roles.get(degree) == "chosen", emphasise and overlay,
                                                              cfg.chosen_lw, cfg.other_lw)))
        labels.append(f"$d$ = {degree}")
    ax.legend(handles, labels, loc="upper center", ncols=min(len(handles), 2), **LEGEND_KWARGS)
    save(fig, "pace", f"{STEM}_poly-d" + "-".join(str(resolve_degree(d, cv_degree)) for d in degrees)
         + (emphasis_suffix(emphasise, cfg.emphasise_chosen) if overlay else ""), cfg)


def plot_error_curves(scores, knob_values, layers: tuple, limits: tuple, family: str, xlabel: str, x_limits: tuple,
                      x_ticks, cfg: Config) -> None:
    """Training MSE and CV MSE +- SE against a knob (flexibility grows to the right), on fixed axes."""
    fig, ax = new_age_figure()
    handles, labels = draw_error_curves(ax, knob_values, scores.train, scores.cv_mean, scores.cv_se, layers,
                                        best_index=scores.best,
                                        one_se_index=scores.one_se if cfg.mark_one_se_choice else None,
                                        y_top=limits[1])
    ax.set_xlim(*x_limits)
    ax.xaxis.set_major_locator(FixedLocator(list(x_ticks)))
    ax.set_xlabel(xlabel)
    error_axis(ax, limits, cfg.error_tick_step)
    ax.legend(handles, labels, loc="lower left", ncols=2, columnspacing=1.0, **LEGEND_KWARGS)
    save(fig, family, f"{STEM}_{family}-" + "-".join(layers), cfg)


def plot_gauss_bases(spec: dict, cfg: Config) -> None:
    """The Gaussian basis functions phi_j against age (scaffolding grey), on the age axis of the fits."""
    fig, ax = new_age_figure()
    grid = curve_ages(cfg.setup)
    ax.plot(grid, gaussians(gauss_centres(spec), spec["width"])(grid), **SCAFFOLD_KWARGS)
    age_axis(ax, cfg.setup)
    ax.set_ylim(0.0, 1.1)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_ylabel(r"$\phi_j(x)$")
    save(fig, "gauss_bases", f"{STEM}_gauss_bases-{gauss_tag(spec)}", cfg)


def gauss_fit_limits(cfg: Config):
    """The setup with the pace axis of the Gaussian fits (from 0), for age_pace_axes and draw_fit."""
    return replace(cfg.setup, pace_limits=cfg.gauss_fit_limits, pace_tick_step=2.0)     # 2-minute ticks: a taller range


def sparse_bumps(age, centres: np.ndarray, width: float, cfg: Config) -> np.ndarray:
    """Boolean mask of the centres with fewer than sparse_count runners within +- width of them."""
    return np.array([np.sum(np.abs(age - c) <= width) < cfg.sparse_count for c in centres])


def component_curves(model, grid: np.ndarray) -> np.ndarray:
    """(n_grid, M): each beta_j phi_j(x) on grid (no intercept: each starts from 0)."""
    return model.design(grid) * model.fit.coefficients


def plot_gauss_fit(age, pace, spec: dict, role: str, layers: tuple, cfg: Config) -> None:
    """
    Least squares on a Gaussian set, no intercept: layers points,
    components (each beta_j phi_j(x), from 0, scaffolding grey), fit (their
    sum, in the colour of the set's role), sparse (a small triangle
    on the x axis at the centre of each bump with fewer than sparse_count
    runners within +- s). Own pace axis (gauss_fit_limits, below 0), so the
    components are on the canvas; with the components layer the y axis is
    labelled "contribution (min/km)". Curves over the data range.
    """
    centres, width = gauss_centres(spec), spec["width"]
    model = gauss_fitter(centres, width)(age, pace)
    setup = gauss_fit_limits(cfg)
    fig, ax = new_age_figure()
    age_pace_axes(ax, setup)
    if setup.pace_limits[0] < 0:
        ax.axhline(0.0, color="black", lw=0.6, zorder=1)          # the level the components start from
    if "points" in layers:
        draw_runners(ax, age, pace)
    grid = fit_ages(age, setup)
    handles, labels = [], []
    if "components" in layers:
        ax.set_ylabel("contribution (min/km)")
        ax.plot(grid, cap_for_plot(component_curves(model, grid), setup.pace_limits, floor=True), **SCAFFOLD_KWARGS)
        handles.append(Line2D([], [], **SCAFFOLD_KWARGS))
        labels.append(r"$\beta_j\phi_j(x)$")
    if "fit" in layers:
        handles.append(draw_fit(ax, model, grid, setup, color=ROLE_COLORS.get(role, "black")))
        labels.append(rf"$\Sigma_j\, \beta_j\phi_j(x)$, $M$ = {len(centres)}")
    if "sparse" in layers:
        sparse = centres[sparse_bumps(age, centres, width, cfg)]
        style = dict(marker="^", ms=6, ls="", color="black", mec="white", mew=0.5, clip_on=False, zorder=8)
        if len(sparse):          # nothing (no empty artist, no legend entry) when no bump is that sparse
            ax.plot(sparse, np.full(len(sparse), setup.pace_limits[0]), **style)
            handles.append(Line2D([], [], **{**style, "clip_on": True}))
            labels.append(rf"bump with < {cfg.sparse_count} runners within $\pm s$")
    if handles:
        # Top centre, framed (white, slightly transparent): the narrow set's components reach the top everywhere.
        ax.legend(handles, labels, loc="upper center", ncols=2 if len(handles) == 2 else 1, columnspacing=1.0,
                  **{**LEGEND_KWARGS, "frameon": True, "framealpha": 0.85, "edgecolor": "none"})
    save(fig, "gauss_fit", f"{STEM}_gauss_fit-{gauss_tag(spec)}-" + "-".join(layers), cfg)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def clipped_lines(scores, knob_values, limits: tuple, name: str) -> list:
    """Which CV values lie beyond the fixed error axis (drawn as triangles on its top edge)."""
    beyond = [f"{name} = {v:g} ({m:.4g})" for v, m in zip(knob_values, scores.cv_mean) if m > limits[1]]
    return [f"  MSE axis {limits[0]:g} to {limits[1]:g} (fixed): " + (
        f"{len(beyond)} of {len(scores.cv_mean)} CV values are above it, drawn as triangles on the top edge: "
        + ", ".join(beyond) if beyond else "every CV value is inside")]


def choice_lines(scores, knob_values, name: str, simplest: str) -> list:
    best, one_se = scores.best, scores.one_se
    within = [f"{knob_values[i]:g}" for i in np.flatnonzero(scores.cv_mean <= scores.threshold)]
    edge = best in (0, len(knob_values) - 1)
    return [f"  minimum CV: {name} = {knob_values[best]:g} (CV MSE {scores.cv_mean[best]:.4f}, SE "
            f"{scores.cv_se[best]:.4f}; RMSE {np.sqrt(scores.cv_mean[best]):.3f} min/km)"
            + ("  [AT THE EDGE of the grid]" if edge else ""),
            f"  one-SE rule: threshold {scores.threshold:.4f}; within one SE: {name} = {', '.join(within)}; the "
            f"choice ({simplest}) is {name} = {knob_values[one_se]:g} (CV MSE {scores.cv_mean[one_se]:.4f})"]


def step_lines(age, pace, cfg: Config) -> tuple:
    """(lines, notes): the intervals of the step function on the age categories step_cuts, with counts and levels."""
    model = fit_basis_model(age, pace, steps(cfg.step_cuts))
    edges = [-np.inf, *cfg.step_cuts, np.inf]
    lines = [f"  cut points (years): {', '.join(f'{c:g}' for c in cfg.step_cuts)}  (K = {len(cfg.step_cuts)} "
             f"indicators + the intercept = {len(cfg.step_cuts) + 1} intervals)",
             f"  {'interval':>12}  {'runners':>7}  {'level (min/km)':>14}  {'M:SS':>5}  {'mean pace':>9}"]
    notes = []
    for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        inside = (age >= lo) & (age < hi)
        level = model.fit.intercept + (model.fit.coefficients[j - 1] if j else 0.0)
        name = f"< {hi:g}" if j == 0 else (f">= {lo:g}" if np.isinf(hi) else f"{lo:g}-{hi:g}")
        mean = f"{pace[inside].mean():9.4f}" if inside.any() else f"{'-':>9}"
        lines.append(f"  {name:>12}  {int(inside.sum()):7d}  {level:14.4f}  {format_pace_mmss(level):>5}  {mean}")
        if inside.sum() == 0:
            notes.append(f"step function: the interval {name} has NO runner (its level is arbitrary: the minimum-norm "
                         f"solution puts it at the intercept)")
        elif inside.sum() < 5:
            notes.append(f"step function: the interval {name} has only {int(inside.sum())} runner(s)")
    train = float(np.mean((model.predict(age) - pace) ** 2))
    lines.append(f"  training MSE {train:.4f} (each level is the mean pace of its interval)")
    return lines, notes


def interval_table(age, pace, n: int, role: str, cfg: Config) -> tuple:
    """
    (lines, notes): the fit with n equally spaced intervals on all the data: cut points, merged intervals, and per
    interval the runners, the level (the fitted value) and the mean pace (they must agree: least squares on the
    interval indicators gives the mean of each interval).
    """
    cuts, n_merged = equal_cuts(age, n)
    model = step_fitter(n)(age, pace)
    edges = [-np.inf, *cuts, np.inf]
    lines = [f"  n_intervals = {n} (role: {role}): cut points (years): "
             + (", ".join(f"{c:.2f}" for c in cuts) if len(cuts) else "none")
             + f"; {n_merged} interval(s) merged in the full fit, {len(cuts) + 1} intervals left",
             f"  {'interval':>14}  {'runners':>7}  {'level (min/km)':>14}  {'M:SS':>5}  {'mean pace':>9}"]
    counts, worst = [], 0.0
    for j, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        inside = (age >= lo) & (age < hi)
        level = model.fit.intercept + (model.fit.coefficients[j - 1] if j else 0.0)
        name = "all ages" if len(cuts) == 0 else (f"< {hi:.2f}" if j == 0 else (f">= {lo:.2f}" if np.isinf(hi)
                                                                              else f"{lo:.2f}-{hi:.2f}"))
        counts.append(int(inside.sum()))
        worst = max(worst, abs(level - pace[inside].mean()))
        lines.append(f"  {name:>14}  {counts[-1]:7d}  {level:14.4f}  {format_pace_mmss(level):>5}  "
                     f"{pace[inside].mean():9.4f}")
    train = float(np.mean((model.predict(age) - pace) ** 2))
    lines.append(f"  training MSE {train:.4f}; fewest runners in an interval: {min(counts)}; largest |level - mean "
                 f"pace| {worst:.1e}: {'PASS' if worst < 1e-9 else 'FAIL'} (each level is the mean pace of its "
                 f"interval)")
    notes = []
    if n_merged:
        notes.append(f"step function, n_intervals = {n} ({role}): {n_merged} interval(s) merged in the full fit "
                     f"(empty): {len(cuts) + 1} intervals are drawn, not {n}")
    if worst >= 1e-9:
        notes.append(f"step function, n_intervals = {n}: a level differs from the mean pace of its interval")
    return lines, notes


def step_section(age, pace, folds, scores, n_values: list, cv_n: int, cfg: Config) -> tuple:
    """(lines, notes) of section 1: the rule, the CV table with the merged intervals, the choices, the drawn fits."""
    merges = [step_merges(age, folds, n) for n in n_values]
    lines = ["  knob: n_intervals, the number of equally spaced intervals (= cut points + 1); the cut points are "
             "np.linspace(age_min, age_max, n_intervals + 1)[1:-1],",
             "  age_min and age_max those of the data the model is fitted on (inside CV: the training fold); the first "
             "and the last interval are open-ended, so every validation age has a level;",
             "  n_intervals = 1 is the overall mean. Empty interval (possible in a training fold): the cut point at its "
             "left edge is removed (the first interval: its right",
             "  edge), so it merges with its left (first: right) neighbour, repeated until none is empty; counted as "
             "'merged' below (cut points removed).",
             "  training error and 5-fold CV against n_intervals (merged: in the fit on all the data, then in the "
             f"training folds 1..{len(folds)}):",
             f"  {'value':>10}  {'train MSE':>10}  {'CV MSE':>12}  {'SE':>12}  {'merged':>6}  {'in folds':>14}"]
    for i, n in enumerate(n_values):
        mark = ("  <- minimum CV" if i == scores.best else "") + ("  <- one-SE choice" if i == scores.one_se else "")
        full, per_fold = merges[i]
        lines.append(f"  {n:10d}  {scores.train[i]:10.4f}  {scores.cv_mean[i]:12.6g}  {scores.cv_se[i]:12.6g}  "
                     f"{full:6d}  {' '.join(f'{m:2d}' for m in per_fold):>14}" + mark)
    lines += choice_lines(scores, n_values, "n_intervals", "the fewest intervals")
    lines += clipped_lines(scores, n_values, cfg.step_cv_limits, "n_intervals")
    notes = []
    drawn = [(role, resolve_n(n, cv_n)) for role, n in cfg.step_fits]
    lines.append("  fits drawn (role: n_intervals): " + ", ".join(f"{role}: {n}" for role, n in drawn)
                 + f"; the one-SE choice, not drawn: {n_values[scores.one_se]}")
    if len({n for _, n in drawn}) < len(drawn):
        notes.append(f"step function: two roles share n_intervals (CV chooses {cv_n}, the same as a fixed value; "
                     f"the fixed values are Config values to change)")
    if cv_n in (n_values[0], n_values[-1]):
        notes.append(f"step function: the CV minimum n_intervals = {cv_n} is at the edge of the grid")
    for role, n in drawn:
        block, block_notes = interval_table(age, pace, n, role, cfg)
        lines += ["", *block]
        notes += block_notes
    return lines, notes


def condition_lines(age, cfg: Config) -> list:
    """Condition number of the polynomial design (centred columns) for each degree, columns standardised or not."""
    z = fit_standardiser(age).transform(age)
    lines = [f"  {'d':>3}  {'standardised columns':>22}  {'raw columns z^j':>18}"]
    for degree in cfg.cv_degrees:
        raw = polynomial_basis(z, degree)
        standardised = fit_standardiser(raw).transform(raw)
        lines.append(f"  {degree:3d}  {np.linalg.cond(standardised):22.4g}  "
                     f"{np.linalg.cond(raw - raw.mean(axis=0)):18.4g}")
    return lines


def invariance_lines(age, pace, cfg: Config, tolerance: float = 1e-6) -> tuple:
    """Least squares must not depend on standardise_basis: the largest difference between the two fits per degree."""
    lines, worst = [f"  {'d':>3}  {'max |difference| at the runners (min/km)':>40}"], 0.0
    for degree in cfg.cv_degrees:
        fits = [fit_basis_model(age, pace, polynomial(degree), standardise_input=True, standardise_basis=flag)
                for flag in (True, False)]
        difference = float(np.max(np.abs(fits[0].predict(age) - fits[1].predict(age))))
        worst = max(worst, difference)
        lines.append(f"  {degree:3d}  {difference:40.2e}")
    ok = worst <= tolerance
    lines.append(f"  largest difference {worst:.2e} min/km, tolerance {tolerance:g}: {'PASS' if ok else 'FAIL'} "
                 f"(least squares does not depend on the scale of the columns; what differs is round-off, which grows "
                 f"with the condition number)")
    return lines, ok


def gauss_set_lines(age, pace, spec: dict, role: str, scan, index: int, cfg: Config) -> list:
    """Report lines of one Gaussian set (row `index` of the scan): its scores, its coefficients, the components."""
    centres, width = gauss_centres(spec), spec["width"]
    model = gauss_fitter(centres, width)(age, pace)
    beta = model.fit.coefficients
    counts = np.array([int(np.sum(np.abs(age - c) <= width)) for c in centres])
    sparse = counts < cfg.sparse_count
    grid = fit_ages(age, cfg.setup)
    components, fit = component_curves(model, grid), model.predict(grid)
    lo, hi = cfg.gauss_fit_limits
    inside = lambda v: lo <= v.min() and v.max() <= hi
    lines = [f"  set {gauss_tag(spec)} ({role}): M = {len(centres)} centres evenly spaced from {spec['first']:g} to "
             f"{spec['last']:g} years, spacing = s = {width:.4g} years, no intercept",
             f"    training MSE {scan.train[index]:.4f}; CV MSE {scan.cv_mean[index]:.6g} (SE {scan.cv_se[index]:.6g})",
             f"    components beta_j phi_j(x) over the data range: {components.min():.3g} to {components.max():.3g} "
             f"min/km; inside the pace axis {lo:g} to {hi:g}: {'yes' if inside(components) else 'NO (clipped)'}; "
             f"the fit: {fit.min():.3g} to {fit.max():.3g} min/km, inside: {'yes' if inside(fit) else 'NO (clipped)'}",
             f"    |beta_j|: median {np.median(np.abs(beta)):.4g}, max {np.abs(beta).max():.4g}",
             f"    bumps with fewer than {cfg.sparse_count} runners within +- s of their centre: {int(sparse.sum())} "
             f"of {len(centres)}"]
    fewest = counts.min()
    lines.append(f"    fewest runners within +- s of a centre: {fewest}, at centre(s) "
                 + ", ".join(f"{c:g} y (beta_j = {b:+.3g}, |beta_j| {abs(b) / np.median(np.abs(beta)):.2g} times the "
                             f"median {np.median(np.abs(beta)):.3g})" for c, b in zip(centres[counts == fewest],
                                                                                    beta[counts == fewest])))
    for c, count, b in zip(centres[sparse], counts[sparse], beta[sparse]):
        lines.append(f"      centre {c:5.1f} y: {count} runner(s) within +- {width:g} y, beta_j = {b:+.4g}")
    if sparse.any():
        lines.append(f"    their |beta_j| against the median |beta_j| of all {len(beta)} bumps "
                     f"({np.median(np.abs(beta)):.4g}): " + ", ".join(
                         f"{abs(b):.4g} ({abs(b) / np.median(np.abs(beta)):.2g} times)" for b in beta[sparse]))
    if sparse.any() and (~sparse).any():
        ratio = np.median(np.abs(beta[sparse])) / np.median(np.abs(beta[~sparse]))
        lines.append(f"    median |beta_j| of these bumps {np.median(np.abs(beta[sparse])):.4g} against "
                     f"{np.median(np.abs(beta[~sparse])):.4g} for the others (ratio {ratio:.3g}); max "
                     f"{np.abs(beta[sparse]).max():.4g} against {np.abs(beta[~sparse]).max():.4g}")
    return lines


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    apply_age_style()
    plt.rcParams["figure.max_open_warning"] = 0       # about 25 figures stay open for plt.show()
    OVERLAY.families.clear()
    WARNINGS.clear()
    SAVED.clear()
    setup = cfg.setup
    age, pace, columns_read = load_age_data(cfg.data_path)
    folds = age_folds(len(age), setup)
    notes = []                                   # points worth a look (end of the report)

    # Scores against the knobs (the same folds everywhere).
    degrees = list(cfg.cv_degrees)
    poly = knob_scores([poly_fitter(d, cfg) for d in degrees], age, pace, folds, degrees)
    cv_degree = degrees[poly.best]
    n_values = list(cfg.step_n_intervals)
    step = knob_scores([step_fitter(n) for n in n_values], age, pace, folds, n_values)
    cv_n = n_values[step.best]
    # The CV against the number of Gaussians M: always computed; the "chosen" set is its minimum.
    n_centres = list(cfg.gauss_cv_n_centres)
    gauss = knob_scores(gauss_cv_fitters(cfg), age, pace, folds, n_centres)
    cv_m = n_centres[gauss.best]
    # The polynomial CV on the longer grid d = 1..20: always computed (report and CSV), drawn by family poly_cv_wide.
    degrees_wide = list(cfg.cv_degrees_wide)
    poly_wide = knob_scores([poly_fitter(d, cfg) for d in degrees_wide], age, pace, folds, degrees_wide)

    # Figures.
    for spec in figure_set:
        family = spec["family"]
        if family == "data":
            plot_data(age, pace, cfg)
        elif family == "step":
            plot_step(age, pace, spec["n"], spec["layers"], cv_n, cfg)
        elif family == "step_overlay":
            plot_step_overlay(age, pace, spec["ns"], cv_n, cfg, spec.get("emphasise"))
        elif family == "step_cv":
            plot_error_curves(step, n_values, spec["layers"], cfg.step_cv_limits, "step_cv", "number of intervals",
                              (n_values[0] - 0.6, n_values[-1] + 0.6), [1, *[n for n in n_values if n % 5 == 0]], cfg)
        elif family == "step_categories":
            plot_step_categories(age, pace, spec["layers"], cfg)
        elif family == "poly":
            plot_poly(age, pace, spec["degrees"], cv_degree, cfg, spec.get("emphasise"))
        elif family == "poly_cv_wide":
            plot_error_curves(poly_wide, degrees_wide, spec["layers"], cfg.poly_cv_limits, "poly_cv_wide",
                              "polynomial degree $d$", (degrees_wide[0] - 0.6, degrees_wide[-1] + 0.6), degrees_wide,
                              cfg)
        elif family == "poly_cv":
            plot_error_curves(poly, degrees, spec["layers"], cfg.poly_cv_limits, "poly_cv", "polynomial degree $d$",
                              (degrees[0] - 0.6, degrees[-1] + 0.6), degrees, cfg)
        elif family == "gauss_bases":
            plot_gauss_bases(gauss_choice(spec["set"], cfg, gauss)[0], cfg)
        elif family == "gauss_fit":
            plot_gauss_fit(age, pace, *gauss_choice(spec["set"], cfg, gauss, spec.get("role")), spec["layers"], cfg)
        elif family == "gauss_cv":
            plot_error_curves(gauss, n_centres, spec["layers"], cfg.gauss_cv_limits, "gauss_cv",
                              "number of Gaussians $M$", (n_centres[0] - 1.5, n_centres[-1] + 1.5),
                              [m for m in n_centres if m % 4 == 0], cfg)
        else:
            raise ValueError(f"unknown figure family {family!r}.")

    # Report.
    log = Report()
    log.rule("L9_age_basis: basis functions on the runner age data (Lecture 9, slides 11-16 and 22)")
    log(f"  data           : {cfg.data_path.name}, n = {len(age)} runners; columns read: {', '.join(columns_read)}")
    log(f"  no oracle      : the true-pace column is not read (usecols); "
        f"{'PASS' if 'true_pace_min_per_km' not in columns_read else 'FAIL'}")
    log(f"  age            : {age.min():.2f} to {age.max():.2f} years; pace {pace.min():.3f} to {pace.max():.3f} min/km")
    log(f"  random_seed    : {setup.random_seed}; folds kfold_indices({len(age)}, {setup.n_folds}, default_rng("
        f"[{setup.random_seed}, {AGE_STREAM}, {FOLD_STREAM}])), sizes {[len(f) for f in folds]}, the same for every "
        f"model and knob value")
    log("\n".join(stream_lines(setup)))
    log(f"  axes           : age {setup.age_limits[0]:g} to {setup.age_limits[1]:g} years, pace "
        f"{setup.pace_limits[0]:g} to {setup.pace_limits[1]:g} min/km (fixed; fits clipped there)")
    outside = int(np.sum((pace < setup.pace_limits[0]) | (pace > setup.pace_limits[1])
                         | (age < setup.age_limits[0]) | (age > setup.age_limits[1])))
    log(f"  runners outside the axes: {outside}")
    log(f"  standardise_basis: {cfg.standardise_basis} (polynomial columns); minimal: {cfg.minimal}")
    log()
    log.rule("1. Step function on equally spaced intervals: training error and 5-fold CV against n_intervals", "-")
    lines, step_notes = step_section(age, pace, folds, step, n_values, cv_n, cfg)
    notes += step_notes
    log("\n".join(lines))
    if any(spec["family"] == "step_categories" for spec in figure_set):
        log()
        log.rule("1b. Step function on age categories (variant, not on the slides)", "-")
        lines, category_notes = step_lines(age, pace, cfg)
        notes += category_notes
        log("\n".join(lines))
    log()
    log.rule("2. Polynomials: training error and 5-fold CV against the degree d", "-")
    log("\n".join(score_lines(poly, degrees, "{:d}")))
    log("\n".join(choice_lines(poly, degrees, "d", "the lowest degree")))
    log("\n".join(clipped_lines(poly, degrees, cfg.poly_cv_limits, "d")))
    if cv_degree != cfg.expected_cv_degree:
        notes.append(f"polynomials: CV chooses d = {cv_degree}, not the expected {cfg.expected_cv_degree}; the "
                     f"'chosen' fit is drawn at d = {cv_degree}")
    drawn = [(role, resolve_degree(d, cv_degree)) for role, d in cfg.poly_fits]
    log("  fits drawn (role: degree): " + ", ".join(f"{role}: d = {d}" for role, d in drawn))
    if len({d for _, d in drawn}) < len(drawn):
        notes.append("polynomials: two roles share a degree (the CV choice equals another degree drawn)")
    log()
    log(f"  the same on the longer grid d = {degrees_wide[0]}..{degrees_wide[-1]} (figures poly_cv_wide; the "
        f"high degrees are ill-conditioned, see the condition numbers below for d <= {degrees[-1]}):")
    log("\n".join(score_lines(poly_wide, degrees_wide, "{:d}")))
    log("\n".join(choice_lines(poly_wide, degrees_wide, "d", "the lowest degree")))
    log("\n".join(clipped_lines(poly_wide, degrees_wide, cfg.poly_cv_limits, "d")))
    log()
    log("  condition number of the polynomial design (centred columns of z^1..z^d, z the standardised age):")
    log("\n".join(condition_lines(age, cfg)))
    log()
    log("  does standardise_basis change the least-squares fits? (it must not)")
    lines, invariant = invariance_lines(age, pace, cfg)
    log("\n".join(lines))
    if not invariant:
        notes.append("polynomials: the least-squares fits with and without standardised columns differ by more than "
                     "the tolerance at high degree (round-off of an ill-conditioned design, see the table)")
    log()
    log.rule("3. Gaussian basis functions (no intercept): training error and 5-fold CV against the number M", "-")
    lo, hi = cfg.gauss_cv_range
    log(f"  one knob, M, the number of Gaussians: centres np.linspace({lo:g}, {hi:g}, M), width s = spacing = "
        f"{hi - lo:g} / (M - 1) years, no intercept, the raw age; the scan over M = {n_centres[0]}..{n_centres[-1]} "
        f"is always computed.")
    log("\n".join(score_lines(gauss, n_centres, "{:d}", extra={"s = spacing": [(hi - lo) / (m - 1) for m in n_centres]})))
    log("\n".join(choice_lines(gauss, n_centres, "M", "the fewest Gaussians")))
    log("\n".join(clipped_lines(gauss, n_centres, cfg.gauss_cv_limits, "M")))
    flexible_m = cfg.gauss_flexible_n_centres
    log(f"  roles: chosen = the CV minimum, M = {cv_m}; flexible = M = {flexible_m} (Config value); the one-SE choice, "
        f"not drawn: M = {n_centres[gauss.one_se]}")
    log()
    # The two roles, then any other set a figure draws (slide 16: M = 15 in the chosen colour).
    drawn_sets = [(role, m) for role, m in (("chosen", cv_m), ("flexible", flexible_m))]
    for entry in figure_set:
        if entry["family"] in ("gauss_fit", "gauss_bases") and entry["set"] not in ("chosen", "flexible", "onese"):
            m = int(entry["set"])
            role = entry.get("role") or "none"
            if m not in (cv_m, flexible_m) and (f"drawn as {role}", m) not in drawn_sets:
                drawn_sets.append((f"drawn as {role}", m))
    for role, m in drawn_sets:
        spec = gauss_spec(m, cfg)
        lines = gauss_set_lines(age, pace, spec, role, gauss, n_centres.index(m), cfg)
        log("\n".join(lines))
        if "NO (clipped)" in lines[2]:
            notes.append(f"Gaussians: set {gauss_tag(spec)}: the components or the fit leave the pace axis "
                         f"{cfg.gauss_fit_limits[0]:g} to {cfg.gauss_fit_limits[1]:g} (clipped)")
    if flexible_m == cv_m:
        notes.append(f"Gaussians: the CV minimum is M = {cv_m}, the same as the flexible set")
    for name, scores, values in (("polynomials (d)", poly, degrees), ("Gaussians (M)", gauss, n_centres)):
        if scores.best in (0, len(values) - 1):
            notes.append(f"{name}: the CV minimum is at the edge of the grid ({values[scores.best]})")
    log()
    log.rule("4. Figures", "-")
    log(f"  {len(SAVED)} PDF(s)" + (" (minimal)" if cfg.minimal else "") + ":")
    for stem in SAVED:
        log(f"    {stem}{'_minimal' if cfg.minimal else ''}.pdf")
    log("  overlay check (one axes rectangle and the same limits per family):")
    log("\n".join(OVERLAY.lines(show=("pace", "gauss_fit"))))
    log("  clipping warnings: " + ("; ".join(WARNINGS) if WARNINGS else "none"))
    log()
    log.rule("5. To look at", "-")
    log("\n".join(f"  - {note}" for note in notes) if notes else "  nothing flagged")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / "L9_age_basis.txt")
    step_table = scores_table(step, "n_intervals", n_values, "step")
    merged = [step_merges(age, folds, n) for n in n_values]
    step_table["merged_full"] = [full for full, _ in merged]            # cut points removed (empty intervals)
    for j in range(len(folds)):
        step_table[f"merged_fold{j + 1}"] = [per_fold[j] for _, per_fold in merged]
    table = pd.concat([step_table, scores_table(poly, "degree", degrees, "polynomial")]
                      + [scores_table(gauss, "n_centres", n_centres, "gauss")]
                      + [scores_table(poly_wide, "degree", degrees_wide, "polynomial d = 1..20")],
                      ignore_index=True)
    # 6 significant digits: the last digits depend on the BLAS/LAPACK under numpy.
    table.to_csv(cfg.out_dir / "L9_age_basis.csv", index=False, float_format="%.6g")
    print(f"Saved table to {cfg.out_dir / 'L9_age_basis.csv'}")
    if not OVERLAY.ok():
        sys.exit("overlay check failed: see the report")
    plt.show()


if __name__ == "__main__":
    main()
