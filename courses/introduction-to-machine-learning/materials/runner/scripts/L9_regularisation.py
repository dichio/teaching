"""
Lecture 9, slides 25-28 (regularisation, regression example; the ridge
path is reused on Lecture 10, slide 6): ridge regression and the lasso of
pace on a polynomial basis of degree 20 of the age, on the runner age data.
Ridge: the fit at three penalties, the coefficient path, training error and
5-fold cross-validation against the penalty, and the effective degrees of
freedom. Lasso: the coefficient path, which sits next to the ridge path and
reads the same way, and the 5-fold cross-validation over the same penalty
grid.

The outputs are named L9_age_ridge_* and L9_age_lasso_*.

Slide figures (the default FIGURE_SET makes exactly these, minimal = True:
<stem>_minimal.pdf in results/; the labels and the lambda boxes are
added on the slides):
    L9_age_ridge_fit-lam0             L9 slide 25: lambda = 0 (least squares)
    L9_age_ridge_fit-df2              L9 slide 25: lambda = 1000 (df 2.05)
    L9_age_ridge_fit-lamhat           L9 slides 26, 27: lambda_hat = 17.78
    L9_age_ridge_cv-lambda-train-cv   L9 slide 26: training and CV MSE
    L9_age_ridge_path                 L9 slides 26, 28; L10 slide 6
    L9_age_lasso_path                 L9 slide 28
Not on the slides (commented out in FIGURE_SET): the overlays of
fits, the other layers of the CV figures, the CV against df and
L9_age_ridge_df.

Figures (all families). Each family is built on one canvas and axes, so its
PDFs overlay (the fits also overlay the L9_age_basis.py figures).
    L9_age_ridge_fit-<lams>           the ridge fit at lambda = 0 ("lam0":
                                      least squares, the d = 20 fit of
                                      L9_age_basis.py; role flexible),
                                      lambda_hat ("lamhat", the CV minimum;
                                      chosen) and the grid value whose df
                                      is closest to rigid_df = 2 ("df2";
                                      rigid), one PDF each and overlays
    L9_age_ridge_path                 the coefficients beta_j(lambda)
                                      against lambda, a brown vertical
                                      line at lambda_hat
    L9_age_ridge_cv-<axis>-<layers>   training MSE and CV MSE +- SE against
                                      lambda (axis "lambda": log axis,
                                      reversed, so that flexibility grows
                                      to the right as in Lecture 8) or
                                      against the effective degrees of
                                      freedom (axis "df"); layers train,
                                      cv, best, onese; lambda = 0 as
                                      diamonds past the flexible end of
                                      the axis (lambda axis: a tick "0"
                                      beyond 1e-10; df axis: df = 21)
    L9_age_ridge_df                   df(lambda) against lambda, dotted
                                      lines at the df of the polynomial
                                      fits d = 2, 6 (d + 1; 6 the CV choice), a brown marker
                                      at lambda_hat
    L9_age_lasso_path                 the lasso coefficients beta_j(lambda)
                                      against lambda, thin grey lines, a
                                      brown vertical line at the lasso's
                                      lambda_hat, a black line at 0; canvas,
                                      margins, colours and x range as
                                      L9_age_ridge_path; no lambda = 0 point
                                      (that of the ridge path is least
                                      squares; the lasso at lambda = 0 is the
                                      same fit, with coefficients far beyond
                                      the axis) and so no "0" tick; the lasso
                                      grid stops at lasso_lambda_min = 1e-6,
                                      the cut of the ridge figures.

Data: data/runner_age.csv, the columns age_years and pace_min_per_km only
(runner/src/age.py load_age_data; no oracle in Lecture 9).

Method (runner/src/age.py fit_basis_model, common/basis.py ridge_fit).
Basis phi_j = z^j, j = 1..20 (M = 20), z the standardised age; the columns
z^j are standardised too (standardise_basis = True; ISL 6.2.1), each with
the mean and sd (ddof = 0) of the data the model is fitted on (inside CV:
the training fold).
Ridge minimises RSS + lambda ||beta||^2 with the intercept not penalised:
beta_hat = (Phi^T Phi + lambda I)^{-1} Phi^T y on centred columns and
centred y (computed from the SVD, no inverse). The coefficients of the
path are those of the standardised columns. Effective degrees of freedom
df(lambda) = 1 + sum_j d_j^2 / (d_j^2 + lambda) (the trace of the hat
matrix; the 1 is the intercept), from M + 1 = 21 at lambda = 0 to 1.
The lasso minimises RSS + lambda sum_j |beta_j| (the scale of the ridge
penalty), intercept not penalised: y and the columns are centred and
beta_hat_0 = mean(y) (with the columns' means subtracted in the
prediction). sklearn.linear_model.Lasso minimises (1 / 2 n) RSS + alpha
sum_j |beta_j|, hence alpha = lambda / (2 n), n the number of points the
model is fitted on (150, or 120 in a CV fold). lambda_max = 2 max_j
|Phi_j^T (y - mean(y))| is the smallest lambda at which all the
coefficients are 0. Paths are solved from large to small lambda with warm
starts (one Lasso object, warm_start = True, the same recursion as
sklearn.linear_model.lasso_path, which does not say at which alpha a
ConvergenceWarning occurs); max_iter is large and tol small because the
columns are highly collinear. Every ConvergenceWarning is recorded with its
lambda (all fits) and listed in the report; none is silenced. The lasso
path is computed on lasso_n_path log-spaced values from lambda_max to
lasso_lambda_min, plus the CV grid and lambda_hat.
Cross-validation: the folds of L9_age_basis.py (kfold_indices(150, 5,
default_rng([random_seed, 9, 1]))), the same for every lambda and both
methods; every standardisation inside a fold uses its training part.
lambda_hat = the penalty of the grid with the minimum CV MSE (ridge: the
whole grid; lasso: the grid values >= lasso_lambda_min); one-SE rule: the
LARGEST lambda within one SE of the minimum (the simplest model).

Penalty grid np.logspace(-10, 4, 57) (4 values per decade), down to 1e-10
so that the flexible arm of the ridge CV curve is visible; lambda = 0 (no
penalty) is computed separately and drawn as its own marker.

Colours and layout: as L9_age_basis.py (fits drawn over the range of the
data only, age axis 10 to 82) (ROLE_COLORS, the error-curve
styles, 12 x 8 cm with the L6 margins, the fixed age and pace axes of
AgeSetup). In the overlay of fits the lambda_hat fit can be thick (chosen_lw) and the
others thin (other_lw), colours unchanged: off by default (emphasise_chosen, or
emphasise in a FIGURE_SET entry; stem suffix -emph). Ridge coefficient path: thin grey lines (path_colors = "grey") or one
colour per degree j from cmcrameri batlow (path_colors = "degree"). The
path and the error axes have fixed limits; what leaves them is in the
report; a CV value above the error axis is a triangle on its top edge.
minimal = True: <stem>_minimal.pdf without text (keep_tick_labels).

Output (results/): the PDFs (gitignored); L9_age_ridge.txt and
L9_age_ridge.csv (the ridge CV table with df and max |beta|) and
L9_age_lasso.txt (the lasso: CV, the coefficients at lambda_hat, the order
of entry, the comparison with ridge, convergence); tracked. No randomness
beyond the fold assignment.

Notation: lambda the penalty (penalty in code), alpha the sklearn penalty,
beta the coefficients, Phi the design matrix, M = 20, d the degree, j the
power of the age, df the effective degrees of freedom, n observations, K
folds.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from cmcrameri import cm as cmc
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedFormatter, FixedLocator, MultipleLocator
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.basis import ridge_effective_df  # noqa: E402
from common.data_io import Report  # noqa: E402
from common.fitting import cv_summary, one_se_choice  # noqa: E402
from common.plot_style import (  # noqa: E402
    ROLE_COLORS, ZERO_PENALTY_KWARGS, OverlayCheck, apply_style, draw_error_curves, draw_zero_penalty_points,
    penalty_axis, save_pdf, zero_penalty_position,
)
from runner.src.age import (  # noqa: E402
    AGE_DATA_PATH, AGE_STREAM, CHOSEN_LW, FOLD_STREAM, LEGEND_KWARGS, OTHER_LW, AgeSetup, KnobScores, age_folds,
    age_pace_axes, apply_age_style, draw_fit, draw_runners, emphasis_style, emphasis_suffix, fit_ages, error_axis,
    fit_basis_model, knob_scores, load_age_data, new_age_figure, polynomial, score_lines, scores_table, stream_lines,
)
from runner.src.analysis import RESULTS_DIR  # noqa: E402

STEM = "L9_age_ridge"                # the ridge figures and the ridge report and table
LASSO_STEM = "L9_age_lasso"          # the lasso figure and the lasso report


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    setup: AgeSetup = AgeSetup()               # seed, folds, the age and pace axes (shared with L9_age_basis.py)
    ridge_degree: int = 20                     # M = 20 polynomial basis functions (ridge and lasso)
    standardise_basis: bool = True             # standardise the columns z^j before ridge and the lasso (ISL 6.2.1)
    penalties: np.ndarray = field(default_factory=lambda: np.logspace(-10, 4, 57))   # the lambda grid
    # (role, penalty) of the fits drawn: "zero" = lambda 0 (least squares), "cv" = lambda_hat, "rigid" = the grid
    # value whose effective df is closest to rigid_df.
    fit_penalties: tuple = (("flexible", "zero"), ("chosen", "cv"), ("rigid", "rigid"))
    rigid_df: float = 2.0
    # Overlays of fits: with emphasise_chosen the lambda_hat fit is thick (chosen_lw) and the others thin (other_lw),
    # colours unchanged (off by default; a figure_set entry can set emphasise=True; stem suffix -emph).
    emphasise_chosen: bool = False
    chosen_lw: float = CHOSEN_LW
    other_lw: float = OTHER_LW
    plot_lambda_min: float | None = 1e-6       # plotting only: CV curves and path show lambda >= this (None: the whole grid)
    zero_offset_decades: float = 1.5           # lambda = 0 is drawn this many decades past the smallest lambda
    reverse_lambda_axis: bool = True           # lambda decreases to the right: flexibility grows to the right
    path_colors: str = "grey"                  # "grey": every coefficient thin grey; "degree": batlow by degree j
    path_limits: tuple = (-15.0, 15.0)         # beta axis of the paths (fixed; larger coefficients are clipped)
    cv_limits: tuple = (0.0, 0.9)              # MSE axis of L9_age_ridge_cv (fixed; CV above it: a triangle on the edge)
    error_tick_step: float = 0.2
    df_reference_degrees: tuple = (2, 6)       # dotted lines of L9_age_ridge_df at d + 1 (6 = the CV choice of L9_age_basis.py)
    trace_check_small: float = 1e-4            # the small lambda of the df = trace(H) check (well conditioned)
    mark_one_se_choice: bool = True            # the open star of the "onese" layer (False: the band only)
    # The lasso: its path and CV use the grid values >= lasso_lambda_min (the cut of the ridge figures).
    lasso_lambda_min: float = 1e-6
    lasso_n_path: int = 200                    # log-spaced lambdas of the lasso path between lambda_max and lasso_lambda_min
    lasso_max_iter: int = 100_000              # coordinate descent iterations per lambda (the columns are highly collinear)
    lasso_tol: float = 1e-6                    # sklearn's tol (duality gap relative to the variance of y; 1e-10 is out of reach here)
    minimal: bool = True                       # True: no text; <stem>_minimal.pdf
    keep_tick_labels: bool = True
    data_path: Path = AGE_DATA_PATH
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry. Default: exactly the slide figures.
FIGURE_SET = [
    dict(family="fit", penalties=("zero",)),                                   # L9 slide 25
    dict(family="fit", penalties=("rigid",)),                                  # L9 slide 25
    dict(family="fit", penalties=("cv",)),                                     # L9 slides 26, 27
    dict(family="cv", x_axis="lambda", layers=("train", "cv")),                # L9 slide 26
    dict(family="path"),                                                       # L9 slides 26, 28; L10 slide 6
    dict(family="lasso_path"),                                                 # L9 slide 28
    # Not on the slides:
    # dict(family="fit", penalties=("zero", "cv")),
    # dict(family="fit", penalties=("zero", "cv", "rigid")),
    # dict(family="fit", penalties=("zero", "cv", "rigid"), emphasise=True),        # lambda_hat thick (stem ...-emph)
    # dict(family="fit", penalties=("cv", "rigid")),
    # dict(family="cv", x_axis="lambda", layers=("train",)),
    # dict(family="cv", x_axis="lambda", layers=("train", "cv", "best")),
    # dict(family="cv", x_axis="lambda", layers=("train", "cv", "best", "onese")),
    # dict(family="cv", x_axis="lambda", layers=("train", "cv", "onese")),
    # dict(family="cv", x_axis="df", layers=("train",)),
    # dict(family="cv", x_axis="df", layers=("train", "cv")),
    # dict(family="cv", x_axis="df", layers=("train", "cv", "best")),
    # dict(family="cv", x_axis="df", layers=("train", "cv", "best", "onese")),
    # dict(family="df"),
]


# ----------------------------------------------------------------------
# Ridge: models
# ----------------------------------------------------------------------
def ridge_fitter(penalty: float, cfg: Config):
    """fitter(age, pace) -> the ridge fit on the degree-ridge_degree polynomial basis at this penalty."""
    return lambda age, pace: fit_basis_model(age, pace, polynomial(cfg.ridge_degree), penalty=penalty,
                                             standardise_input=True, standardise_basis=cfg.standardise_basis)


def resolve_penalty(name, named: dict) -> float:
    """The penalty of a name of fit_penalties ("zero", "cv", "rigid"; named holds them), or a number as is."""
    return named.get(name, name)


def penalty_tag(name, cfg: Config) -> str:
    """The part of a file name for a named penalty: lam0, lamhat, df<rigid_df>."""
    tags = {"zero": "lam0", "cv": "lamhat", "rigid": f"df{cfg.rigid_df:g}"}
    return tags[name] if name in tags else f"lam{float(name):g}"


def plotted_mask(cfg: Config) -> np.ndarray:
    """Grid points drawn on the lambda axis of the CV curves and the paths (plot_lambda_min; the fits and CV use all)."""
    if cfg.plot_lambda_min is None:
        return np.ones(len(cfg.penalties), dtype=bool)
    return cfg.penalties >= cfg.plot_lambda_min * (1.0 - 1e-9)


def zero_position(cfg: Config, plotted: bool = False) -> float:
    """Where lambda = 0 is drawn on the log lambda axis (common.plot_style.zero_penalty_position); plotted: relative
    to the cut grid of the CV curves and the path."""
    grid = cfg.penalties[plotted_mask(cfg)] if plotted else cfg.penalties
    return zero_penalty_position(grid, cfg.zero_offset_decades)


def hat_trace(design: np.ndarray, penalty: float) -> float:
    """
    trace of the hat matrix H = 1 1^T / n + Phi_c (Phi_c^T Phi_c + lambda I)^{-1} Phi_c^T, Phi_c the centred
    basis, built explicitly (np.linalg.solve; lambda = 0: the pseudo-inverse): the check of ridge_effective_df.
    """
    centred = design - design.mean(axis=0)
    n, n_basis = centred.shape
    if penalty == 0:
        hat = centred @ np.linalg.pinv(centred)
    else:
        hat = centred @ np.linalg.solve(centred.T @ centred + penalty * np.eye(n_basis), centred.T)
    return float(np.trace(hat) + 1.0)


# ----------------------------------------------------------------------
# Ridge: figures
# ----------------------------------------------------------------------
OVERLAY = OverlayCheck()             # axes of every saved ridge figure, by family (reset in run_ridge())
WARNINGS = []                        # clipping warnings of save_pdf (reset in run_ridge())
SAVED = []                           # the ridge stems written (reset in run_ridge())


def save(fig, family: str, stem: str, cfg: Config) -> None:
    OVERLAY.record(family, stem, fig)
    WARNINGS.extend(save_pdf(fig, cfg.out_dir, stem, minimal=cfg.minimal, keep_tick_labels=cfg.keep_tick_labels))
    SAVED.append(stem)


def lambda_axis(ax, cfg: Config, plotted: bool = False) -> None:
    """The log lambda axis with lambda = 0 as a tick "0" past its flexible end (common.plot_style.penalty_axis);
    plotted: the axis of the CV curves and the path, cut at plot_lambda_min (the same limits for both)."""
    penalty_axis(ax, cfg.penalties[plotted_mask(cfg)] if plotted else cfg.penalties, reverse=cfg.reverse_lambda_axis, offset_decades=cfg.zero_offset_decades)


def plot_fits(age, pace, names: tuple, named: dict, cfg: Config, emphasise: bool = None) -> None:
    """
    The ridge fits at the named penalties over the runners, each in the colour of its role. With emphasise (default
    cfg.emphasise_chosen, off) the lambda_hat fit is thick and the others thin.
    """
    emphasise = cfg.emphasise_chosen if emphasise is None else emphasise
    roles = {name: role for role, name in cfg.fit_penalties}
    fig, ax = new_age_figure()
    age_pace_axes(ax, cfg.setup)
    draw_runners(ax, age, pace)
    handles, labels = [], []
    for name in names:
        penalty = resolve_penalty(name, named)
        color = ROLE_COLORS.get(roles.get(name), "black")
        handles.append(draw_fit(ax, ridge_fitter(penalty, cfg)(age, pace), fit_ages(age, cfg.setup), cfg.setup,
                                color=color, **emphasis_style(roles.get(name) == "chosen", emphasise,
                                                              cfg.chosen_lw, cfg.other_lw)))
        labels.append(r"$\lambda$ = 0" if penalty == 0 else rf"$\lambda$ = {penalty:.0f}" if penalty >= 100
                      else rf"$\lambda$ = {penalty:.3g}"
                      + (r" ($\hat\lambda$)" if name == "cv" else ""))
    ax.legend(handles, labels, loc="upper center", ncols=min(len(handles), 2), **LEGEND_KWARGS)
    save(fig, "pace", f"{STEM}_fit-" + "-".join(penalty_tag(name, cfg) for name in names)
         + emphasis_suffix(emphasise, cfg.emphasise_chosen), cfg)


def plot_path(coefficients: np.ndarray, zero_coefficients: np.ndarray, penalty_hat: float, cfg: Config) -> None:
    """The ridge coefficient path: beta_j(lambda), one thin line per basis function, a brown vertical line at lambda_hat."""
    if cfg.path_colors not in ("grey", "degree"):
        raise ValueError(f"path_colors must be 'grey' or 'degree', not {cfg.path_colors!r}.")
    fig, ax = new_age_figure()
    n_basis = coefficients.shape[1]
    lo, hi = cfg.path_limits
    span = hi - lo
    mask = plotted_mask(cfg)
    for j in range(n_basis):
        color = "#929292" if cfg.path_colors == "grey" else cmc.batlow(j / max(n_basis - 1, 1) * 0.9)
        ax.plot(cfg.penalties[mask], np.clip(coefficients[mask, j], lo - 20 * span, hi + 20 * span), color=color, lw=0.9,
                zorder=3)
    # lambda = 0 (least squares): its coefficients as small dots at the "0" tick (those beyond the axis are not drawn).
    ax.plot(np.full(n_basis, zero_position(cfg, plotted=True)), zero_coefficients, ls="", marker="o", ms=2.5, color="#929292",
            zorder=3)
    ax.axhline(0.0, color="black", lw=0.5, zorder=1)
    ax.axvline(penalty_hat, color=ROLE_COLORS["chosen"], lw=1.5, zorder=2)
    lambda_axis(ax, cfg, plotted=True)
    ax.set_ylim(lo, hi)
    ax.set_ylabel(r"coefficients $\beta_j$")
    handles = [Line2D([], [], color=ROLE_COLORS["chosen"], lw=1.5)]
    labels = [r"$\hat\lambda$"]
    if cfg.path_colors == "degree":
        handles += [Line2D([], [], color=cmc.batlow(j / max(n_basis - 1, 1) * 0.9), lw=0.9) for j in (0, n_basis - 1)]
        labels += ["$j$ = 1", f"$j$ = {n_basis}"]
    ax.legend(handles, labels, loc="upper left", **LEGEND_KWARGS)
    save(fig, "path", f"{STEM}_path" + ("" if cfg.path_colors == "grey" else "-bydegree"), cfg)


def plot_cv(scores, zero_scores, df: np.ndarray, df_zero: float, x_axis: str, layers: tuple, cfg: Config) -> None:
    """
    Training MSE and CV MSE +- SE against lambda (log, reversed) or against df(lambda); lambda = 0 (zero_scores) as
    diamonds at the flexible end (the "0" tick, or df(0)): black the training error, grey the CV error (a triangle on
    the top edge if above the axis, as the curve's).
    """
    if x_axis not in ("lambda", "df"):
        raise ValueError(f"x_axis must be 'lambda' or 'df', not {x_axis!r}.")
    fig, ax = new_age_figure()
    limits = cfg.cv_limits
    # lambda axis: only the grid points >= plot_lambda_min are drawn (the scores, best and one-SE indices are unchanged)
    mask = plotted_mask(cfg) if x_axis == "lambda" else np.ones(len(df), dtype=bool)
    shift = int(np.argmax(mask))                      # index of the first plotted point (the mask is a tail of the grid)
    one_se = scores.one_se if cfg.mark_one_se_choice else None
    handles, labels = draw_error_curves(ax, (cfg.penalties if x_axis == "lambda" else df)[mask], scores.train[mask],
                                        scores.cv_mean[mask], scores.cv_se[mask], layers,
                                        best_index=scores.best - shift,
                                        one_se_index=None if one_se is None else one_se - shift, y_top=limits[1])
    x_zero = zero_position(cfg, plotted=True) if x_axis == "lambda" else df_zero
    zero_handles, zero_labels = draw_zero_penalty_points(ax, x_zero, zero_scores.train[0], zero_scores.cv_mean[0],
                                                         zero_scores.cv_se[0], layers, limits[1])
    handles += zero_handles
    labels += zero_labels
    if x_axis == "lambda":
        lambda_axis(ax, cfg, plotted=True)
    else:
        ax.set_xlim(0.0, cfg.ridge_degree + 2.0)
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.set_xlabel(r"effective df($\lambda$)")
    error_axis(ax, limits, cfg.error_tick_step)
    ax.legend(handles, labels, loc="lower left", ncols=2, columnspacing=1.0, **LEGEND_KWARGS)
    save(fig, f"cv_{x_axis}", f"{STEM}_cv-{x_axis}-" + "-".join(layers), cfg)


def plot_df(df: np.ndarray, df_zero: float, penalty_hat: float, df_hat: float, cfg: Config) -> None:
    """df(lambda) against lambda, dotted lines at the df of the polynomial fits, a brown marker at lambda_hat."""
    fig, ax = new_age_figure()
    ax.plot(cfg.penalties, df, color="black", lw=1.5, zorder=3)
    ax.plot(zero_position(cfg), df_zero, color="black", **ZERO_PENALTY_KWARGS)          # lambda = 0: df = M + 1
    for degree in cfg.df_reference_degrees:
        ax.axhline(degree + 1, color="black", ls=":", lw=1.0, zorder=1)
        ax.annotate(f"$d$ = {degree}", xy=(0.99, degree + 1), xycoords=("axes fraction", "data"), xytext=(0, 2),
                    textcoords="offset points", ha="right", va="bottom", fontsize=9)
    ax.plot(penalty_hat, df_hat, marker="o", ms=8, mfc=ROLE_COLORS["chosen"], mec="white", mew=0.8, ls="", zorder=5)
    lambda_axis(ax, cfg)
    ax.set_ylim(0.0, cfg.ridge_degree + 2.0)
    ax.yaxis.set_major_locator(MultipleLocator(4))
    ax.set_ylabel(r"df($\lambda$)")
    save(fig, "df", f"{STEM}_df", cfg)


# ----------------------------------------------------------------------
# Ridge: computation, figures and report
# ----------------------------------------------------------------------
def run_ridge(cfg: Config, figure_set: list) -> dict:
    """
    Ridge: scores, figures (the entries of figure_set), the report L9_age_ridge.txt and the table L9_age_ridge.csv.
    Returns the CV minimum (penalty, CV mean and SE, df, max |beta|) for the lasso's comparison.
    """
    OVERLAY.families.clear()
    WARNINGS.clear()
    SAVED.clear()
    setup = cfg.setup
    age, pace, columns_read = load_age_data(cfg.data_path)
    folds = age_folds(len(age), setup)
    penalties = np.asarray(cfg.penalties, dtype=float)
    notes = []

    # Scores along the grid (a larger lambda is a simpler model), and the path on all the data.
    scores = knob_scores([ridge_fitter(lam, cfg) for lam in penalties], age, pace, folds,
                         simplicity_order=np.argsort(np.argsort(-penalties)))
    penalty_hat, penalty_one_se = float(penalties[scores.best]), float(penalties[scores.one_se])
    models = [ridge_fitter(lam, cfg)(age, pace) for lam in penalties]
    coefficients = np.array([m.fit.coefficients for m in models])                 # (n_penalties, M)
    design = models[0].design(age)                    # the standardised basis on all the data (the same for every lambda)
    df = np.array([ridge_effective_df(design, lam) for lam in penalties])
    df_hat = float(df[scores.best])
    # lambda = 0 (least squares, the Part I fit of degree 20), scored on the same folds, outside the grid.
    zero_scores = knob_scores([ridge_fitter(0.0, cfg)], age, pace, folds, [0])
    zero_model = ridge_fitter(0.0, cfg)(age, pace)
    df_zero = ridge_effective_df(design, 0.0)
    # The rigid fit: the grid value whose effective df is closest to rigid_df.
    rigid_index = int(np.argmin(np.abs(df - cfg.rigid_df)))
    named = {"zero": 0.0, "cv": penalty_hat, "rigid": float(penalties[rigid_index])}

    for spec in figure_set:
        family = spec["family"]
        if family == "fit":
            plot_fits(age, pace, spec["penalties"], named, cfg, spec.get("emphasise"))
        elif family == "path":
            plot_path(coefficients, zero_model.fit.coefficients, penalty_hat, cfg)
        elif family == "cv":
            plot_cv(scores, zero_scores, df, df_zero, spec["x_axis"], spec["layers"], cfg)
        elif family == "df":
            plot_df(df, df_zero, penalty_hat, df_hat, cfg)
        else:
            raise ValueError(f"unknown figure family {family!r}.")

    log = Report()
    log.rule("L9_age_ridge: ridge regression on the runner age data (Lecture 9, slides 25-28)")
    log(f"  data           : {cfg.data_path.name}, n = {len(age)} runners; columns read: {', '.join(columns_read)}")
    log(f"  no oracle      : the true-pace column is not read (usecols); "
        f"{'PASS' if 'true_pace_min_per_km' not in columns_read else 'FAIL'}")
    log(f"  random_seed    : {setup.random_seed}; folds kfold_indices({len(age)}, {setup.n_folds}, default_rng("
        f"[{setup.random_seed}, {AGE_STREAM}, {FOLD_STREAM}])), sizes {[len(f) for f in folds]} (those of "
        f"L9_age_basis.py)")
    log("\n".join(stream_lines(setup)))
    log(f"  basis          : polynomial, degree {cfg.ridge_degree} (M = {cfg.ridge_degree}) of the standardised age; "
        f"columns standardised: {cfg.standardise_basis}")
    log(f"  penalty grid   : {len(penalties)} values, log-spaced from {penalties.min():g} to {penalties.max():g}")
    log(f"  objective      : RSS + lambda ||beta||^2, intercept not penalised")
    log()
    log.rule("1. Training error and 5-fold CV against lambda", "-")
    max_beta = np.abs(coefficients).max(axis=1)
    log("\n".join(score_lines(scores, penalties, "{:.3g}", extra={"df": df, "max |beta|": max_beta})))
    edge = scores.best in (0, len(penalties) - 1)
    log(f"  lambda_hat (minimum CV) = {penalty_hat:.4g}: CV MSE {scores.cv_mean[scores.best]:.4f} (SE "
        f"{scores.cv_se[scores.best]:.4f}), df = {df_hat:.2f}" + ("  [AT THE EDGE of the grid]" if edge else ""))
    within = penalties[scores.cv_mean <= scores.threshold]
    log(f"  one-SE rule: threshold {scores.threshold:.4f}; {len(within)} penalties within one SE (from "
        f"{within.min():.3g} to {within.max():.3g}); the choice (the largest) is lambda = {penalty_one_se:.4g}: "
        f"CV MSE {scores.cv_mean[scores.one_se]:.4f}, df = {df[scores.one_se]:.2f}")
    beyond = int(np.sum(scores.cv_mean > cfg.cv_limits[1]))
    log(f"  MSE axis {cfg.cv_limits[0]:g} to {cfg.cv_limits[1]:g} (fixed): {beyond} of {len(penalties)} CV values are "
        f"above it, drawn as triangles on the top edge (largest {scores.cv_mean.max():.4g})")
    log(f"  lambda = 0 (least squares, outside the grid, drawn at the '0' tick / at df = {df_zero:.0f}): training MSE "
        f"{zero_scores.train[0]:.4f}, CV MSE {zero_scores.cv_mean[0]:.6g} (SE {zero_scores.cv_se[0]:.6g})"
        + (" (above the axis: a triangle)" if zero_scores.cv_mean[0] > cfg.cv_limits[1] else ""))
    flexible_end = scores.cv_mean[np.argmin(penalties)]
    log(f"  flexible arm: CV MSE at the smallest lambda ({penalties.min():g}) {flexible_end:.4g}, "
        f"{flexible_end / scores.cv_mean[scores.best]:.3g} times the minimum")
    if edge:
        notes.append("lambda_hat is at the edge of the penalty grid")
    if beyond:
        notes.append(f"{beyond} of {len(penalties)} CV values are above the MSE axis")
    local_minima = [i for i in range(1, len(penalties) - 1)
                    if scores.cv_mean[i] < scores.cv_mean[i - 1] and scores.cv_mean[i] < scores.cv_mean[i + 1]]
    if len(local_minima) > 1:
        notes.append("the CV curve has several local minima, at lambda = "
                     + ", ".join(f"{penalties[i]:.3g}" for i in local_minima))
    log()
    log.rule("2. Fits drawn", "-")
    grid_ages = fit_ages(age, setup)                  # the fits are drawn over the data range
    for role, name in cfg.fit_penalties:
        lam = resolve_penalty(name, named)
        model = ridge_fitter(lam, cfg)(age, pace)
        prediction, curve = model.predict(age), model.predict(grid_ages)
        clipped = int(np.sum((curve < setup.pace_limits[0]) | (curve > setup.pace_limits[1])))
        log(f"  {role:>9} ({name}, {penalty_tag(name, cfg)}): lambda = {lam:.4g}, df = "
            f"{ridge_effective_df(design, lam):.2f}, training MSE {np.mean((prediction - pace) ** 2):.4f}, fitted pace "
            f"at the runners from {prediction.min():.2f} to {prediction.max():.2f} min/km (the mean pace is "
            f"{pace.mean():.2f}); over the data range {curve.min():.2f} to {curve.max():.2f}, {clipped} of "
            f"{len(curve)} curve points outside the pace axis")
    log(f"  rigid: the grid value with df closest to rigid_df = {cfg.rigid_df:g} is lambda = "
        f"{penalties[rigid_index]:.4g}, df = {df[rigid_index]:.3f}")
    part1 = fit_basis_model(age, pace, polynomial(cfg.ridge_degree), standardise_input=True,
                            standardise_basis=False)
    log(f"  lambda = 0 is the least-squares fit of degree {cfg.ridge_degree} of L9_age_basis.py (columns not "
        f"standardised there): max |difference| at the runners "
        f"{np.max(np.abs(zero_model.predict(age) - part1.predict(age))):.2e} min/km; max |beta| (standardised "
        f"columns) {np.abs(zero_model.fit.coefficients).max():.4g}")
    log()
    log.rule("3. Coefficient path", "-")
    inside = np.abs(coefficients).max(axis=1) <= max(abs(cfg.path_limits[0]), abs(cfg.path_limits[1]))
    log(f"  beta axis {cfg.path_limits[0]:g} to {cfg.path_limits[1]:g} (fixed); max |beta_j| is inside it for "
        f"{int(inside.sum())} of {len(penalties)} penalties"
        + (f" (lambda >= {penalties[inside].min():.3g})" if inside.any() else "")
        + f"; max |beta| per lambda is in the table above (largest {max_beta.max():.4g} at lambda = "
        f"{penalties[np.argmax(max_beta)]:.3g}); colours: {cfg.path_colors}")
    zero_beta = zero_model.fit.coefficients
    log(f"  lambda = 0 (dots at the '0' tick): {int(np.sum(np.abs(zero_beta) <= cfg.path_limits[1]))} of "
        f"{len(zero_beta)} coefficients inside the axis, the others beyond it (max |beta| {np.abs(zero_beta).max():.4g})")
    log()
    log.rule("4. Effective degrees of freedom and conditioning", "-")
    log(f"  df(lambda) from {df.max():.2f} (lambda = {penalties[np.argmax(df)]:g}) to {df.min():.2f} (lambda = "
        f"{penalties[np.argmin(df)]:g}); at lambda = 0: {df_zero:.0f} = M + 1")
    log("  df = trace of the hat matrix (built explicitly), tolerance 1e-6:")
    trace_ok = True
    for name, lam in (("small", cfg.trace_check_small), ("lambda_hat", penalty_hat), ("rigid", named["rigid"])):
        formula, trace = ridge_effective_df(design, lam), hat_trace(design, lam)
        trace_ok &= abs(formula - trace) < 1e-6
        log(f"    lambda = {lam:.4g} ({name}): df {formula:.6f}, trace(H) {trace:.6f}, difference "
            f"{abs(formula - trace):.1e}: {'PASS' if abs(formula - trace) < 1e-6 else 'FAIL'}")
    if not trace_ok:
        notes.append("df differs from the trace of the hat matrix beyond the tolerance")
    lam = float(penalties.min())
    log(f"    (not checked at the smallest lambda, {lam:g}: there the explicit (Phi^T Phi + lambda I)^-1 is too "
        f"ill-conditioned to be a reference; df {ridge_effective_df(design, lam):.6f} from the SVD, trace(H) "
        f"{hat_trace(design, lam):.6f} from np.linalg.solve)")
    singular = np.linalg.svd(design - design.mean(axis=0), compute_uv=False)
    log("  condition number of Phi^T Phi + lambda I (Phi the centred, standardised basis; from its singular values "
        "d_j: (d_max^2 + lambda) / (d_min^2 + lambda)):")
    for label, lam in (("lambda = 0", 0.0), (f"lambda_hat = {penalty_hat:.4g}", penalty_hat)):
        log(f"    {label}: {(singular.max() ** 2 + lam) / (singular.min() ** 2 + lam):.4g}")
    log(f"    (d_max^2 = {singular.max() ** 2:.4g}, d_min^2 = {singular.min() ** 2:.4g}: with lambda > 0 the matrix "
        f"is always invertible, its smallest eigenvalue being at least lambda)")
    log()
    log.rule("5. Figures", "-")
    log(f"  {len(SAVED)} PDF(s)" + (" (minimal)" if cfg.minimal else "") + ":")
    for stem in SAVED:
        log(f"    {stem}{'_minimal' if cfg.minimal else ''}.pdf")
    log("  overlay check (one axes rectangle and the same limits per family):")
    log("\n".join(OVERLAY.lines(show=("pace",))))
    log("  clipping warnings: " + ("; ".join(WARNINGS) if WARNINGS else "none"))
    log()
    log.rule("6. To look at", "-")
    log("\n".join(f"  - {note}" for note in notes) if notes else "  nothing flagged")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / f"{STEM}.txt")
    table = scores_table(scores, "penalty", penalties, f"ridge, polynomial degree {cfg.ridge_degree}")
    table.insert(6, "df", df)
    table.insert(7, "max_abs_beta", max_beta)
    # 6 significant digits: the last digits depend on the BLAS/LAPACK under numpy.
    table.to_csv(cfg.out_dir / f"{STEM}.csv", index=False, float_format="%.6g")
    print(f"Saved table to {cfg.out_dir / (STEM + '.csv')}")
    if not OVERLAY.ok():
        sys.exit("overlay check failed: see the report")
    return dict(penalty=penalty_hat, cv_mean=float(scores.cv_mean[scores.best]), cv_se=float(scores.cv_se[scores.best]),
                df=df_hat, max_beta=float(max_beta[scores.best]))


# ----------------------------------------------------------------------
# The lasso on a centred design
# ----------------------------------------------------------------------
def lasso_path(design: np.ndarray, y: np.ndarray, penalties: np.ndarray, cfg: Config) -> tuple:
    """
    (coefficients, warnings): the lasso RSS + lambda sum |beta_j| (intercept not penalised) at the penalties, which
    must be in decreasing order (warm starts). design: the n x M basis (any column means; centred here), y: the
    responses. coefficients is (n_penalties, M); warnings is a list of (lambda, message) for every ConvergenceWarning.
    alpha = lambda / (2 n): sklearn minimises (1 / 2 n) RSS + alpha sum |beta_j|.
    """
    centred = design - design.mean(axis=0)
    y_centred = y - y.mean()
    n = len(y)
    model = Lasso(alpha=1.0, fit_intercept=False, warm_start=True, max_iter=cfg.lasso_max_iter, tol=cfg.lasso_tol)
    coefficients, issues = [], []
    for lam in penalties:
        model.set_params(alpha=lam / (2.0 * n))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(centred, y_centred)
        issues += [(float(lam), str(w.message).split("\n")[0]) for w in caught if issubclass(w.category, ConvergenceWarning)]
        coefficients.append(model.coef_.copy())
    return np.array(coefficients), issues


def parse_gap(message: str) -> tuple:
    """(duality gap, tolerance) from sklearn's ConvergenceWarning message, or (nan, nan) if not found."""
    match = re.search(r"Duality gap: ([0-9.eE+-]+), tolerance: ([0-9.eE+-]+)", message)
    return (float(match.group(1)), float(match.group(2))) if match else (float("nan"), float("nan"))


def issue_lines(issues: list, indent: str) -> list:
    """One report line per fold (0 = all the data) with warnings: how many, the lambdas, the largest gap / tol."""
    lines = []
    for fold in sorted({fold for fold, _, _ in issues}):
        found = [(lam, *parse_gap(message)) for k, lam, message in issues if k == fold]
        ratios = [gap / tol for _, gap, tol in found]
        lines.append(f"{indent}{'all data' if fold == 0 else f'fold {fold}'}: {len(found)} warning(s), lambda from "
                     f"{max(l for l, _, _ in found):.3g} down to {min(l for l, _, _ in found):.3g}, max gap / tol "
                     f"{max(ratios):.3g}; lambdas: " + ", ".join(f"{lam:.3g}" for lam, _, _ in found))
    return lines


def lambda_max(design: np.ndarray, y: np.ndarray) -> float:
    """The smallest penalty at which every lasso coefficient is 0: 2 max_j |Phi_j^T (y - mean(y))| (Phi centred)."""
    centred = design - design.mean(axis=0)
    return float(2.0 * np.abs(centred.T @ (y - y.mean())).max())


def standardised_design(age_train: np.ndarray, pace_train: np.ndarray, cfg: Config):
    """The BasisModel whose design() standardises the age and the columns with the mean and sd of the training data."""
    return fit_basis_model(age_train, pace_train, polynomial(cfg.ridge_degree), standardise_input=True,
                           standardise_basis=cfg.standardise_basis)


def lasso_predictions(age_train, pace_train, age_eval, penalties, cfg: Config) -> tuple:
    """(predictions (n_penalties, n_eval), warnings): the lasso path fitted on the training data, evaluated at age_eval."""
    basis_model = standardised_design(age_train, pace_train, cfg)
    design = basis_model.design(age_train)
    coefficients, issues = lasso_path(design, pace_train, penalties, cfg)
    centred_eval = basis_model.design(age_eval) - design.mean(axis=0)
    return pace_train.mean() + coefficients @ centred_eval.T, issues


def lasso_cv(age, pace, folds, penalties, cfg: Config) -> tuple:
    """
    (KnobScores, warnings): training MSE (fit on all the data), the K-fold validation MSE per fold, CV mean and SE,
    the minimum and the one-SE choice along the decreasing penalties. The standardisation is fitted on the training
    part of every fold; the warnings are (fold, lambda, message), fold 0 being the fit on all the data.
    """
    issues = []
    prediction, found = lasso_predictions(age, pace, age, penalties, cfg)
    issues += [(0, lam, message) for lam, message in found]
    train = np.mean((prediction - pace) ** 2, axis=1)
    all_idx = np.arange(len(pace))
    fold_mse = []
    for k, val_idx in enumerate(folds, start=1):
        train_idx = np.setdiff1d(all_idx, val_idx)
        prediction, found = lasso_predictions(age[train_idx], pace[train_idx], age[val_idx], penalties, cfg)
        issues += [(k, lam, message) for lam, message in found]
        fold_mse.append(np.mean((prediction - pace[val_idx]) ** 2, axis=1))
    fold_mse = np.array(fold_mse)
    cv_mean, cv_se = cv_summary(fold_mse)
    scores = KnobScores(train=train, fold_mse=fold_mse, cv_mean=cv_mean, cv_se=cv_se, best=int(np.argmin(cv_mean)),
                        one_se=one_se_choice(cv_mean, cv_se, np.argsort(np.argsort(-penalties))))
    return scores, issues


def plot_lasso_path(penalties: np.ndarray, coefficients: np.ndarray, penalty_hat: float, cfg: Config) -> str:
    """
    The lasso coefficient path as plot_path (ridge): one thin grey line per power j, a brown vertical line at
    lambda_hat, a black line at 0; the x range and the ticks of the ridge path, without the "0" tick. Returns the
    clipping warning of save_pdf ("" if none).
    """
    fig, ax = new_age_figure()
    lo, hi = cfg.path_limits
    span = hi - lo
    for j in range(coefficients.shape[1]):
        ax.plot(penalties, np.clip(coefficients[:, j], lo - 20 * span, hi + 20 * span), color="#929292", lw=0.9, zorder=3)
    ax.axhline(0.0, color="black", lw=0.5, zorder=1)
    ax.axvline(penalty_hat, color=ROLE_COLORS["chosen"], lw=1.5, zorder=2)
    # The axis of the ridge path (its plotted grid, its lambda = 0 position for the left limit), then without the
    # tick "0" and the dotted break line: there is no lambda = 0 point here.
    ridge_grid = cfg.penalties[plotted_mask(cfg)]
    penalty_axis(ax, ridge_grid, reverse=cfg.reverse_lambda_axis, offset_decades=cfg.zero_offset_decades)
    ax.lines[-1].remove()
    ax.xaxis.set_major_locator(FixedLocator(ax.xaxis.get_major_locator().locs[:-1]))
    ax.xaxis.set_major_formatter(FixedFormatter(ax.xaxis.get_major_formatter().seq[:-1]))
    ax.set_ylim(lo, hi)
    ax.set_ylabel(r"coefficients $\beta_j$")
    ax.legend([Line2D([], [], color=ROLE_COLORS["chosen"], lw=1.5)], [r"$\hat\lambda$"], loc="upper left", **LEGEND_KWARGS)
    warnings_ = save_pdf(fig, cfg.out_dir, f"{LASSO_STEM}_path", minimal=cfg.minimal, keep_tick_labels=cfg.keep_tick_labels)
    return "; ".join(warnings_)


# ----------------------------------------------------------------------
# The lasso: computation, figure and report
# ----------------------------------------------------------------------
def run_lasso(cfg: Config, figure_set: list, cv_ridge: dict) -> None:
    """The lasso: CV, path, the figure (if figure_set has the lasso_path entry) and the report L9_age_lasso.txt."""
    setup = cfg.setup
    age, pace, columns_read = load_age_data(cfg.data_path)
    n = len(age)
    folds = age_folds(n, setup)
    notes = []

    # CV grid: the ridge grid from lasso_lambda_min up, decreasing (large lambda = simple, first for the warm starts).
    grid = np.sort(np.asarray(cfg.penalties, dtype=float)[np.asarray(cfg.penalties) >= cfg.lasso_lambda_min * (1 - 1e-9)])[::-1]
    scores, cv_issues = lasso_cv(age, pace, folds, grid, cfg)
    penalty_hat, penalty_one_se = float(grid[scores.best]), float(grid[scores.one_se])

    # The path on all the data: lambda_max down to lasso_lambda_min, plus the CV grid and lambda_hat (decreasing, unique).
    full_model = standardised_design(age, pace, cfg)
    design = full_model.design(age)
    lam_max = lambda_max(design, pace)
    path_grid = np.unique(np.concatenate([np.logspace(np.log10(lam_max), np.log10(cfg.lasso_lambda_min), cfg.lasso_n_path),
                                          grid]))[::-1]
    coefficients, path_issues = lasso_path(design, pace, path_grid, cfg)
    hat_index = int(np.argmin(np.abs(np.log(path_grid / penalty_hat))))
    beta_hat = coefficients[hat_index]
    powers = np.arange(1, cfg.ridge_degree + 1)
    nonzero = beta_hat != 0.0

    clipping, drawn = "", False
    for spec in figure_set:
        if spec["family"] == "lasso_path":
            clipping, drawn = plot_lasso_path(path_grid, coefficients, penalty_hat, cfg), True
        else:
            raise ValueError(f"unknown figure family {spec['family']!r}.")

    # Order of entry: the first penalty of the (decreasing) path at which a coefficient is non zero.
    entered = (coefficients != 0.0)
    entry_index = np.where(entered.any(axis=0), entered.argmax(axis=0), len(path_grid))
    order = np.argsort(entry_index, kind="stable")
    order = order[entry_index[order] < len(path_grid)]

    log = Report()
    log.rule("L9_age_lasso: the lasso on the runner age data (Lecture 9, slide 28)")
    log(f"  data           : {cfg.data_path.name}, n = {n} runners; columns read: {', '.join(columns_read)}")
    log(f"  no oracle      : the true-pace column is not read (usecols); "
        f"{'PASS' if 'true_pace_min_per_km' not in columns_read else 'FAIL'}")
    log(f"  setup          : that of L9_age_ridge.py (CONFIG): random_seed {setup.random_seed}, {setup.n_folds} folds of sizes "
        f"{[len(f) for f in folds]} (age_folds)")
    log("\n".join(stream_lines(setup)))
    log(f"  basis          : polynomial, degree {cfg.ridge_degree}, so M = {cfg.ridge_degree} features (powers 1..{cfg.ridge_degree} of the "
        f"standardised age); columns standardised: {cfg.standardise_basis} (on the training fold inside CV)")
    log("  objective      : RSS + lambda sum_j |beta_j|, intercept not penalised (y and the columns centred, beta_0 = mean(y))")
    log(f"  alpha <-> lambda: sklearn Lasso minimises (1 / 2n) RSS + alpha sum_j |beta_j|, so alpha = lambda / (2 n): "
        f"n = {n} for the fits on all the data (alpha = lambda / {2 * n}), n = {n - len(folds[0])} in a CV fold")
    log(f"  lambda_max     : {lam_max:.6g} (= 2 max_j |Phi_j^T (y - mean(y))|; all the coefficients are 0 for lambda >= it)")
    log(f"  solver         : Lasso(fit_intercept = False, warm_start = True, max_iter = {cfg.lasso_max_iter}, tol = {cfg.lasso_tol:g}), "
        f"penalties decreasing")
    log(f"  path grid      : {len(path_grid)} values, log-spaced from lambda_max = {lam_max:.4g} to lambda_min = "
        f"{cfg.lasso_lambda_min:g} ({cfg.lasso_n_path} points) plus the CV grid and lambda_hat")
    log(f"  CV grid        : {len(grid)} values, those of the ridge grid (logspace(-10, 4, 57)) from {grid.min():g} to {grid.max():g}"
        f"; the lasso is not run below lambda_min = {cfg.lasso_lambda_min:g}, where the ridge figures are cut")
    log()
    log.rule("1. Training error and 5-fold CV against lambda", "-")
    non_zero_count = np.array([int(np.count_nonzero(coefficients[np.argmin(np.abs(np.log(path_grid / lam)))])) for lam in grid])
    max_beta = np.array([np.abs(coefficients[np.argmin(np.abs(np.log(path_grid / lam)))]).max() for lam in grid])
    log("\n".join(score_lines(scores, grid, "{:.3g}", extra={"non-zero": non_zero_count, "max |beta|": max_beta})))
    edge = scores.best in (0, len(grid) - 1)
    log(f"  lambda_hat (minimum CV) = {penalty_hat:.4g}: CV MSE {scores.cv_mean[scores.best]:.4f} (SE "
        f"{scores.cv_se[scores.best]:.4f})" + ("  [AT THE EDGE of the grid]" if edge else ""))
    within = grid[scores.cv_mean <= scores.threshold]
    log(f"  one-SE rule: threshold {scores.threshold:.4f}; {len(within)} penalties within one SE (from {within.min():.3g} to "
        f"{within.max():.3g}); the choice (the largest) is lambda = {penalty_one_se:.4g}: CV MSE "
        f"{scores.cv_mean[scores.one_se]:.4f}, {non_zero_count[scores.one_se]} non-zero coefficients")
    if edge:
        notes.append("lambda_hat is at the edge of the penalty grid")
    local_minima = [i for i in range(1, len(grid) - 1)
                    if scores.cv_mean[i] < scores.cv_mean[i - 1] and scores.cv_mean[i] < scores.cv_mean[i + 1]]
    if len(local_minima) > 1:
        notes.append("the CV curve has several local minima, at lambda = " + ", ".join(f"{grid[i]:.3g}" for i in local_minima))
    log()
    log.rule("2. The lasso at lambda_hat", "-")
    log(f"  lambda_hat = {penalty_hat:.4g} (alpha = {penalty_hat / (2 * n):.4g} on all the data): "
        f"{int(nonzero.sum())} of {cfg.ridge_degree} coefficients non-zero")
    log(f"  non-zero powers j: {', '.join(str(j) for j in powers[nonzero])}" if nonzero.any() else "  non-zero powers j: none")
    log("  coefficients beta_j (standardised columns): " + ", ".join(f"j={j}: {b:.4g}" for j, b in zip(powers[nonzero], beta_hat[nonzero])))
    log(f"  max |beta_j| at lambda_hat: {np.abs(beta_hat).max():.4g}")
    log(f"  training MSE {scores.train[scores.best]:.4f} (fit on all the data)")
    log()
    log.rule("3. Order in which the powers enter the model as lambda decreases", "-")
    log(f"  on the path grid (resolution {np.log10(path_grid[0] / path_grid[1]) if len(path_grid) > 1 else 0:.3f} decade or finer); "
        f"first five, with the first grid lambda at which the coefficient is non-zero:")
    for rank, j in enumerate(order[:5], start=1):
        log(f"    {rank}. power j = {powers[j]}: enters at lambda <= {path_grid[entry_index[j]]:.4g}")
    log(f"  powers still at 0 at lambda_min = {cfg.lasso_lambda_min:g}: "
        + (", ".join(str(j) for j in powers[~entered.any(axis=0)]) if (~entered.any(axis=0)).any() else "none")
        + f"; non-zero at lambda_min: {int(np.count_nonzero(coefficients[-1]))} of {cfg.ridge_degree}")
    log(f"  full order: {', '.join(str(powers[j]) for j in order)}")
    log()
    log.rule("4. Comparison with ridge", "-")
    log(f"  ridge (L9_age_ridge.csv) at its lambda_hat = {cv_ridge['penalty']:.4g}: CV MSE {cv_ridge['cv_mean']:.4f} "
        f"(SE {cv_ridge['cv_se']:.4f}), df {cv_ridge['df']:.2f}, max |beta| {cv_ridge['max_beta']:.4g}, all {cfg.ridge_degree} "
        f"coefficients non-zero")
    log(f"  lasso at its lambda_hat = {penalty_hat:.4g}: CV MSE {scores.cv_mean[scores.best]:.4f} (SE "
        f"{scores.cv_se[scores.best]:.4f}), {int(nonzero.sum())} non-zero coefficients, max |beta| {np.abs(beta_hat).max():.4g}")
    log()
    log.rule("5. Convergence", "-")
    log(f"  max_iter = {cfg.lasso_max_iter}, tol = {cfg.lasso_tol:g} (sklearn: the duality gap must fall below tol * ||y - mean(y)||^2 / n); "
        f"ConvergenceWarnings are recorded, not silenced. Below, gap / tol is the duality gap over its tolerance (1 = at the limit).")
    log(f"  path on all the data ({len(path_grid)} lambdas): " + (f"{len(path_issues)} warning(s)" if path_issues else "none"))
    log("\n".join(issue_lines([(0, lam, message) for lam, message in path_issues], "    ")))
    log(f"  CV fits ({len(grid)} lambdas; fold 0 = all the data, then the {setup.n_folds} folds): "
        + (f"{len(cv_issues)} warning(s)" if cv_issues else "none"))
    log("\n".join(issue_lines(cv_issues, "    ")))
    if path_issues or cv_issues:
        notes.append("ConvergenceWarning(s): see section 5")
    log()
    log.rule("6. Figure", "-")
    if drawn:
        log(f"  {LASSO_STEM}_path{'_minimal' if cfg.minimal else ''}.pdf; beta axis {cfg.path_limits[0]:g} to "
            f"{cfg.path_limits[1]:g} (fixed); max |beta_j| on the plotted path {np.abs(coefficients).max():.4g}, inside the axis for "
            f"{int(np.sum(np.abs(coefficients).max(axis=1) <= max(map(abs, cfg.path_limits))))} of {len(path_grid)} penalties")
    else:
        log("  the lasso path is not drawn (no lasso_path entry in the figure set)")
    ridge_lo = cfg.penalties[plotted_mask(cfg)].min()
    log(f"  x range as L9_age_ridge_path (cut at {cfg.plot_lambda_min:g}): the lasso grid ends at {path_grid.min():g}: "
        f"{'it fits' if path_grid.min() <= ridge_lo * (1 + 1e-9) else 'it does NOT reach the ridge cut'}; no lambda = 0 point")
    log("  clipping warnings: " + (clipping if clipping else "none"))
    log()
    log.rule("7. To look at", "-")
    log("\n".join(f"  - {note}" for note in notes) if notes else "  nothing flagged")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / f"{LASSO_STEM}.txt")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    apply_age_style()
    plt.rcParams["figure.max_open_warning"] = 0
    cv_ridge = run_ridge(cfg, [spec for spec in figure_set if spec["family"] != "lasso_path"])
    run_lasso(cfg, [spec for spec in figure_set if spec["family"] == "lasso_path"], cv_ridge)
    plt.show()


if __name__ == "__main__":
    main()
