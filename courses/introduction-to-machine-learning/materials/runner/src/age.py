"""
Shared module (Lecture 9): the code shared by the runner age scripts,
runner/scripts/L9_age_basis.py (Part I, basis functions) and
L9_regularisation.py (Part II, ridge regression and the lasso), on
data/runner_age.csv (pace against age, written by
scripts/make_runner_age.py).

Pieces:
    AgeSetup            the seed, the folds and the axes shared by every
                        figure of the age data (so that they overlay);
    load_age_data()     age and pace ONLY: the true-pace column of the CSV
                        is never read (there is no oracle in Lecture 9);
    age_folds()         the ONE 5-fold assignment of the 150 runners,
                        kfold_indices(n, 5, default_rng([random_seed, 9, 1])),
                        the same for every model and every knob value;
    stream_lines()      the fold stream against the other runner streams;
    BasisModel, fit_basis_model()
                        a linear model on a basis: standardise the input
                        (training mean and sd, ddof = 0), build the basis,
                        standardise its columns (training statistics),
                        then common.basis.ridge_fit() (penalty 0 = least
                        squares). Every statistic comes from the data the
                        model is fitted on, so inside cross-validation
                        from the training folds only;
    polynomial(), gaussians(), steps()
                        the bases as functions of the (standardised or raw)
                        age, for fit_basis_model();
    knob_scores()       training MSE on all the data and K-fold CV MSE
                        (mean, SE, one-SE choice) for a list of models,
                        one per knob value, on the same folds;
    age_pace_axes(), draw_runners(), fit_ages(), draw_fit(), new_age_figure(),
    error_axis(), LEGEND_KWARGS, apply_age_style()
                        the figure helpers: the 12 x 8 cm canvas with the
                        L6 margins and the 8 pt tick labels of the L8
                        showcase, the runners as black dots with a white
                        edge (showcase.D_POINT_KWARGS); every fit drawn over
                        the range of the data only (fit_ages);
    cap_for_plot()      where an exploding CV error is drawn;
    emphasis_style(), emphasis_suffix()
                        the chosen fit thick and the others thin in an overlay of fits.

Notation: x = a the age (years), y the pace (min/km), phi_j the basis
functions, M their number, beta the coefficients, lambda the penalty, d
the degree. Code: age, pace, design, penalty, degree.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator

from common.basis import LinearFit, gaussian_basis, polynomial_basis, ridge_fit, step_basis
from common.fitting import Standardiser, cv_fold_mse, cv_summary, fit_standardiser, kfold_indices, one_se_choice
from common.plot_style import L6_FIGSIZE_CM, L6_LEGEND_KWARGS, L6_MARGINS_CM, new_figure_margins_cm
from runner.src.analysis import DATA_DIR, Y_COL, format_pace_mmss
from runner.src.selection import seed_collisions
from runner.src.showcase import D_POINT_KWARGS, SCORE_YLABEL, apply_showcase_style

AGE_COL = "age_years"
AGE_DATA_PATH = DATA_DIR / "runner_age.csv"
AGE_STREAM = 9                 # the dataset: default_rng([random_seed, 9]) (make_runner_age.py)
FOLD_STREAM = 1                # its folds: default_rng([random_seed, 9, 1])
L7_L8_SEED = 29102026          # default random_seed of the L7 / L8 runner scripts (stream check)
LEGEND_KWARGS = {**L6_LEGEND_KWARGS, "fontsize": 9}
FIT_LW = 2.0                   # line width of a fitted curve (as the L8 fits)
CHOSEN_LW = 3.0                # emphasised overlay: line width of the chosen fit ...
OTHER_LW = 1.2                 # ... and of the others (colours unchanged)


@dataclass(frozen=True)
class AgeSetup:
    """
    Settings shared by every Lecture 9 script on the age data (each report
    prints them): the seed and folds, and the axes of the pace-against-age
    figures, fixed so that every such figure of the lecture overlays.
    """
    random_seed: int = 19112026            # the lecture date
    n_folds: int = 5                       # K
    age_limits: tuple = (10.0, 82.0)       # years, x axis (every D1 figure of L9)
    pace_limits: tuple = (3.0, 10.0)       # min/km, y axis 3:00 to 10:00 (data 3:27 to 8:49; fits clipped here)
    age_tick_step: float = 10.0
    pace_tick_step: float = 1.0
    n_curve_points: int = 1501             # ages at which a fit is drawn, over the range of the data


def load_age_data(path: Path = AGE_DATA_PATH) -> tuple:
    """
    (age, pace, columns_read) from the CSV, in file order. Only the age and
    pace columns are read (usecols): the true pace never enters memory.
    """
    columns = [AGE_COL, Y_COL]
    data = pd.read_csv(path, usecols=columns)
    return data[AGE_COL].to_numpy(dtype=float), data[Y_COL].to_numpy(dtype=float), list(data.columns)


def age_folds(n: int, setup: AgeSetup) -> list:
    """The folds of the age data: kfold_indices(n, K, default_rng([random_seed, 9, 1]))."""
    return kfold_indices(n, setup.n_folds, np.random.default_rng([setup.random_seed, AGE_STREAM, FOLD_STREAM]))


def stream_lines(setup: AgeSetup) -> list:
    """The fold stream against the dataset's stream and the L7 / L8 runner streams (by generator state)."""
    lines, ok = seed_collisions({"runner_age.csv (make_runner_age.py)": [[setup.random_seed, AGE_STREAM]],
                                 "folds of the age data": [[setup.random_seed, AGE_STREAM, FOLD_STREAM]]},
                                L7_L8_SEED)
    return [f"  random streams against those of the L7 / L8 runner scripts (seed {L7_L8_SEED}) and each other: "
            f"{'PASS' if ok else 'FAIL'}", *lines]


# ----------------------------------------------------------------------
# Models: a basis, optional standardisations, ridge / least squares
# ----------------------------------------------------------------------
def polynomial(degree: int):
    """Basis function for fit_basis_model(): the polynomial basis of degree d (of the standardised age)."""
    return lambda x: polynomial_basis(x, degree)


def gaussians(centres, width: float):
    """Basis function for fit_basis_model(): Gaussian bumps at centres (years) of width s (years), on the raw age."""
    return lambda x: gaussian_basis(x, centres, width)


def steps(cutpoints):
    """
    Basis function for fit_basis_model(): indicators of the age intervals between cutpoints (years), raw age.
    No cut point (one interval, the mean) gives a basis without a column: the intercept alone
    (common.basis.step_basis needs at least one cut point).
    """
    if len(cutpoints) == 0:
        return lambda x: np.zeros((np.asarray(x).size, 0))
    return lambda x: step_basis(x, cutpoints)


@dataclass(frozen=True)
class BasisModel:
    """A fitted linear model on a basis, with the standardisations it was fitted with (None = not applied)."""
    basis: object                    # callable: (standardised or raw) age -> (n, M) basis matrix
    input_scaler: Standardiser
    basis_scaler: Standardiser
    fit: LinearFit

    def design(self, age: np.ndarray) -> np.ndarray:
        """The (n, M) basis matrix at these ages, as the fit saw it (standardised where the model does so)."""
        x = np.asarray(age, dtype=float)
        if self.input_scaler is not None:
            x = self.input_scaler.transform(x)
        design = self.basis(x)
        return design if self.basis_scaler is None else self.basis_scaler.transform(design)

    def predict(self, age: np.ndarray) -> np.ndarray:
        return self.fit.predict(self.design(age))


def fit_basis_model(age: np.ndarray, pace: np.ndarray, basis, penalty: float = 0.0, standardise_input: bool = False,
                    standardise_basis: bool = False, intercept: bool = True) -> BasisModel:
    """
    Fit pace on basis(age) by ridge_fit (penalty 0 = least squares).
    standardise_input: the age is centred and scaled (mean and sd of THESE
    ages, ddof = 0) before the basis is built (polynomials); the Gaussian
    and step bases are defined on the age in years (their centres and cut
    points are fixed ages) and take the raw age. standardise_basis: the
    basis columns are then centred and scaled too (their mean and sd on
    these ages), as ISL 6.2.1 recommends before ridge. intercept=False:
    no intercept (the Gaussian basis of Lecture 9: f(x) = sum_j beta_j
    phi_j(x)).
    """
    age = np.asarray(age, dtype=float)
    input_scaler = fit_standardiser(age) if standardise_input else None
    design = basis(age if input_scaler is None else input_scaler.transform(age))
    basis_scaler = fit_standardiser(design) if standardise_basis else None
    if basis_scaler is not None:
        design = basis_scaler.transform(design)
    return BasisModel(basis=basis, input_scaler=input_scaler, basis_scaler=basis_scaler,
                      fit=ridge_fit(design, pace, penalty, intercept=intercept))


@dataclass(frozen=True)
class KnobScores:
    """Training and CV error of one model per knob value, on the same folds."""
    train: np.ndarray          # (n_values,) MSE on all the data of the fit on all the data
    fold_mse: np.ndarray       # (K, n_values) validation MSE per fold
    cv_mean: np.ndarray
    cv_se: np.ndarray
    best: int                  # index of the minimum CV mean (ties: the first)
    one_se: int                # index of the one-SE choice (the simplest within one SE of the minimum)

    @property
    def threshold(self) -> float:
        """The one-SE threshold: the minimum CV mean plus its SE."""
        return float(self.cv_mean[self.best] + self.cv_se[self.best])


def knob_scores(fitters: list, age: np.ndarray, pace: np.ndarray, folds: list, simplicity_order) -> KnobScores:
    """
    Scores of the models fitters[i](age_train, pace_train) -> BasisModel,
    one per knob value: training MSE (fit on all the data) and K-fold CV
    MSE on folds (common.fitting.cv_fold_mse, cv_summary: mean and SE over
    the folds), the minimum and the one-SE choice (one_se_choice;
    simplicity_order[i] = rank of value i, 0 = simplest).
    """
    train = np.array([np.mean((fitter(age, pace).predict(age) - pace) ** 2) for fitter in fitters])
    fold_mse = cv_fold_mse(lambda a_train, y_train, a_val: np.array([fitter(a_train, y_train).predict(a_val)
                                                                    for fitter in fitters]), age, pace, folds)
    cv_mean, cv_se = cv_summary(fold_mse)
    return KnobScores(train=train, fold_mse=fold_mse, cv_mean=cv_mean, cv_se=cv_se, best=int(np.argmin(cv_mean)),
                      one_se=one_se_choice(cv_mean, cv_se, simplicity_order))


def scores_table(scores: KnobScores, knob_name: str, knob_values, family: str) -> pd.DataFrame:
    """One row per knob value: family, knob, value, train MSE, CV mean and SE, the fold MSEs, the two choices."""
    table = pd.DataFrame({"family": family, "knob": knob_name, "value": list(knob_values),
                          "train_mse": scores.train, "cv_mean": scores.cv_mean, "cv_se": scores.cv_se})
    for j in range(scores.fold_mse.shape[0]):
        table[f"fold{j + 1}_mse"] = scores.fold_mse[j]
    table["cv_minimum"] = np.arange(len(table)) == scores.best
    table["one_se_choice"] = np.arange(len(table)) == scores.one_se
    return table


def score_lines(scores: KnobScores, knob_values, value_format: str = "{:g}", extra: dict = None) -> list:
    """The report table of knob_scores: one line per knob value (extra: {column title: values})."""
    extra = extra or {}
    lines = [f"  {'value':>10}  {'train MSE':>10}  {'CV MSE':>12}  {'SE':>12}" + "".join(f"  {t:>10}" for t in extra)]
    for i, value in enumerate(knob_values):
        mark = ("  <- minimum CV" if i == scores.best else "") + ("  <- one-SE choice" if i == scores.one_se else "")
        lines.append(f"  {value_format.format(value):>10}  {scores.train[i]:10.4f}  {scores.cv_mean[i]:12.6g}  "
                     f"{scores.cv_se[i]:12.6g}" + "".join(f"  {v[i]:10.4g}" for v in extra.values()) + mark)
    return lines


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def apply_age_style() -> None:
    """Call right after apply_style(): the 8 pt tick labels of the L8 showcase figures."""
    apply_showcase_style()


def new_age_figure():
    """(fig, ax): the 12 x 8 cm canvas with the L6 fixed margins (every L9 age figure)."""
    return new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)


def age_axis(ax, setup: AgeSetup) -> None:
    """The age axis (x) shared by every figure that has the age on x."""
    ax.set_xlim(*setup.age_limits)
    ax.xaxis.set_major_locator(MultipleLocator(setup.age_tick_step))
    ax.set_xlabel("age (years)")


def age_pace_axes(ax, setup: AgeSetup) -> None:
    """Age and pace axes of every data / fit figure of the age data: fixed limits, pace as M:SS."""
    age_axis(ax, setup)
    ax.set_ylim(*setup.pace_limits)
    ax.yaxis.set_major_locator(MultipleLocator(setup.pace_tick_step))
    ax.yaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
    ax.set_ylabel("pace (min/km)")


def draw_runners(ax, age: np.ndarray, pace: np.ndarray) -> None:
    """The runners: black dots with a white edge, as D in the L8 showcase."""
    ax.scatter(age, pace, **D_POINT_KWARGS)


def curve_ages(setup: AgeSetup) -> np.ndarray:
    """The whole x axis (for the basis functions themselves; fits use fit_ages, the data range)."""
    return np.linspace(*setup.age_limits, setup.n_curve_points)


def fit_ages(age: np.ndarray, setup: AgeSetup) -> np.ndarray:
    """The ages at which a fit is drawn: the range of the data, min to max age (no extrapolation is drawn)."""
    return np.linspace(float(np.min(age)), float(np.max(age)), setup.n_curve_points)


def draw_fit(ax, model, grid: np.ndarray, setup: AgeSetup, **line_kwargs):
    """model.predict at the ages grid (fit_ages: the data range), clipped by the fixed pace limits; returns the line."""
    (line,) = ax.plot(grid, cap_for_plot(model.predict(grid), setup.pace_limits, floor=True),
                      **{"lw": FIT_LW, "zorder": 5, **line_kwargs})
    return line


def emphasis_style(is_chosen: bool, emphasise: bool, chosen_lw: float = CHOSEN_LW, other_lw: float = OTHER_LW) -> dict:
    """
    Line keywords for draw_fit() in an overlay of fits: with emphasise, the chosen fit is thick (and on top), the
    others thin; without it, {} (every fit at FIT_LW, the plain overlay).
    """
    if not emphasise:
        return {}
    return {"lw": chosen_lw, "zorder": 6} if is_chosen else {"lw": other_lw}


def emphasis_suffix(emphasise: bool, default: bool) -> str:
    """Stem suffix of an overlay that departs from its family's default: "-emph" (on, default off) or "-plain"."""
    return "" if emphasise == default else ("-emph" if emphasise else "-plain")


def cap_for_plot(values, limits: tuple, floor: bool = False, spans: float = 20.0) -> np.ndarray:
    """
    values, capped at the upper limit + spans * (the height of the axis)
    (with floor = True also at the lower limit - the same): a fit or a CV
    error that explodes still leaves the figure through its edge, almost
    vertically, without huge coordinates in the PDF. Values inside the
    axis limits are never changed.
    """
    lo, hi = limits
    cap = spans * (hi - lo)
    return np.clip(np.asarray(values, dtype=float), lo - cap if floor else -np.inf, hi + cap)


def error_axis(ax, limits: tuple, step: float) -> None:
    """The MSE axis (y) of the error-against-knob figures: fixed limits."""
    ax.set_ylim(*limits)
    ax.yaxis.set_major_locator(MultipleLocator(step))
    ax.set_ylabel(SCORE_YLABEL, labelpad=2)
