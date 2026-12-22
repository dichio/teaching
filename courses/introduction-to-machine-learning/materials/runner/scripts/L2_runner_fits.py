"""
Lecture 2 (and Lectures 3 and 4): the runner data, pace against distance,
with a least-squares line and smoothing splines of different flexibility,
on training data and then on test data; train and test error against
flexibility (the U-shaped test MSE).

Data: data/runner_pace.csv (written by make_runner.py; preset runner_pace,
12 training + 88 test runners), columns distance_km, pace_min_per_km,
true_pace_min_per_km, split. Pace is in min/km (runner/src/generator.py
says why the power law is written in pace rather than speed).

Fits (on the 12 training runners only):
    linear   ordinary least squares, pace = b0 + b1 d (scipy linregress);
    spline   a penalised cubic smoothing spline g minimising
             RSS + lam * integral g''(t)^2 dt
             (scipy make_smoothing_spline): lam -> 0 interpolates every
             training point, lam -> infinity tends to the least-squares line;
             lam is the flexibility dial (small lam = flexible).

Figures (results/, PDF, 12 x 8 cm, runner/src/analysis.py FIGSIZE_CM; no
axis labels, title or legend: the slides carry them; pace ticks as M:SS).
The default FIGURE_SET makes exactly the slide figures:
    L2_runner_train_only.pdf                       L2 slides 14-15, 17-25;
                                                   L3 slides 4, 21-23, 27-28; L4 slide 4
    L2_runner_train_linear.pdf                     L2 slide 26; L4 slides 16, 32-33
    L2_runner_train_splines-lam0.01-75.pdf         L2 slide 27
    L2_runner_train_linear_splines-lam0.01-75.pdf  L2 slide 28
    L2_runner_train_test_linear_splines-lam0.01-75.pdf
                                                   L2 slide 29 (axes of the training points)
    L2_runner_train_test_linear_splines-lam0.01-75_fullaxes.pdf
                                                   L2 slides 30-34; L3 slide 5 (axes of
                                                   training and test runners, to 42 km)
    L2_runner_train_true.pdf                       L3 slides 29-32 (the true curve)
    L2_runner_train_linear_true.pdf                L4 slide 34
    L2_runner_flexibility_sweep.pdf                L2 slides 34-35; L3 slide 6: train MSE
                                                   (black) and test MSE (grey) of the
                                                   spline against lam, log axis inverted
                                                   (flexibility grows to the right)
Each figure's layers: show_test (test runners, grey), show_linear,
spline_lam (one spline per value), show_true_curve (the noise-free curve,
the oracle's view: the true f, unknown in practice) and axes_from_all (axis limits from training and test
runners; default: frozen from the training runners alone, so every figure
of the set has the same axes).
Reports: L2_runner_<name>.txt next to each figure with a fit (parameters,
train and test MSE, RMSE, R^2), and L2_runner_flexibility_sweep.csv (lam,
train MSE, test MSE).

The Lecture 2-4 slides show these figures in an earlier style (fonts);
same size (12 x 8 cm), data and fits. On the slides,
L2_runner_train_only.pdf has decimal pace ticks (4.00 ... 5.50); the
script writes M:SS, as on every other runner figure.

Run: python materials/runner/scripts/L2_runner_fits.py (from any working
directory). No randomness (the data are fixed).

Notation: X = d the distance (km), Y = y the pace (min/km); f_hat the
fitted function; lam the smoothing parameter (lambda on the slides).
Code: distance_km, pace_min_per_km.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.interpolate import make_smoothing_spline
from scipy.stats import linregress

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import apply_style, save_pdf, tight_layout  # noqa: E402
from runner.src.analysis import (  # noqa: E402
    DATA_DIR, FIT_COLOR_CYCLE, RESULTS_DIR, TEST_SCATTER_KWARGS, TRAIN_SCATTER_KWARGS, TRUE_CURVE_KWARGS, TRUE_Y_COL,
    Y_COL, format_pace_mmss, load_data, new_figure, regression_metrics,
)

STEM = "L2_runner"
X_COL = "distance_km"

# Plot styling conventions specific to this script (the shared ones, the
# figure size and the training-point style, TRAIN_SCATTER_KWARGS, also used
# by L6_runner_knn.py, are in runner/src/analysis.py).
FIT_LINESTYLE_CYCLE = ["-", "-", "-", "--"]


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # Layers of one figure (FIGURE_SET entries override them).
    show_test: bool = False
    show_linear: bool = False
    spline_lam: list = field(default_factory=list)   # e.g. [0.01, 75]; empty = no splines
    show_true_curve: bool = False                    # the oracle's view: the true f, unknown in practice
    axes_from_all: bool = False                      # limits from train + test (default: train only)
    # lam values of the flexibility sweep, log-spaced over the same lam -> 0
    # (interpolation) to lam -> infinity (linear) range as the figures.
    lam_sweep_values: np.ndarray = field(default_factory=lambda: np.logspace(-2, 3, 25))
    make_sweep: bool = True
    data_path: Path = DATA_DIR / "runner_pace.csv"
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# Figures made by main(): each entry overrides CONFIG for one figure; the
# comment gives the output name and the slides. Default: the slide figures.
FIGURE_SET = [
    dict(),                                                         # train_only: L2 14-25, L3 4-28, L4 4
    dict(show_linear=True),                                         # train_linear: L2 26, L4 16, 32-33
    dict(spline_lam=[0.01, 75]),                                    # train_splines-lam0.01-75: L2 27
    dict(show_linear=True, spline_lam=[0.01, 75]),                  # train_linear_splines-lam0.01-75: L2 28
    dict(show_test=True, show_linear=True, spline_lam=[0.01, 75]),  # train_test_linear_splines-lam0.01-75: L2 29
    dict(show_test=True, show_linear=True, spline_lam=[0.01, 75], axes_from_all=True),   # ..._fullaxes: L2 30-34, L3 5
    dict(show_true_curve=True),                                     # train_true: L3 29-32
    dict(show_linear=True, show_true_curve=True),                   # train_linear_true: L4 34
    # Not on the slides:
    # dict(spline_lam=[1, 75]),                                     # train_splines-lam1-75
    # dict(spline_lam=[0.01, 1, 75]),                               # train_splines-lam0.01-1-75
]


# ----------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------
def fit_linear(x_train, y_train, x_test=None, y_test=None) -> dict:
    """
    Ordinary least-squares fit: pace = intercept + slope * distance.

    Returns a dict with the fitted parameters, a `predict` callable, and
    train (and, if test data is given, test) regression metrics.
    """
    result = linregress(x_train, y_train)
    predict = lambda x: result.intercept + result.slope * np.asarray(x)

    report = {
        "kind": "linear",
        "label": "linear",
        "intercept": result.intercept,
        "slope": result.slope,
        "predict": predict,
        "train": regression_metrics(y_train, predict(x_train)),
    }
    if x_test is not None and y_test is not None:
        report["test"] = regression_metrics(y_test, predict(x_test))
    return report


def fit_spline(x_train, y_train, lam: float, x_test=None, y_test=None) -> dict:
    """
    Penalised cubic smoothing spline (scipy make_smoothing_spline), minimising
    RSS + lam * integral g''(t)^2 dt: a continuous roughness penalty, so lam
    is a continuous smoothness dial (lam -> 0: interpolation of every
    training point; lam -> infinity: the least-squares line).
    """
    # make_smoothing_spline requires x sorted in non-decreasing order.
    order = np.argsort(x_train)
    x_sorted, y_sorted = np.asarray(x_train)[order], np.asarray(y_train)[order]
    spline = make_smoothing_spline(x_sorted, y_sorted, lam=lam)

    report = {
        "kind": "spline",
        "label": f"spline (λ={lam:g})",
        "lam": lam,
        "predict": spline,
        "train": regression_metrics(y_train, spline(x_train)),
    }
    if x_test is not None and y_test is not None:
        report["test"] = regression_metrics(y_test, spline(x_test))
    return report


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def format_report(fit: dict) -> str:
    """Render one fit's results as an aligned, human-readable text block."""
    lines = [f"=== {fit['label']} fit ==="]

    if fit["kind"] == "linear":
        # The intercept is a pace (min/km), also shown as M:SS like the y axis;
        # the slope is (min/km)/km, shown in seconds: sec/km^2 (seconds of pace
        # per km, per additional km of distance).
        lines.append(f"  {'intercept':<14}: {fit['intercept']:.4f}  ({format_pace_mmss(fit['intercept'])} min/km)")
        lines.append(f"  {'slope':<14}: {fit['slope']:.4f}  ({fit['slope'] * 60:+.2f} sec/km²)")
    else:  # spline
        lines.append(f"  {'lambda':<14}: {fit['lam']:g}")

    lines.append(f"  {'train MSE':<14}: {fit['train']['mse']:.4f}")
    lines.append(f"  {'train RMSE':<14}: {fit['train']['rmse']:.4f}")
    if fit["kind"] == "linear":
        lines.append(f"  {'train R2':<14}: {fit['train']['r2']:.4f}")

    if "test" in fit:
        lines.append(f"  {'test MSE':<14}: {fit['test']['mse']:.4f}")
        lines.append(f"  {'test RMSE':<14}: {fit['test']['rmse']:.4f}")
        if fit["kind"] == "linear":
            lines.append(f"  {'test R2':<14}: {fit['test']['r2']:.4f}")

    return "\n".join(lines)


def build_basename(cfg: Config) -> str:
    """
    Output name from the layers, in a fixed order: test, linear, splines,
    true, fullaxes; "L2_runner_train_only" with every layer off.
    """
    parts = [f"{STEM}_train"]
    if cfg.show_test:
        parts.append("test")
    if cfg.show_linear:
        parts.append("linear")
    if cfg.spline_lam:
        parts.append("splines-lam" + "-".join(f"{lam:g}" for lam in cfg.spline_lam))
    if cfg.show_true_curve:
        parts.append("true")
    if len(parts) == 1:
        parts.append("only")
    if cfg.axes_from_all:
        parts.append("fullaxes")
    return "_".join(parts)


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def make_plot(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config) -> list:
    """
    One pace-vs-distance figure from the training data with the layers of
    cfg; saves it and, if a fit is drawn, its report (same name, .txt) into
    cfg.out_dir. Returns the list of fit dicts.
    """
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    # Test metrics are reported whenever test data was loaded, whether or not
    # the test points are drawn (show_test).
    x_train, y_train = train_df[X_COL].to_numpy(), train_df[Y_COL].to_numpy()
    x_test = test_df[X_COL].to_numpy() if test_df is not None else None
    y_test = test_df[Y_COL].to_numpy() if test_df is not None else None

    fig, ax = new_figure()

    # Plot the training points first and freeze the limits from them alone,
    # so that the test points, the true curve and the fits (e.g. a spline
    # swinging up at the edges) cannot widen the axes: every figure of the set
    # then has the axes of the training-only figure. With axes_from_all the
    # test points are drawn first too and the limits cover all the runners.
    ax.scatter(x_train, y_train, label="train", **TRAIN_SCATTER_KWARGS)
    if cfg.axes_from_all and test_df is not None:
        ax.scatter(test_df[X_COL], test_df[Y_COL], label="test", **TEST_SCATTER_KWARGS)
    data_xlim = ax.get_xlim()
    data_ylim = ax.get_ylim()

    if cfg.show_true_curve:
        # true_pace_min_per_km is noise-free, so plotting it sorted by
        # distance (across train + test) traces out the true curve exactly.
        all_df = pd.concat([train_df] + ([test_df] if test_df is not None else []))
        all_df = all_df.sort_values(X_COL)
        ax.plot(all_df[X_COL], all_df[TRUE_Y_COL], label="true curve", **TRUE_CURVE_KWARGS)

    if cfg.show_test and test_df is not None and not cfg.axes_from_all:
        ax.scatter(test_df[X_COL], test_df[Y_COL], label="test", **TEST_SCATTER_KWARGS)

    # Distance range of the fitted curves: everything that can be on the plot.
    x_all = np.concatenate([x_train, x_test]) if x_test is not None else x_train
    x_grid = np.linspace(x_all.min(), x_all.max(), 300)

    fits = []
    if cfg.show_linear:
        fit = fit_linear(x_train, y_train, x_test, y_test)
        fits.append(fit)
        # The line always takes the first colour; the splines start from the second.
        ax.plot(x_grid, fit["predict"](x_grid), color=FIT_COLOR_CYCLE[0], lw=2, zorder=4, label=fit["label"])
    for i, lam in enumerate(cfg.spline_lam or []):
        fit = fit_spline(x_train, y_train, lam, x_test, y_test)
        fits.append(fit)
        color = FIT_COLOR_CYCLE[(i + 1) % len(FIT_COLOR_CYCLE)]
        linestyle = FIT_LINESTYLE_CYCLE[i % len(FIT_LINESTYLE_CYCLE)]
        ax.plot(x_grid, fit["predict"](x_grid), color=color, ls=linestyle, lw=2, zorder=4, label=fit["label"])

    # No axis labels, title or legend (the slides carry them, the report the
    # numbers); pace ticks as M:SS (e.g. "4:30"), the unit runners read.
    ax.yaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
    ax.set_xlim(data_xlim)
    ax.set_ylim(data_ylim)
    tight_layout(fig)

    basename = build_basename(cfg)
    save_pdf(fig, cfg.out_dir, basename)
    print(f"=== {basename} ===")
    for name in ("show_test", "show_linear", "spline_lam", "show_true_curve", "axes_from_all"):
        print(f"  {name:<14}: {getattr(cfg, name) or (None if name == 'spline_lam' else False)}")
    print()
    if fits:
        log = Report()      # printed, and written next to the figure
        log.blocks(format_report(fit) for fit in fits)
        log.write(cfg.out_dir / f"{basename}.txt")
    return fits


# ----------------------------------------------------------------------
# Flexibility sweep
# ----------------------------------------------------------------------
def flexibility_sweep(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config) -> tuple:
    """
    Refit the spline for every lam of cfg.lam_sweep_values on the same
    train/test split and record train and test MSE; the line once, as a
    reference (it has no lam). Saves L2_runner_flexibility_sweep.csv and
    returns (sweep_df, linear_train_mse, linear_test_mse).
    """
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    x_train, y_train = train_df[X_COL].to_numpy(), train_df[Y_COL].to_numpy()
    x_test, y_test = test_df[X_COL].to_numpy(), test_df[Y_COL].to_numpy()

    rows = []
    for lam in cfg.lam_sweep_values:
        fit = fit_spline(x_train, y_train, lam, x_test, y_test)
        rows.append({"lam": lam, "train_mse": fit["train"]["mse"], "test_mse": fit["test"]["mse"]})
    sweep_df = pd.DataFrame(rows)

    linear_fit = fit_linear(x_train, y_train, x_test, y_test)
    linear_train_mse, linear_test_mse = linear_fit["train"]["mse"], linear_fit["test"]["mse"]

    csv_path = cfg.out_dir / f"{STEM}_flexibility_sweep.csv"
    # 6 significant digits: the last digits of the MSEs depend on the BLAS/LAPACK under numpy.
    sweep_df.to_csv(csv_path, index=False, float_format="%.6g")
    print(f"Saved sweep table to {csv_path}")

    best_row = sweep_df.loc[sweep_df["test_mse"].idxmin()]
    print("=== flexibility sweep summary ===")
    print(f"  {'best lam':<14}: {best_row['lam']:g}  (minimizes test MSE)")
    print(f"  {'train MSE':<14}: {best_row['train_mse']:.4f}")
    print(f"  {'test MSE':<14}: {best_row['test_mse']:.4f}")
    print(f"  {'linear train MSE':<14}: {linear_train_mse:.4f}")
    print(f"  {'linear test MSE':<14}: {linear_test_mse:.4f}")
    print()
    return sweep_df, linear_train_mse, linear_test_mse


def plot_flexibility_sweep(sweep_df: pd.DataFrame, cfg: Config) -> None:
    """
    Train MSE (black) and test MSE (grey #929292) of the spline against lam,
    points joined by a thin line, log x axis inverted so that flexibility
    (small lam) grows to the right. No labels (the report says what lam is).
    """
    fig, ax = new_figure()
    ax.plot(sweep_df["lam"], sweep_df["train_mse"], color="k", marker="o", ms=4, lw=1, label="train MSE (spline)")
    ax.plot(sweep_df["lam"], sweep_df["test_mse"], color="#929292", marker="o", ms=4, lw=1, label="test MSE (spline)")
    ax.set_xscale("log")
    ax.invert_xaxis()
    tight_layout(fig)
    save_pdf(fig, cfg.out_dir, f"{STEM}_flexibility_sweep")


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """One figure per FIGURE_SET entry (CONFIG with the entry's fields overridden), then the sweep."""
    apply_style()   # course-wide font sizes (common/plot_style.py)
    train_df, test_df = load_data(cfg.data_path)
    for overrides in figure_set:
        make_plot(train_df, test_df, replace(cfg, **overrides))
    if cfg.make_sweep:
        sweep_df, _, _ = flexibility_sweep(train_df, test_df, cfg)
        plot_flexibility_sweep(sweep_df, cfg)


if __name__ == "__main__":
    main()
