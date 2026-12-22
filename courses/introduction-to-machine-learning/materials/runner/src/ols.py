"""
OLS on the multi-regressor runner data (Lecture 3), shared by
scripts/L4_runner_ols.py and scripts/L3_joint_density.py:

- regressor handling and the matrix of regressor values
- the OLS fit itself (fit_ols) and its evaluation on a grid
- the true regression function on a plotting grid (the oracle's view)
- the 2D pace-vs-one-regressor figure (plot_2d); the 3D figures are drawn
  by L4_runner_ols.py, with the 3D box of plot3d.py

Requires materials/ on sys.path (every script in ../scripts adds it).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, FixedLocator, FixedFormatter

from .analysis import (
    FIT_COLOR_CYCLE, TERRAIN_COLORS, TEST_SCATTER_KWARGS, TRUE_CURVE_KWARGS,
    format_pace_mmss, regression_metrics,
)
from .generator import PRESETS, true_mean_pace

# The generator preset of runner_pace_multi.csv, used only to evaluate the
# true regression function on a plotting grid (show_true_surface, the
# oracle's view). It must be the preset the CSV was generated with.
GENERATOR_CONFIG = PRESETS["runner_pace_multi"]

# Available regressors -> CSV column. The dict order is the canonical order
# used for the design-matrix columns, the report and the filenames.
REGRESSOR_COLS = {"distance": "distance_km", "weekly": "weekly_km", "trail": "is_trail"}
CONTINUOUS_REGRESSORS = ("distance", "weekly")

# One uniform point style for the (train) data in 2D; in terrain views
# (2D and 3D) the colour is replaced by the terrain colour.
TRAIN_SCATTER_KWARGS = dict(color="#404040", s=40, edgecolor="white", linewidth=0.6, zorder=10)
RESIDUAL_KWARGS = dict(color="#929292", lw=1, zorder=5)
TEST_TERRAIN_ALPHA = 0.5    # test points in terrain views: terrain colour, faded
N_GRID_2D = 300

# Race distances (km) used as tick positions when distance is log-transformed,
# so the axis still reads in km.
DISTANCE_TICKS_KM = [1, 2, 5, 10, 21.1, 42.2]


# ----------------------------------------------------------------------
# Regressors and the matrix of regressor values
# ----------------------------------------------------------------------
def normalize_regressors(regressors) -> list[str]:
    """Validate a regressor list and return it in the canonical order
    (distance, weekly, trail), so column order never depends on how it was typed."""
    unknown = set(regressors) - set(REGRESSOR_COLS)
    if unknown:
        raise ValueError(f"unknown regressor(s) {sorted(unknown)}; choose from {list(REGRESSOR_COLS)}")
    ordered = [r for r in REGRESSOR_COLS if r in regressors]
    if not any(r in CONTINUOUS_REGRESSORS for r in ordered):
        raise ValueError("at least one continuous regressor ('distance' or 'weekly') is required")
    return ordered


def feature_names(regressors: list[str], distance_transform: str) -> list[str]:
    """Column names of the regressors as they enter the model (e.g. 'log(distance_km)')."""
    names = []
    for r in regressors:
        col = REGRESSOR_COLS[r]
        names.append(f"log({col})" if (r == "distance" and distance_transform == "log") else col)
    return names


def _regressor_values(r: str, raw_values, distance_transform: str) -> np.ndarray:
    """Map raw regressor values (km, km/week, 0/1) to the values that enter the model."""
    raw_values = np.asarray(raw_values, dtype=float)
    if r == "distance" and distance_transform == "log":
        return np.log(raw_values)
    return raw_values


def build_features(df: pd.DataFrame, regressors: list[str], distance_transform: str) -> np.ndarray:
    """
    The n x p matrix of regressor values (WITHOUT the intercept column; fit_ols
    adds it). These are also the plot coordinates: with the log transform, the
    distance axis is drawn in log(distance) and labelled in km.
    """
    if distance_transform not in ("raw", "log"):
        raise ValueError(f"distance_transform must be 'raw' or 'log', got {distance_transform!r}")
    columns = [_regressor_values(r, df[REGRESSOR_COLS[r]], distance_transform) for r in regressors]
    return np.column_stack(columns)


# ----------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------
def fit_ols(X_train, y_train, X_test=None, y_test=None, names: list[str] = None) -> dict:
    """
    Ordinary least-squares fit in matrix form: y = X beta + noise.

    X_train is the n x p matrix of regressor values (n observations, p
    regressors), without the intercept column. Here a column of ones is
    prepended to it, giving the n x (p+1) design matrix X of the formula
    above (design_matrix in the code), so that
    beta_hat = (beta_0, beta_1, ..., beta_p) includes the intercept.

    beta_hat is computed with np.linalg.lstsq (numerically stable: it never
    forms X^T X explicitly), and checked on the training data against the
    closed-form normal-equations solution (X^T X)^{-1} X^T y.

    Standard errors are the square roots of the diagonal of
    sigma2_hat * (X^T X)^{-1}, with sigma2_hat = RSS / (n - p - 1). They rely
    on the usual assumptions: independent observations, constant noise
    variance, and Gaussian noise.

    Returns a dict with the coefficients, their standard errors, sigma_hat,
    the rank and condition number of X, a `predict` callable (taking an
    m x p array of regressor values, without the intercept column), and
    train (and, if test data is given, test) regression metrics.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    n, p = X_train.shape
    design_matrix = np.column_stack([np.ones(n), X_train])   # n x (p+1), intercept first

    beta_hat, _, rank, _ = np.linalg.lstsq(design_matrix, y_train, rcond=None)

    # Sanity check: normal-equations solution, beta_hat = (X^T X)^{-1} X^T y.
    gram_inv = np.linalg.inv(design_matrix.T @ design_matrix)
    beta_normal_eq = gram_inv @ design_matrix.T @ y_train
    assert np.allclose(beta_hat, beta_normal_eq), "lstsq and normal-equations solutions disagree"

    # Noise variance estimate, with n - p - 1 degrees of freedom (p+1 fitted parameters).
    residuals = y_train - design_matrix @ beta_hat
    rss = float(np.sum(residuals ** 2))
    sigma2_hat = rss / (n - p - 1)
    se = np.sqrt(np.diag(sigma2_hat * gram_inv))

    predict = lambda X_new: beta_hat[0] + np.asarray(X_new, dtype=float) @ beta_hat[1:]

    report = {
        "kind": "ols",
        "label": "OLS",
        "names": ["intercept"] + (list(names) if names is not None else [f"x{j}" for j in range(1, p + 1)]),
        "beta_hat": beta_hat,
        "se": se,
        "sigma_hat": float(np.sqrt(sigma2_hat)),
        "rank": int(rank),
        "cond": float(np.linalg.cond(design_matrix)),
        "n": n,
        "p": p,
        "predict": predict,
        "train": regression_metrics(y_train, predict(X_train)),
    }
    if X_test is not None and y_test is not None:
        report["test"] = regression_metrics(np.asarray(y_test, dtype=float), predict(X_test))
    return report


def predict_on_grid(fit: dict, regressors: list[str], values: dict) -> np.ndarray:
    """
    Evaluate a fitted model on a grid. `values` maps each regressor name to
    an array (or scalar) in model units (i.e. already log-transformed if
    needed); arrays are broadcast against each other, and the prediction has
    the broadcast shape.
    """
    arrays = np.broadcast_arrays(*[np.asarray(values[r], dtype=float) for r in regressors])
    grid_values = np.column_stack([a.ravel() for a in arrays])
    return fit["predict"](grid_values).reshape(arrays[0].shape)


# ----------------------------------------------------------------------
# True regression function (the oracle's view)
# ----------------------------------------------------------------------
def true_mean_on_grid(values: dict, distance_transform: str, train_df: pd.DataFrame) -> np.ndarray:
    """
    True regression function E[pace | distance, weekly, terrain] on a
    plotting grid. `values` maps plotted regressors to arrays in model units
    (log-distance if distance_transform == "log"). Regressors that are not
    plotted are held fixed: weekly at weekly_ref, terrain at road, and
    distance (only when not plotted) at the median training distance.
    """
    cfg = GENERATOR_CONFIG
    if "distance" in values:
        d = np.asarray(values["distance"], dtype=float)
        d = np.exp(d) if distance_transform == "log" else d
        # With raw distance, the plotting range can reach d <= 0 (axis padding),
        # where the power law is undefined: leave those points blank.
        d = np.where(d > 0, d, np.nan)
    else:
        d = float(np.median(train_df[REGRESSOR_COLS["distance"]]))
    weekly = values.get("weekly", cfg.weekly_ref)
    is_trail = values.get("trail", 0)
    return true_mean_pace(d, weekly, is_trail, cfg)


# ----------------------------------------------------------------------
# 2D figure
# ----------------------------------------------------------------------
def set_distance_ticks(axis, distance_transform: str, lim: tuple[float, float]) -> None:
    """With the log transform, put ticks at round race distances, labelled in km."""
    if distance_transform != "log":
        return
    ticks_km = [d for d in DISTANCE_TICKS_KM if lim[0] <= np.log(d) <= lim[1]]
    axis.set_major_locator(FixedLocator(np.log(ticks_km)))
    axis.set_major_formatter(FixedFormatter([f"{d:g}" if d < 20 else f"{d:.0f}" for d in ticks_km]))


def terrain_colors(is_trail) -> list[str]:
    """Per-point colour list from a 0/1 terrain array."""
    return [TERRAIN_COLORS[int(t)] for t in is_trail]


def plot_2d(ax, fit, regressors, distance_transform, X_train, y_train, train_df, test_df,
            X_test, y_test, show_test, show_residuals, show_true_surface):
    """2D view: one continuous regressor on x (plus, optionally, terrain as colour)."""
    has_trail = "trail" in regressors
    c = [r for r in regressors if r in CONTINUOUS_REGRESSORS][0]
    j_c = regressors.index(c)
    x_train = X_train[:, j_c]
    trail_train = train_df["is_trail"].to_numpy()
    levels = (0, 1) if has_trail else (None,)

    # Plot train first and freeze the x/y-limits from train alone, before
    # anything else is added (same rule as L2_runner_fits.py): test points,
    # the true curve and fitted lines never widen the axes.
    train_kwargs = dict(TRAIN_SCATTER_KWARGS)
    if has_trail:
        train_kwargs["color"] = terrain_colors(trail_train)
    ax.scatter(x_train, y_train, **train_kwargs)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()

    if show_test and test_df is not None:
        if has_trail:
            ax.scatter(X_test[:, j_c], y_test, color=terrain_colors(test_df["is_trail"]),
                       s=TEST_SCATTER_KWARGS["s"], alpha=TEST_TERRAIN_ALPHA, zorder=2)
        else:
            ax.scatter(X_test[:, j_c], y_test, **TEST_SCATTER_KWARGS)

    x_grid = np.linspace(*xlim, N_GRID_2D)

    if show_true_surface:
        for t in levels:
            values = {c: x_grid} if t is None else {c: x_grid, "trail": t}
            ax.plot(x_grid, true_mean_on_grid(values, distance_transform, train_df), **TRUE_CURVE_KWARGS)

    if fit is not None:
        # One line per terrain level; with trail these are parallel (same
        # slope, intercepts differing by the trail coefficient).
        for t in levels:
            values = {c: x_grid} if t is None else {c: x_grid, "trail": t}
            color = FIT_COLOR_CYCLE[0] if t is None else TERRAIN_COLORS[t]
            ax.plot(x_grid, predict_on_grid(fit, regressors, values), color=color, lw=2, zorder=4)

        if show_residuals:
            y_hat = fit["predict"](X_train)
            ax.vlines(x_train, y_train, y_hat, **RESIDUAL_KWARGS)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.yaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
    if c == "distance":
        set_distance_ticks(ax.xaxis, distance_transform, xlim)
    return c
