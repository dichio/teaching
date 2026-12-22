"""
Lecture 4, slides 17-19 and 25-26 (recapped in Lecture 5, slides 4-5;
Lecture 6, slides 28-29; Lecture 7, slide 5): least squares with two
predictors, the runner pace against race distance and weekly training
volume, the fitted plane in 3D with the residuals.

Data: data/runner_pace_multi.csv (written by make_runner.py; preset
runner_pace_multi, 30 training + 100 test runners), columns split,
distance_km, weekly_km, terrain, is_trail, pace_min_per_km,
true_pace_min_per_km. Only the training runners are fitted and drawn.

Model: ordinary least squares in matrix form, pace = X beta + eps, for any
subset of the regressors "distance", "weekly" and "trail", with distance
raw (km) or log(km); beta_hat = (X^T X)^{-1} X^T y with standard errors
(runner/src/ols.py, which also holds the 2D figure, shared with
L3_joint_density.py). The figure type follows from the regressors:
    one continuous                  -> 2D scatter + fitted line
    one continuous + trail          -> 2D, coloured by terrain, two parallel lines
                                       (or 3D with terrain on a 0/1 axis, view="3d")
    distance + weekly               -> 3D scatter + fitted plane
    distance + weekly + trail       -> 3D, coloured by terrain, two parallel planes
The 3D figures use the box, camera presets and back-pane projections of
runner/src/plot3d.py (shared with L6_runner_knn_2d.py): 14 x 12 cm, the
training points and their projections on the back panes, the plane's
intersections with them (the two partial effects), residuals black and
dotted.

Figures (results/, PDF and a 300 dpi PNG, no labels: the slides carry
them). The default FIGURE_SET makes exactly the slide figure:
    L4_runner_ols_train_distance-weekly_raw_3d_fit_resid_view1.pdf
        pace on distance and weekly volume (raw km), the fitted plane and
        the residuals, camera preset view1
Other figures (2D fits on distance or log distance, the log-distance plane,
terrain, other camera presets view2 and view3) are listed, commented out,
in FIGURE_SET: on no slide.
Report: L4_runner_ols_<name>.txt next to each figure with a fit
(coefficients with standard errors and their reading in sec/km, sigma_hat,
rank and condition number of X, train MSE, RMSE, R^2).
The slides show this figure in an earlier style (fonts); same data and
fit.

Run: python materials/runner/scripts/L4_runner_ols.py (from any working
directory). No randomness.

Notation: X the n x (p + 1) design matrix (bold on the slides), y the
paces, beta_hat the least-squares coefficients, n = 30 training runners,
p regressors. Code: distance_km, weekly_km, n, p.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass, field, replace
import itertools
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, FixedLocator, FixedFormatter

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import apply_style, save_pdf_png, tight_layout  # noqa: E402
from runner.src.analysis import (  # noqa: E402
    DATA_DIR, FIT_COLOR_CYCLE, RESULTS_DIR, TERRAIN_COLORS, TEST_SCATTER_KWARGS,
    TRUE_CURVE_KWARGS, Y_COL, format_pace_mmss, load_data, new_figure,
)
from runner.src.generator import TERRAIN_LABELS  # noqa: E402
from runner.src.ols import (  # noqa: E402
    CONTINUOUS_REGRESSORS, TEST_TERRAIN_ALPHA, TRAIN_SCATTER_KWARGS, build_features,
    feature_names, fit_ols, normalize_regressors, plot_2d, predict_on_grid, set_distance_ticks,
    terrain_colors, true_mean_on_grid,
)
from runner.src.plot3d import (  # noqa: E402
    N_GRID_3D, PLANE_ALPHA, POINT_3D_KWARGS, VIEW_PRESETS, data_limits_3d, draw_point_projections,
    draw_surface_projections, new_figure_3d, use_manual_draw_order,
)

DATA_PATH = DATA_DIR / "runner_pace_multi.csv"
OUT_DIR = RESULTS_DIR
STEM = "L4_runner_ols"

# The 2D figures use FIGSIZE_CM (runner/src/analysis.py); the 3D figure size,
# camera presets and box style are in runner/src/plot3d.py (shared with
# L6_runner_knn_2d.py).

# Plot styling conventions for the 3D figures used only here (the 2D/shared
# ones are in runner/src/analysis.py, runner/src/ols.py and runner/src/plot3d.py).

# 3D residual segments: black, dotted. The dash pattern is an explicit
# (offset, (on, off)) tuple, in units of the line width, with round caps, so
# the dots look the same in the PDF and the PNG.
RESIDUAL_COLOR_3D = "black"
RESIDUAL_LW_3D = 0.8
RESIDUAL_LINESTYLE_3D = (0, (1, 2))
RESIDUAL_CAPSTYLE_3D = "round"
PLANE_WIREFRAME_KWARGS = dict(lw=0.6, alpha=0.7, rstride=2, cstride=2)   # plane_style="wireframe"
STRIP_ALPHA = 0.12          # faint strip joining the two lines on the 0/1 terrain axis


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # Any subset of ["distance", "weekly", "trail"] (except ["trail"] alone).
    regressors: list = field(default_factory=lambda: ["distance", "weekly"])
    distance_transform: str = "raw"   # "raw": distance_km; "log": log(distance_km). Target is pace either way.
    view: str = "auto"                # "auto", "2d" or "3d"; only matters for one continuous + trail
    show_test: bool = False
    show_fit: bool = True
    show_residuals: bool = False      # vertical segments from each train point to the fitted line/plane
    show_true_surface: bool = False   # the oracle's view (the true f, unknown in practice); False by default
    plane_alpha: float = PLANE_ALPHA  # opacity of the fitted plane(s) in 3D
    plane_style: str = "surface"      # 3D fitted plane(s): "surface" (translucent) or "wireframe"
    # 3D camera presets (see VIEW_PRESETS); one figure is saved per preset.
    # If empty, a single figure is saved with the elev/azim below.
    view_presets: dict = field(default_factory=lambda: dict(VIEW_PRESETS))
    elev: float = 25.0                # 3D camera elevation (degrees), used only without presets
    azim: float = -130.0              # 3D camera azimuth (degrees), used only without presets
    show_axis_labels: bool = False    # axis labels with units (off: figures are read with the report)
    data_path: Path = DATA_PATH
    out_dir: Path = OUT_DIR


CONFIG = Config()

# Figures produced by main(): each entry overrides CONFIG for one make_plot()
# call. Default: the slide figure.
FIGURE_SET = [
    # L4_runner_ols_train_distance-weekly_raw_3d_fit_resid_view1: L4 17-19, 25-26; L5 4-5; L6 28-29; L7 5
    dict(regressors=["distance", "weekly"], distance_transform="raw", show_residuals=True,
         view_presets={"view1": VIEW_PRESETS["view1"]}),
    # Not on the slides:
    # dict(regressors=["distance"], distance_transform="raw"),
    # dict(regressors=["distance"], distance_transform="log"),
    # dict(regressors=["distance", "weekly"], distance_transform="log", show_residuals=True),
    # dict(regressors=["distance", "weekly"], distance_transform="raw", show_residuals=True),   # views 1-3
    # dict(regressors=["distance", "trail"], distance_transform="log", view="2d"),
    # dict(regressors=["distance", "weekly", "trail"], distance_transform="log"),
]


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def _coefficient_interpretation(name: str, beta: float, se: float) -> str:
    """Human-readable unit conversion of one coefficient: pace effects in sec/km."""
    if name == "intercept":
        # intercept is a pace (min/km), readable as M:SS like the pace axis.
        return f"{format_pace_mmss(beta)} min/km at all regressors = 0"
    sec, sec_se = beta * 60, se * 60
    if name == "distance_km":
        unit = "sec/km per extra race km"
    elif name == "log(distance_km)":
        unit = "sec/km per unit of log(distance)"
    elif name == "weekly_km":
        unit = "sec/km per extra weekly km"
    elif name == "is_trail":
        unit = "sec/km, trail vs. road"
    else:
        unit = "sec/km per unit"
    return f"{sec:+.2f} ± {sec_se:.2f} {unit}"


def format_report(fit: dict, show_test_metrics: bool = False) -> str:
    """
    Render one fit's results as an aligned, human-readable text block.

    Only train metrics are shown by default. Test metrics are still computed
    by fit_ols() whenever test data is given (fit["test"]), and are included
    here with show_test_metrics=True.
    """
    lines = [f"=== {fit['label']} fit: pace ~ {' + '.join(fit['names'][1:])} ==="]
    lines.append(f"  {'regressors':<14}: {', '.join(fit['regressors'])}")
    if "distance" in fit["regressors"]:
        lines.append(f"  {'distance':<14}: {fit['distance_transform']}")
    lines.append(f"  {'n':<14}: {fit['n']}")
    lines.append(f"  {'p':<14}: {fit['p']}")
    lines.append("")

    # Coefficient table: estimate and standard error in model units (min/km
    # per unit of regressor), then the same effect converted to sec/km.
    width = max(len(name) for name in fit["names"])
    lines.append(f"  {'coefficient':<{width}}  {'estimate':>9}  {'std.err':>8}  interpretation")
    for name, beta, se in zip(fit["names"], fit["beta_hat"], fit["se"]):
        lines.append(f"  {name:<{width}}  {beta:>9.4f}  {se:>8.4f}  {_coefficient_interpretation(name, beta, se)}")
    lines.append("")

    lines.append(f"  {'sigma_hat':<14}: {fit['sigma_hat']:.4f}  ({fit['sigma_hat'] * 60:.1f} sec/km)")
    lines.append(f"  {'rank(X)':<14}: {fit['rank']}  (of {fit['p'] + 1} columns)")
    lines.append(f"  {'cond(X)':<14}: {fit['cond']:.1f}")
    lines.append(f"  {'train MSE':<14}: {fit['train']['mse']:.4f}")
    lines.append(f"  {'train RMSE':<14}: {fit['train']['rmse']:.4f}")
    lines.append(f"  {'train R2':<14}: {fit['train']['r2']:.4f}")
    if show_test_metrics and "test" in fit:
        lines.append(f"  {'test MSE':<14}: {fit['test']['mse']:.4f}")
        lines.append(f"  {'test RMSE':<14}: {fit['test']['rmse']:.4f}")
        lines.append(f"  {'test R2':<14}: {fit['test']['r2']:.4f}")

    return "\n".join(lines)


# ----------------------------------------------------------------------
# Filename scheme
# ----------------------------------------------------------------------
def build_basename(
    show_test: bool,
    regressors: list[str],
    distance_transform: str,
    view: str,
    show_fit: bool,
    show_residuals: bool,
    show_true_surface: bool,
) -> str:
    """
    Build a descriptive filename (without extension) that encodes, in a
    fixed order: train/test, regressors, distance transform (only when
    distance is a regressor), view (2d/3d), fit, residuals, true surface.
    Prefixed with STEM, "L4_runner_ols_".
    Example: "L4_runner_ols_train_distance-weekly_log_3d_fit_resid". 3D figures get
    the camera-preset name appended (e.g. "..._resid_view1"); the report
    keeps the plain basename.
    """
    parts = [f"{STEM}_train"]
    if show_test:
        parts.append("test")
    parts.append("-".join(regressors))
    if "distance" in regressors:
        parts.append(distance_transform)
    parts.append(view)
    if show_fit:
        parts.append("fit")
    if show_residuals:
        parts.append("resid")
    if show_true_surface:
        parts.append("true")
    return "_".join(parts)


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def choose_view(regressors: list[str], view: str = "auto") -> str:
    """Pick "2d" or "3d" from the (normalized) regressor list; see the module docstring."""
    n_continuous = sum(r in CONTINUOUS_REGRESSORS for r in regressors)
    has_trail = "trail" in regressors
    if view not in ("auto", "2d", "3d"):
        raise ValueError(f"view must be 'auto', '2d' or '3d', got {view!r}")
    if n_continuous == 2:
        allowed, default = ("3d",), "3d"
    elif has_trail:
        allowed, default = ("2d", "3d"), "2d"
    else:
        allowed, default = ("2d",), "2d"
    if view == "auto":
        return default
    if view not in allowed:
        raise ValueError(f"view={view!r} is not available for regressors {regressors}")
    return view


def _axis_label(r: str, distance_transform: str) -> str:
    """Axis label with units, for show_axis_labels=True."""
    if r == "distance":
        return "distance (km, log scale)" if distance_transform == "log" else "distance (km)"
    if r == "weekly":
        return "weekly volume (km/week)"
    return "terrain"


def _draw_plane(ax, gx, gy, gz, color, plane_alpha: float, plane_style: str, zorder: int) -> None:
    """Draw one fitted plane on the grid (gx, gy, gz), as a translucent surface or a wireframe."""
    if plane_style == "surface":
        ax.plot_surface(gx, gy, gz, color=color, alpha=plane_alpha, linewidth=0, shade=False,
                        antialiased=False, axlim_clip=True, zorder=zorder)
    elif plane_style == "wireframe":
        ax.plot_wireframe(gx, gy, gz, color=color, axlim_clip=True, zorder=zorder, **PLANE_WIREFRAME_KWARGS)
    else:
        raise ValueError(f"plane_style must be 'surface' or 'wireframe', got {plane_style!r}")


def _plot_3d(ax, fit, regressors, distance_transform, X_train, y_train, train_df, test_df,
             X_test, y_test, show_test, show_residuals, show_true_surface,
             plane_alpha: float = PLANE_ALPHA, plane_style: str = "surface"):
    """
    3D view, pace on the vertical axis. Two cases:
    - distance + weekly (+ trail): x = distance, y = weekly; fitted plane
      (two parallel planes, coloured by terrain, if trail is included).
    - one continuous + trail: x = continuous, y = terrain on a 0/1 axis; the
      two fitted lines at 0 (road) and 1 (trail), joined by a faint strip
      (which is simply the fitted plane over the 0/1 terrain axis).

    Draw order (with manual ordering, see plot3d.use_manual_draw_order): true
    surface and test points at the back, then points below the (lowest)
    fitted plane, that plane, the points above it (and below the next plane,
    if any), ..., and finally the residual segments on top. Seen from above
    (elev > 0), points above a plane then appear in front of it and points
    below appear behind it.
    """
    has_trail = "trail" in regressors
    continuous = [r for r in regressors if r in CONTINUOUS_REGRESSORS]
    terrain_axis = len(continuous) == 1   # terrain is the y axis rather than a colour
    x_name = continuous[0]
    y_name = "trail" if terrain_axis else continuous[1]

    # Plot coordinates of each point: the model columns (log-distance if log).
    X_plot_train = np.column_stack([X_train[:, regressors.index(x_name)], X_train[:, regressors.index(y_name)]])
    trail_train = train_df["is_trail"].to_numpy()
    # Terrain views: terrain colours, with the 2D point style; otherwise all
    # points black (POINT_3D_KWARGS).
    base_kwargs = TRAIN_SCATTER_KWARGS if has_trail else POINT_3D_KWARGS
    point_colors = np.array(terrain_colors(trail_train) if has_trail
                            else [base_kwargs["color"]] * len(y_train))
    point_kwargs = {k: v for k, v in base_kwargs.items() if k not in ("color", "zorder")}

    # Freeze x/y/z limits from the train data alone, before anything else is
    # added: scatter all train points once, read the autoscaled limits, then
    # remove them again (they are redrawn below, in depth layers). Overlays
    # use axlim_clip=True, since 3D axes don't clip by default.
    # One exception, below: the pace (z) range is widened just enough to hold
    # the fitted plane(s)/lines, since clipping a surface leaves ragged edges.
    xlim, ylim, zlim = data_limits_3d(ax, X_plot_train[:, 0], X_plot_train[:, 1], y_train)

    manual_order = use_manual_draw_order(ax)
    zorders = itertools.count(1)   # each draw step gets the next zorder = its place in the draw order

    x_grid = np.linspace(*xlim, N_GRID_3D)

    # --- Background: true regression function and test points -------------
    if show_true_surface:
        zo = next(zorders)
        if terrain_axis:
            for t in (0, 1):
                z_true = true_mean_on_grid({x_name: x_grid, "trail": t}, distance_transform, train_df)
                ax.plot(x_grid, np.full_like(x_grid, t), z_true, axlim_clip=True,
                        **dict(TRUE_CURVE_KWARGS, zorder=zo))
        else:
            gx, gy = np.meshgrid(x_grid, np.linspace(*ylim, N_GRID_3D))
            for t in ((0, 1) if has_trail else (None,)):
                values = {x_name: gx, y_name: gy} if t is None else {x_name: gx, y_name: gy, "trail": t}
                ax.plot_wireframe(gx, gy, true_mean_on_grid(values, distance_transform, train_df),
                                  color=TRUE_CURVE_KWARGS["color"], lw=0.8, rstride=3, cstride=3,
                                  axlim_clip=True, zorder=zo)

    if show_test and test_df is not None:
        x_t = X_test[:, regressors.index(x_name)]
        y_t = X_test[:, regressors.index(y_name)]
        test_color = terrain_colors(test_df["is_trail"]) if has_trail else TEST_SCATTER_KWARGS["color"]
        ax.scatter(x_t, y_t, y_test, color=test_color, s=TEST_SCATTER_KWARGS["s"],
                   alpha=TEST_TERRAIN_ALPHA if has_trail else 1.0, depthshade=False,
                   axlim_clip=True, zorder=next(zorders))

    # --- Fitted surfaces, each as (fitted value at every train point, draw function) ---
    surfaces = []
    if fit is not None:
        if terrain_axis:
            gx, gy = np.meshgrid(x_grid, np.array([0.0, 1.0]))
            gz = predict_on_grid(fit, regressors, {x_name: gx, "trail": gy})
            zlim = (min(zlim[0], gz.min()), max(zlim[1], gz.max()))

            def draw_strip(zo, gx=gx, gy=gy, gz=gz):
                ax.plot_surface(gx, gy, gz, color="#929292", alpha=STRIP_ALPHA, linewidth=0,
                                shade=False, axlim_clip=True, zorder=zo)
                for t in (0, 1):
                    ax.plot(x_grid, np.full_like(x_grid, t), gz[t], color=TERRAIN_COLORS[t], lw=2.5,
                            axlim_clip=True, zorder=zo)

            # Every point sits on its own terrain line, so "above/below" is
            # simply the sign of its residual.
            surfaces.append((fit["predict"](X_train), draw_strip))
        else:
            gx, gy = np.meshgrid(x_grid, np.linspace(*ylim, N_GRID_3D))
            for t in ((0, 1) if has_trail else (None,)):
                values = {x_name: gx, y_name: gy}
                X_on_plane = X_train.copy()   # every train point's (x, y), on this plane's terrain level
                if t is not None:
                    values["trail"] = t
                    X_on_plane[:, regressors.index("trail")] = t
                gz = predict_on_grid(fit, regressors, values)
                zlim = (min(zlim[0], gz.min()), max(zlim[1], gz.max()))
                color = FIT_COLOR_CYCLE[0] if t is None else TERRAIN_COLORS[t]
                draw = lambda zo, gx=gx, gy=gy, gz=gz, color=color: _draw_plane(
                    ax, gx, gy, gz, color, plane_alpha, plane_style, zo)
                surfaces.append((fit["predict"](X_on_plane), draw))
            # The planes are parallel, so they have a fixed bottom-to-top order.
            surfaces.sort(key=lambda s: s[0].mean())

    # --- Points and planes, interleaved bottom to top -----------------------
    # A point's layer = number of fitted surfaces below it (0 = below all).
    layer = np.zeros(len(y_train), dtype=int)
    for z_surface, _ in surfaces:
        layer += y_train > z_surface
    for k in range(len(surfaces) + 1):
        in_layer = layer == k
        if in_layer.any():
            ax.scatter(X_plot_train[in_layer, 0], X_plot_train[in_layer, 1], y_train[in_layer],
                       color=point_colors[in_layer], depthshade=False, zorder=next(zorders), **point_kwargs)
        if k < len(surfaces):
            surfaces[k][1](next(zorders))

    # --- Residual segments, on top ------------------------------------------
    if fit is not None and show_residuals:
        # Vertical segments from each train point to its fitted value (with
        # trail, on its own terrain's plane), black and dotted, drawn as a
        # single polyline with NaN breaks between segments.
        y_hat = fit["predict"](X_train)
        nan = np.full(len(y_train), np.nan)
        seg_x = np.column_stack([X_plot_train[:, 0]] * 2 + [nan]).ravel()
        seg_y = np.column_stack([X_plot_train[:, 1]] * 2 + [nan]).ravel()
        seg_z = np.column_stack([y_train, y_hat, nan]).ravel()
        ax.plot(seg_x, seg_y, seg_z, color=RESIDUAL_COLOR_3D, lw=RESIDUAL_LW_3D,
                linestyle=RESIDUAL_LINESTYLE_3D, dash_capstyle=RESIDUAL_CAPSTYLE_3D,
                zorder=next(zorders))

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_zlim(zlim)
    ax.zaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
    if x_name == "distance":
        set_distance_ticks(ax.xaxis, distance_transform, xlim)
    if terrain_axis:
        ax.yaxis.set_major_locator(FixedLocator([0, 1]))
        ax.yaxis.set_major_formatter(FixedFormatter([TERRAIN_LABELS[0], TERRAIN_LABELS[1]]))
    return x_name, y_name, manual_order


def make_plot(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame = None,
    regressors: list = ("distance", "weekly"),
    distance_transform: str = "raw",
    view: str = "auto",
    show_test: bool = False,
    show_fit: bool = True,
    show_residuals: bool = False,
    show_true_surface: bool = False,
    plane_alpha: float = PLANE_ALPHA,
    plane_style: str = "surface",
    view_presets: dict = VIEW_PRESETS,
    elev: float = 25.0,
    azim: float = -130.0,
    show_axis_labels: bool = False,
    out_dir: Path = OUT_DIR,
):
    """
    Fit pace ~ regressors by OLS on the train data and produce one figure,
    with independent, combinable overlays:

    - regressors: any subset of ["distance", "weekly", "trail"] (at least one
      continuous); the view (2D/3D) follows from it, see choose_view()
    - distance_transform: "raw" (km) or "log" (log km) for the distance regressor
    - view: "auto", or force "2d"/"3d" where both are available (one
      continuous regressor + trail)
    - show_test: overlay the test set (off by default: figures show training
      data only)
    - show_fit: overlay the fitted line(s)/plane(s)
    - show_residuals: vertical segments from each train point to the fit
      (in 3D, black and dotted)
    - show_true_surface: overlay the true regression function (the
      oracle's view: unknown in practice; False by default, as on the slides).
      Regressors that are not plotted are held at weekly_ref / road.
    - plane_alpha, plane_style: opacity of the fitted plane(s), and whether
      they are drawn as a translucent "surface" or a "wireframe" (3D only)
    - view_presets: {name: (elev, azim)} 3D camera presets; the 3D figure is
      saved once per preset, with "_<name>" appended to the filename. If
      empty/None, a single 3D figure is saved with elev, azim.
    - show_axis_labels: label the axes with units (off by default)

    The figure (.pdf and .png) and its accompanying fit report (.txt, same
    basename, train metrics only) are saved into out_dir. Returns the list
    of fit-report dicts (empty if show_fit is off); these still hold the
    test metrics under fit["test"] when test_df is given.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    regressors = normalize_regressors(regressors)
    view = choose_view(regressors, view)
    names = feature_names(regressors, distance_transform)

    # Test metrics are computed whenever test data was loaded (kept in
    # fit["test"]), but neither drawn nor printed by default.
    X_train = build_features(train_df, regressors, distance_transform)
    y_train = train_df[Y_COL].to_numpy()
    X_test = build_features(test_df, regressors, distance_transform) if test_df is not None else None
    y_test = test_df[Y_COL].to_numpy() if test_df is not None else None

    fits = []
    fit = None
    if show_fit:
        fit = fit_ols(X_train, y_train, X_test, y_test, names=names)
        fit.update(regressors=regressors, distance_transform=distance_transform)
        fits.append(fit)

    plot_args = (fit, regressors, distance_transform, X_train, y_train, train_df, test_df,
                 X_test, y_test, show_test, show_residuals, show_true_surface)
    basename = build_basename(show_test, regressors, distance_transform, view,
                              show_fit, show_residuals, show_true_surface)

    # No axis labels (unless show_axis_labels), title, or legend on the figure
    # itself — it's meant to be read alongside the printed/saved report
    # below, which carries all the detail a legend would otherwise encode.
    if view == "2d":
        fig, ax = new_figure()
        x_name = plot_2d(ax, *plot_args)
        if show_axis_labels:
            ax.set_xlabel(_axis_label(x_name, distance_transform))
            ax.set_ylabel("pace (min/km)")
        tight_layout(fig)
        save_pdf_png(fig, out_dir, basename)
    else:
        # Draw once, then only move the camera for each preset and save.
        presets = dict(view_presets) if view_presets else {None: (elev, azim)}
        fig, ax = new_figure_3d(*next(iter(presets.values())))
        x_name, y_name, manual_order = _plot_3d(ax, *plot_args, plane_alpha=plane_alpha, plane_style=plane_style)
        if show_axis_labels:
            ax.set_xlabel(_axis_label(x_name, distance_transform))
            ax.set_ylabel(_axis_label(y_name, distance_transform))
            ax.set_zlabel("pace (min/km)")
        # Projections of the train points onto the back panes (when both
        # horizontal axes are continuous), and intersections of a single
        # fitted plane with them; which panes are at the back depends on the
        # camera, so both are redrawn per preset (points first, lines on top).
        wall_points = y_name != "trail"
        single_plane = fit is not None and "trail" not in regressors and y_name != "trail"
        x_points = X_train[:, regressors.index(x_name)]
        y_points = X_train[:, regressors.index(y_name)]
        projection_points, projection_lines = [], []
        for preset_name, (preset_elev, preset_azim) in presets.items():
            if manual_order and preset_elev < 0:
                print(f"WARNING: preset {preset_name!r} looks from below (elev < 0); the manual draw "
                      "order assumes a view from above, so points above/below the plane will look swapped.")
            ax.view_init(elev=preset_elev, azim=preset_azim)
            if wall_points:
                for artist in projection_points:
                    artist.remove()
                projection_points = draw_point_projections(ax, x_points, y_points, y_train,
                                                           preset_elev, preset_azim)
            if single_plane:
                for line in projection_lines:
                    line.remove()
                # Intersections of the fitted plane with the back panes: for
                # a plane, their slopes are the two partial effects.
                projection_lines = draw_surface_projections(
                    ax, lambda x, y: predict_on_grid(fit, regressors, {x_name: x, y_name: y}),
                    preset_elev, preset_azim)
            save_pdf_png(fig, out_dir, basename if preset_name is None else f"{basename}_{preset_name}")

    print(f"=== {basename} ===")
    print(f"  {'regressors':<18}: {regressors}")
    print(f"  {'distance_transform':<18}: {distance_transform}")
    print(f"  {'view':<18}: {view}")
    print(f"  {'show_test':<18}: {show_test}")
    print(f"  {'show_fit':<18}: {show_fit}")
    print(f"  {'show_residuals':<18}: {show_residuals}")
    print(f"  {'show_true_surface':<18}: {show_true_surface}")
    if view == "3d":
        print(f"  {'plane_style':<18}: {plane_style} (alpha {plane_alpha:g})")
        print(f"  {'view_presets':<18}: {dict(view_presets) if view_presets else (elev, azim)}")
    print()

    if fits:
        log = Report()      # printed, and written next to the figure
        log.blocks(format_report(fit) for fit in fits)
        log.write(out_dir / f"{basename}.txt")
        print()

    return fits


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """One make_plot() call per FIGURE_SET entry (CONFIG with the entry's fields overridden)."""
    apply_style()   # course-wide font sizes (common/plot_style.py), before any figure
    train_df, test_df = load_data(cfg.data_path)
    for overrides in figure_set:
        c = replace(cfg, **overrides)
        make_plot(
            train_df,
            test_df,
            regressors=c.regressors,
            distance_transform=c.distance_transform,
            view=c.view,
            show_test=c.show_test,
            show_fit=c.show_fit,
            show_residuals=c.show_residuals,
            show_true_surface=c.show_true_surface,
            plane_alpha=c.plane_alpha,
            plane_style=c.plane_style,
            view_presets=c.view_presets,
            elev=c.elev,
            azim=c.azim,
            show_axis_labels=c.show_axis_labels,
            out_dir=c.out_dir,
        )


if __name__ == "__main__":
    main()
