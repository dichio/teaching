"""
Plotting helpers shared by the Lecture 5 penguins scripts (L5_*.py).

Two views only: p = 1 feature (a line) and p = 2 features (a plane);
check_view() raises an error for anything else. Class colours come from
common/plot_style.SPECIES_COLORS, one colour per species.

Layout: the plot area (the axes) is a square of side PLOT_SIDE_CM, the
one constant to tune, the same physical size in every figure. The canvas
is the plot area plus fixed margins in cm, one set per mode (the scripts'
`minimal` option):
    MARGINS_FULL_CM     room for the tick numbers, the axis labels (also
                        the right axis of the p = 1 density overlay) and
                        up to three lines of legend above the axes;
    MARGINS_MINIMAL_CM  room for the tick numbers only, plus a small pad,
                        so the minimal figure is tight around the plot.
So all full figures share one canvas size and axes position, and all
minimal figures share another. No tight_layout or bbox_inches="tight":
the margins are sized once for the widest tick labels of the lecture
figures (see the comment at the constants), not per figure; save_pdf()
warns if anything still reaches beyond the canvas. Figures are saved as
PDF only, with common.plot_style's save_pdf() (byte-stable). The plot side
and the training-point markers can be set per figure (plot_side_cm,
train_marker_kwargs): the defaults are PLOT_SIDE_CM and TRAIN_MARKER_KWARGS
(L5_bayes_idealised.py uses a 12 cm plot area and smaller markers).

Axes: each feature has the same limits and ticks in every figure,
whatever the classes shown: feature_axis_limits() computes the limits
from the cleaned data of all three species (range plus AXIS_MARGIN_FRACTION
of it on each side), and FEATURE_TICK_STEP sets round tick spacings. So a
figure of two species keeps the empty area where the third would be.
p = 1 figures share a band below 0 for the rug of points (room for three
rows, whatever K), so their vertical layout is the same too.

Regions and boundaries are drawn from "decision scores": an (m, K) array
whose largest entry is the predicted class at each of m points (posterior
probabilities, or log(pi_k f_k(x)), ...). Regions are shaded in the class
colour; the boundaries, where the two largest scores are equal, are black
lines (also needed because pale tints are hard to tell apart for some
colour-blind viewers, see common/plot_style.py).

Map colouring (the scripts' map_mode), from a model's posteriors P(k | x):
"regions" (flat class tints), "confidence" (the winning class, stronger
where the largest posterior is higher) or "posterior_blend" (the class
colours averaged with the posteriors as weights, in linear light):
map_colouring() turns the posteriors into the arguments of the region
drawing. Marked points (the scripts' marked_points): check_marked_points(),
draw_marked_points() and marked_point_lines() for the report. Both are used
by L5_bayes_idealised.py and L5_classifier_explorer.py.

Axis labels name the features as realisations, lowercase as in
docs/notations.md: x at p = 1, x_1 and x_2 at p = 2, with their units.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator

from common.plot_style import (  # noqa: F401  (re-exported for the L5 scripts)
    BOUNDARY_COLOR, BOUNDARY_LW, CONFIDENCE_ALPHA_MAX, REGION_ALPHA, SPECIES_COLORS,
    draw_regions_2d, hide_top_right_spines, new_figure_cm, region_rgb, region_strength,
)
from penguins.src.data import CLASS_COL, load_penguins

# Side of the square plot area (axes) of every lecture figure (cm): the one size to tune.
PLOT_SIDE_CM = 10.0
# Fixed margins around the plot area (cm), see the module docstring. Sized
# from the widest elements of 120 renders (both scripts, the
# features bill length, bill depth and flipper length at p = 1 and every
# pair at p = 2, K = 2 and 3, all methods, density models and toggles):
# the largest reach beyond the plot area on each side, plus a 0.15 cm pad,
# rounded up to 0.05 cm.
#   full:    left 2.33 (y label beside 5-character tick numbers such as
#            0.015, and the widest legend), right 2.33 (right axis of the
#            p = 1 density overlay), bottom 1.45 (tick numbers and x label),
#            top 2.42 (three-line legend: title and two rows).
#   minimal: left 1.62 and right 1.62 (5-character tick numbers; the right
#            margin is for the density-axis numbers of the explorer's p = 1
#            overlay, kept in the minimal version), bottom 0.74 (tick
#            numbers), top 0.19 (half a tick number at the top edge).
# Body mass densities have wider tick numbers (up to 7 characters) and do
# not fit: save_pdf() warns when anything reaches beyond the canvas.
MARGINS_FULL_CM = {"left": 2.5, "right": 2.5, "bottom": 1.6, "top": 2.6}
MARGINS_MINIMAL_CM = {"left": 1.8, "right": 1.8, "bottom": 0.9, "top": 0.35}

# Display name and unit of each feature.
FEATURE_NAMES = {
    "bill_length_mm": ("bill length", "mm"),
    "bill_depth_mm": ("bill depth", "mm"),
    "flipper_length_mm": ("flipper length", "mm"),
    "body_mass_g": ("body mass", "g"),
}
# Axis limits: data range of all three species plus this fraction of it on each side.
AXIS_MARGIN_FRACTION = 0.05
# Tick spacing per feature (round numbers, in the feature's unit).
FEATURE_TICK_STEP = {
    "bill_length_mm": 5.0,
    "bill_depth_mm": 2.0,
    "flipper_length_mm": 10.0,
    "body_mass_g": 1000.0,
}
# Posterior-probability axis of the p = 1 figures.
POSTERIOR_TOP = 1.0
POSTERIOR_TICKS = [0.0, 0.5, 1.0]
# Rug band below 0 in p = 1 figures, as fractions of the curves' axis top:
# row k at -(k + 1) * RUG_STEP, room for RUG_MAX_ROWS rows whatever K.
RUG_STEP = 0.07
RUG_MAX_ROWS = 3

# Points: train filled, test hollow.
TRAIN_MARKER_KWARGS = dict(s=50, edgecolors="white", linewidths=1.0, zorder=3)
TEST_MARKER_KWARGS = dict(s=30, linewidths=1.0, zorder=4)
RUG_MARKER_SIZE = 18

# Region shading and boundary style (REGION_ALPHA, CONFIDENCE_ALPHA_MAX,
# BOUNDARY_COLOR, BOUNDARY_LW) and draw_regions_2d() live in
# common/plot_style.py since Lecture 6 (also used by curse/), imported below.

# Overlays of the generative methods.
MEAN_MARKER_KWARGS = dict(marker="s", s=100, edgecolors="w", linewidths=1.0, zorder=6)
ELLIPSE_LEVELS_SD = (1.0, 2.0)
ELLIPSE_KWARGS = dict(fill=False, linestyle="--", linewidth=1.3, zorder=5)

# Map colouring of the input space (see map_colouring()).
MAP_MODES = ("regions", "confidence", "posterior_blend")
# Marked points: small white disc with a black outline, above everything else.
MARKED_POINT_KWARGS = dict(marker="o", s=40, facecolors="white", edgecolors="black",
                           linewidths=1.3, zorder=7, clip_on=False)


def check_view(features) -> int:
    """Return p = len(features); only p = 1 and p = 2 can be drawn."""
    p = len(features)
    if p not in (1, 2):
        raise ValueError(f"Only p = 1 or p = 2 features can be plotted, got p = {p}: {list(features)}.")
    return p


def feature_label(col: str, symbol: str) -> str:
    """Axis label 'name $symbol$ (unit)', e.g. 'bill length $x_1$ (mm)'."""
    name, unit = FEATURE_NAMES[col]
    return f"{name} ${symbol}$ ({unit})"


def feature_symbols(p: int) -> list:
    """Symbols of the features on the axes: x at p = 1, x_1 and x_2 at p = 2."""
    return ["x"] if p == 1 else ["x_1", "x_2"]


def class_colors(classes) -> list:
    """The colour of each class (species), in class order."""
    return [SPECIES_COLORS[name] for name in classes]


# ----------------------------------------------------------------------
# Canvas, saving, legend
# ----------------------------------------------------------------------
def canvas_size_cm(minimal: bool = False, plot_side_cm: float = PLOT_SIDE_CM) -> tuple:
    """(width, height) of the canvas in cm: the plot area plus the margins of the mode."""
    m = MARGINS_MINIMAL_CM if minimal else MARGINS_FULL_CM
    return plot_side_cm + m["left"] + m["right"], plot_side_cm + m["bottom"] + m["top"]


def figure_size_text(minimal: bool = False, plot_side_cm: float = PLOT_SIDE_CM) -> str:
    """Canvas and plot-area size, for the reports."""
    width, height = canvas_size_cm(minimal, plot_side_cm)
    return f"{width:g} x {height:g} cm canvas, plot area {plot_side_cm:g} x {plot_side_cm:g} cm"


def new_lecture_figure(minimal: bool = False, plot_side_cm: float = PLOT_SIDE_CM):
    """
    (fig, ax): the canvas of the mode (canvas_size_cm()) with the square
    plot area of side plot_side_cm at the fixed margins of the mode, top and
    right spines removed. Do not call tight_layout() on it.
    """
    m = MARGINS_MINIMAL_CM if minimal else MARGINS_FULL_CM
    width, height = canvas_size_cm(minimal, plot_side_cm)
    fig = new_figure_cm(width, height)
    ax = fig.add_axes((m["left"] / width, m["bottom"] / height,
                       plot_side_cm / width, plot_side_cm / height))
    hide_top_right_spines(ax)
    return fig, ax


def legend_above(ax, handles, labels, title: str = None, ncol: int = None) -> None:
    """
    Legend centred just above the axes, in the top margin: one row (or rows
    of ncol entries); if one row would be wider than the canvas, two columns.
    """
    def place(n_columns):
        return ax.legend(handles, labels, title=title, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                         ncol=n_columns, frameon=False, borderaxespad=0.1,
                         handlelength=1.2, handletextpad=0.4, columnspacing=1.0)

    legend = place(ncol or max(len(labels), 1))   # a title-only legend still needs one column
    if ncol is None and len(labels) > 2:
        fig = ax.figure
        box = legend.get_window_extent(fig.canvas.get_renderer())
        if box.x0 < 0 or box.x1 > fig.bbox.width:
            place(2)


# ----------------------------------------------------------------------
# Axis limits and ticks
# ----------------------------------------------------------------------
@lru_cache(maxsize=None)
def _feature_range(col: str) -> tuple:
    """(min, max) of a feature over the cleaned data of all three species."""
    df = load_penguins(verbose=False)
    return float(df[col].min()), float(df[col].max())


def feature_axis_limits(features) -> list:
    """
    [(low, high) per feature]: the axis limits used by every lecture figure,
    computed from the cleaned data of ALL three species (whatever the
    classes shown), padded by AXIS_MARGIN_FRACTION of the range on each side.
    """
    limits = []
    for col in features:
        low, high = _feature_range(col)
        pad = AXIS_MARGIN_FRACTION * (high - low)
        limits.append((low - pad, high + pad))
    return limits


def feature_ticks(col: str) -> list:
    """Tick positions of a feature: multiples of FEATURE_TICK_STEP inside its axis limits."""
    (low, high), step = feature_axis_limits([col])[0], FEATURE_TICK_STEP[col]
    return list(np.arange(np.ceil(low / step), np.floor(high / step) + 1) * step)


def set_feature_axes(ax, features) -> None:
    """Shared limits and ticks: features[0] on x, features[1] (if any) on y."""
    limits = feature_axis_limits(features)
    ax.set_xlim(limits[0])
    ax.set_xticks(feature_ticks(features[0]))
    if len(features) == 2:
        ax.set_ylim(limits[1])
        ax.set_yticks(feature_ticks(features[1]))


def rug_rows(top: float) -> tuple:
    """(y of the rug row of each class k = 0, 1, 2, lower y limit) below a curves' axis of height top."""
    rows = [-(k + 1) * RUG_STEP * top for k in range(RUG_MAX_ROWS)]
    return rows, -(RUG_MAX_ROWS + 1) * RUG_STEP * top


def curve_axis(ax, top: float, ticks=None) -> tuple:
    """
    Vertical axis of a p = 1 figure: from the rug band's lower limit to top,
    ticks only from 0 to top (given, or up to 4 round values). Returns the
    (rows, ylim) used.
    """
    rows, low = rug_rows(top)
    ax.set_ylim(low, top)
    if ticks is None:
        ticks = [t for t in MaxNLocator(nbins=4).tick_values(0, top) if 0 <= t <= top]
    ax.set_yticks(ticks)
    return rows, (low, top)


def grid_2d(xlim, ylim, n_grid: int):
    """Regular n_grid x n_grid mesh: (xx, yy, points of shape (n_grid**2, 2))."""
    xx, yy = np.meshgrid(np.linspace(*xlim, n_grid), np.linspace(*ylim, n_grid))
    return xx, yy, np.column_stack([xx.ravel(), yy.ravel()])


def feature_limits(df: pd.DataFrame, features, pad_fraction: float = 0.05) -> list:
    """
    [(low, high) per feature] covering the data in df only, padded by
    pad_fraction of the range. Used by L5_check_assumptions.py for its
    computation grids; the lecture figures use feature_axis_limits().
    """
    limits = []
    for col in features:
        low, high = df[col].min(), df[col].max()
        pad = pad_fraction * (high - low)
        limits.append((low - pad, high + pad))
    return limits


# ----------------------------------------------------------------------
# Regions, boundaries, points, overlays
# ----------------------------------------------------------------------
def draw_regions_1d(ax, x: np.ndarray, scores: np.ndarray, colors, ylim,
                    confidence: np.ndarray = None, show_regions: bool = True,
                    show_boundaries: bool = True, rgb: np.ndarray = None) -> list:
    """
    Shade the predicted class along the grid x over the full height ylim
    (show_regions), and draw each decision boundary as a black vertical
    line (show_boundaries). rgb: optional (len(x), 3) colours to shade
    instead of the class tints (e.g. a posterior blend); confidence is then
    ignored.

    Returns the boundaries as boundaries_1d() does, drawn or not.
    """
    K = scores.shape[1]
    predicted = np.argmax(scores, axis=1)
    if show_regions:
        if rgb is None:
            strength = region_strength(confidence, K)
            image = region_rgb(predicted[None, :], colors, np.broadcast_to(strength, predicted.shape)[None, :])
        else:
            image = rgb[None, :, :]
        ax.imshow(image, origin="lower", aspect="auto", extent=(x[0], x[-1], ylim[0], ylim[1]),
                  interpolation="bilinear", zorder=0)

    boundaries = boundaries_1d(x, scores)
    if show_boundaries:
        for position, _, _ in boundaries:
            ax.axvline(position, color=BOUNDARY_COLOR, lw=BOUNDARY_LW, zorder=2)
    return boundaries


def boundaries_1d(x: np.ndarray, scores: np.ndarray) -> list:
    """
    Decision boundaries along the grid x for (m, K) decision scores: a list
    of (position, left class index, right class index), each located by
    linear interpolation of the score difference between the two grid
    points around it.
    """
    predicted = np.argmax(scores, axis=1)
    boundaries = []
    for i in np.nonzero(predicted[:-1] != predicted[1:])[0]:
        left, right = predicted[i], predicted[i + 1]
        d0 = scores[i, left] - scores[i, right]
        d1 = scores[i + 1, left] - scores[i + 1, right]
        boundaries.append((x[i] + d0 / (d0 - d1) * (x[i + 1] - x[i]), int(left), int(right)))
    return boundaries


def scatter_2d(ax, df: pd.DataFrame, features, colors, test: bool = False,
               train_marker_kwargs: dict = None) -> None:
    """Scatter df's points coloured by class: filled (train) or hollow (test=True)."""
    for k, color in enumerate(colors):
        sub = df[df[CLASS_COL] == k]
        if test:
            ax.scatter(sub[features[0]], sub[features[1]], facecolors="none", edgecolors=color,
                       **TEST_MARKER_KWARGS)
        else:
            ax.scatter(sub[features[0]], sub[features[1]], color=color,
                       **(train_marker_kwargs or TRAIN_MARKER_KWARGS))


def draw_rug(ax, df: pd.DataFrame, feature: str, colors, rows, test: bool = False) -> None:
    """One row of points per class at heights `rows`: filled (train) or hollow (test=True)."""
    for k, color in enumerate(colors):
        values = df.loc[df[CLASS_COL] == k, feature]
        y = np.full(len(values), rows[k])
        if test:
            ax.scatter(values, y, s=RUG_MARKER_SIZE, facecolors="none", edgecolors=color,
                       linewidths=0.8, zorder=4, clip_on=False)
        else:
            ax.scatter(values, y, s=RUG_MARKER_SIZE, color=color, edgecolors="white",
                       linewidths=0.4, zorder=3, clip_on=False)


def draw_means_and_ellipses(ax, means: np.ndarray, covariances: np.ndarray, colors) -> None:
    """
    Class means (X markers) and the ellipses at 1 and 2 standard deviations
    of each class's Gaussian (Mahalanobis distance 1 and 2): the same shape
    for every class with a shared covariance (LDA), one shape per class
    (QDA), axis-aligned for a diagonal covariance (naive Bayes).
    """
    for mean, covariance, color in zip(means, covariances, colors):
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        angle = np.degrees(np.arctan2(eigenvectors[1, 1], eigenvectors[0, 1]))   # largest axis
        for level in ELLIPSE_LEVELS_SD:
            ax.add_patch(Ellipse(mean, 2 * level * np.sqrt(eigenvalues[1]),
                                 2 * level * np.sqrt(eigenvalues[0]), angle=angle,
                                 edgecolor=color, **ELLIPSE_KWARGS))
        ax.scatter([mean[0]], [mean[1]], color=color, **MEAN_MARKER_KWARGS)


# ----------------------------------------------------------------------
# Map colouring (map_mode) and marked points, shared by the L5 scripts
# ----------------------------------------------------------------------
def check_map_mode(map_mode: str, blend_strength: float) -> None:
    """Raise an error for an unknown map_mode or a blend_strength outside [0, 1]."""
    if map_mode not in MAP_MODES:
        raise ValueError(f"map_mode must be one of {MAP_MODES}, got {map_mode!r}.")
    if not 0.0 <= blend_strength <= 1.0:
        raise ValueError(f"blend_strength must be between 0 and 1, got {blend_strength}.")


def map_mode_suffix(map_mode: str, blend_strength: float) -> list:
    """Output-name parts for a map mode: [] for "regions", ["confidence"] or ["blend-s<strength>"]."""
    if map_mode == "confidence":
        return ["confidence"]
    if map_mode == "posterior_blend":
        return [f"blend-s{blend_strength:g}"]
    return []


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """sRGB values in [0, 1] to linear light (the IEC 61966-2-1 transfer curve)."""
    rgb = np.asarray(rgb, dtype=float)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear light in [0, 1] back to sRGB values (inverse of srgb_to_linear())."""
    linear = np.clip(linear, 0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def posterior_blend_rgb(posteriors: np.ndarray, colors, strength: float) -> np.ndarray:
    """
    (m, 3) sRGB colours of the posterior blend at m points: the class
    colours averaged with weights P(k | x) in linear light (so a 50/50 mix
    of two colours has their mean light intensity, not the darker mean of
    their sRGB values), converted back to sRGB, then mixed with white at
    `strength` as the flat region tints are (region_rgb()). Where one
    class is certain the result is that class's region tint at `strength`.
    """
    palette_linear = srgb_to_linear([to_rgb(c) for c in colors])     # (K, 3)
    blended = linear_to_srgb(posteriors @ palette_linear)              # (m, 3)
    return 1.0 - strength * (1.0 - blended)


def map_colouring(map_mode: str, posteriors: np.ndarray, colors, blend_strength: float) -> tuple:
    """
    (confidence, rgb) to pass to draw_regions_2d() / draw_regions_1d(),
    from the (m, K) posteriors P(k | x) at the grid points:
        "regions"          (None, None): flat class tints;
        "confidence"       (largest posterior, None);
        "posterior_blend"  (None, posterior_blend_rgb() at blend_strength).
    """
    if map_mode == "regions":
        return None, None
    if map_mode == "confidence":
        return posteriors.max(axis=1), None
    return None, posterior_blend_rgb(posteriors, colors, blend_strength)


def check_config(cfg) -> list:
    """
    Validate cfg.map_mode, cfg.blend_strength and cfg.marked_points; return
    the marked points as a list of tuples of len(cfg.features) floats.
    (Moved here from the explorer and idealised scripts, identical copies.)
    """
    check_map_mode(cfg.map_mode, cfg.blend_strength)
    return check_marked_points(cfg.marked_points, cfg.features)


def check_marked_points(marked_points, features) -> list:
    """
    The marked points as a list of tuples of len(features) floats: each
    entry is (x,) or x at p = 1, (x_1, x_2) at p = 2, in the feature units.
    """
    points = []
    for point in marked_points:
        coords = tuple(float(c) for c in np.atleast_1d(point))
        if len(coords) != len(features):
            raise ValueError(f"marked point {point!r} has {len(coords)} coordinate(s), "
                             f"expected {len(features)} (one per feature).")
        points.append(coords)
    return points


def marked_points_suffix(points) -> list:
    """Output-name part for marked points, e.g. ["marked-39x19-43x17.5"]; [] if none."""
    if not points:
        return []
    return ["marked-" + "-".join("x".join(f"{c:g}" for c in point) for point in points)]


def draw_marked_points(ax, points) -> None:
    """
    One small white disc with a black outline per point, above everything
    else, no text: at (x_1, x_2) at p = 2, on the zero line (y = 0) at p = 1.
    """
    for point in points:
        x, y = (point[0], 0.0) if len(point) == 1 else point
        ax.scatter([x], [y], **MARKED_POINT_KWARGS)


def density_unit(features) -> str:
    """Unit of a density over the features, e.g. 1/mm, 1/mm^2, 1/(mm g)."""
    units = [FEATURE_NAMES[col][1] for col in features]
    if len(units) == 1:
        return f"1/{units[0]}"
    return f"1/{units[0]}^2" if units[0] == units[1] else f"1/({units[0]} {units[1]})"


def marked_point_lines(points, classes, features, posteriors: np.ndarray, predicted,
                       source: str, weighted: np.ndarray = None) -> list:
    """
    Report lines for the marked points: for each, P(k | x) and, when the
    model has class densities (weighted, the (m, K) pi_k f_k(x) at the
    points), pi_k f_k(x) and their sum, the marginal density of the model at
    x: the numbers of a stacked bar. source names the model the values come
    from; predicted holds the predicted class index of each point.
    """
    if not points:
        return []
    width = max(len(name) for name in classes)
    lines = ["  --- marked points ---", f"  values of {source};"]
    if weighted is None:
        lines.append("  P(k | x) only: this model gives the posterior directly, it has no class "
                     "densities pi_k f_k(x)")
    else:
        lines.append(f"  pi_k f_k(x) and the marginal density sum_k pi_k f_k(x) in {density_unit(features)}; "
                     "P(k | x) = pi_k f_k(x) / sum_j pi_j f_j(x)")
    limits = feature_axis_limits(features)
    symbols = feature_symbols(len(features))
    for i, point in enumerate(points):
        outside = any(not low <= c <= high for c, (low, high) in zip(point, limits))
        lines.append(f"  point {i + 1}: " + ", ".join(f"{s} = {c:g}" for s, c in zip(symbols, point))
                     + f"  (predicted: {classes[int(predicted[i])]})"
                     + ("  [outside the plotted range]" if outside else ""))
        for k, name in enumerate(classes):
            line = f"    {name:<{width}}  P(k | x) = {posteriors[i, k]:.4f}"
            if weighted is not None:
                line += f"   pi_k f_k(x) = {weighted[i, k]:.6g}"
            lines.append(line)
        line = f"    {'sum':<{width}}  P(k | x) = {posteriors[i].sum():.4f}"
        if weighted is not None:
            line += f"   sum_k pi_k f_k(x) = {weighted[i].sum():.6g}  (marginal density)"
        lines.append(line)
    return lines
