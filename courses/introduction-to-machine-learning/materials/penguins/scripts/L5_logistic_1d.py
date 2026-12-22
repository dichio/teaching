"""
Lecture 5, slides 20-22 and 25-26: Adelie vs. Chinstrap on bill length
alone, as a 0/1 target, with the fitted logistic curve (in the style of
ISL Fig. 4.2).

Slide figures (the default FIGURE_SET makes exactly these; minimal;
results/, PDF, with a report each):
    L5_logistic1d_Adelie-Chinstrap_bl_nosigmoid_minimal   L5 slides 20-22: the
        penguins as 0/1 rows (the slides draw a hypothetical curve and a line
        over it)
    L5_logistic1d_Adelie-Chinstrap_bl_minimal             L5 slides 25-26: + the
        fitted logistic curve (no threshold)
Run: python materials/penguins/scripts/L5_logistic_1d.py (from any working
directory); edit CONFIG / FIGURE_SET for other figures.

The data: all Adelie (151) and Chinstrap (68) penguins of the cleaned
snapshot (penguins/src/data.py), with their real proportions (no
undersampling). Binary coding: Adelie = 0, Chinstrap = 1 (the class index
of select_classes(): class k is CLASSES[k]), so Chinstrap is the
"positive" class whose probability the logistic model gives.

Figure: the penguins on two horizontal rows, Adelie at height 0 and
Chinstrap at height 1, so the data and the fitted probability share one
vertical axis. Each point is moved up or down by a small random amount
(the "jitter", seeded) so that overlapping points stay visible; the
horizontal position is the real bill length, never moved. Thin dotted
lines at 0 and 1 mark the two class levels, behind the points. On the
same axes, each optional (Config):
    show_sigmoid      the fitted logistic curve
                      P(Chinstrap | x) = 1 / (1 + exp(-(beta_0 + beta_1 x)))
                      over the whole x range (dark grey);
    show_threshold    a thin dashed line at probability 0.5 and the
                      decision boundary x* = -beta_0 / beta_1, where the
                      curve crosses 0.5, as a black vertical line (as in
                      the other L5 figures);
    show_linear_fit   the least-squares straight line fitted to the same
                      0/1 target (dash-dot), the bridge from Lecture 4:
                      it leaves [0, 1], so it cannot be a probability;
    show_test         with train_fraction < 1, the test penguins (hollow);
    minimal           no axis labels, no legend, no text: only the spines
                      and the tick marks with their numbers.
The x axis has the limits and ticks of every L5 bill-length figure
(feature_axis_limits(), feature_ticks() in src/plotting.py); the y axis
has ticks 0, 0.5 and 1 (optionally the class names at 0 and 1) and fixed
limits, so all versions of the figure overlay exactly.

Model: penguins.src.models.fit_classifier("logistic", ...), unpenalised
maximum likelihood, coefficients in mm units; fitted on all the data by
default (train_fraction = 1.0), otherwise on a stratified training split
(split_train_test(), seeded by random_seed). The least-squares line is
np.polyfit on the same training points.

Layout: the full figure has the size given in the Config (fig_width_cm x
fig_height_cm), with fixed margins in cm (MARGINS_FULL_CM: room for the
class names and the y label on the left, the x label below). The plot
area is what is left, the same in every full figure; the minimal figure
has that same plot area with tighter margins (MARGINS_MINIMAL_CM, tick
numbers only), as in the other L5 scripts. No tight_layout:
src/plotting.save_pdf() warns if anything reaches beyond the canvas.

Output: out_dir/<stem>.pdf (PDF only, byte-stable) and out_dir/<stem>.txt
(the report: settings, class counts and shares, fitted beta_0 and beta_1,
the boundary x*, the odds ratio per mm exp(beta_1), the error rates and the
always-Adelie baseline, the least-squares line if drawn, fit warnings).
The stem is built from the settings (build_stem()), e.g.
L5_logistic1d_Adelie-Chinstrap_bl_threshold_linear_minimal.

Notation: the symbol for the class label (Y, G, t, ...) is not fixed in
docs/notations.md, so the figure says "probability of Chinstrap" in words;
x is the feature as in docs/notations.md. beta_0, beta_1 and P(. | x)
appear only in this docstring and in the report.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

# Make materials/ importable (for common/ and penguins/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import apply_style, save_pdf  # noqa: E402
from common.plot_style import new_canvas as new_margins_canvas  # noqa: E402  (the script has its own new_canvas)
from penguins.src.data import (  # noqa: E402
    CLASS_COL, RESULTS_DIR, load_penguins, select_classes, split_train_test,
)
from penguins.src.models import error_rate, fit_classifier, format_confusion_matrix  # noqa: E402
from penguins.src.plotting import (  # noqa: E402
    BOUNDARY_COLOR, BOUNDARY_LW, POSTERIOR_TICKS, class_colors, feature_axis_limits, feature_label, feature_ticks,
)


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    train_fraction: float = 1.0       # in (0, 1]; 1.0 = fit on all the data, no test set
    random_seed: int = 24092026       # drives the jitter and the train/test split
    # Optional elements (True = drawn).
    show_sigmoid: bool = True         # the fitted logistic curve P(Chinstrap | x)
    show_threshold: bool = True      # dashed line at 0.5 and black line at the boundary x*
    show_linear_fit: bool = False     # least-squares line on the 0/1 target (leaves [0, 1])
    show_test: bool = True            # test penguins, hollow (only with train_fraction < 1)
    class_names_on_yaxis: bool = False    # "Adelie" / "Chinstrap" instead of 0 / 1 on the y axis
    minimal: bool = True             # no axis labels, no legend, no text (ticks and numbers stay)
    # Points: vertical jitter (uniform in [-a, a], in units of the y axis),
    # marker area (pt^2) and opacity.
    jitter_amplitude: float = 0.0
    marker_size: float = 100.0
    marker_alpha: float = 0.75
    # Size of the full figure in cm (wide and short); the minimal one keeps the same plot area.
    fig_width_cm: float = 20.0
    fig_height_cm: float = 10.0
    n_grid: int = 1000                # points of the x grid for the curves
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The figures made by main(): each entry overrides CONFIG for one figure.
# Default: exactly the slide figures (see the docstring).
FIGURE_SET = [
    dict(show_sigmoid=False, show_threshold=False),   # L5 s20-22
    dict(show_threshold=False),                       # L5 s25-26
]

# The two classes (class k = CLASSES[k], so Adelie = 0, Chinstrap = 1) and the feature.
CLASSES = ["Adelie", "Chinstrap"]
FEATURE = "bill_length_mm"
FEATURE_CODE = "bl"                   # as in the other L5 output names

# ----------------------------------------------------------------------
# The 0/1 rows figure (p = 1, K = 2)
# ----------------------------------------------------------------------
# A wide, short canvas of a size given
# by the script (fig_width_cm x fig_height_cm), with the plot area at fixed
# margins in cm: full figures use ROWS_MARGINS_FULL_CM (the class names, the
# widest case "Chinstrap" plus the two-line y label reaching 4.0 cm, on the
# left; tick numbers and x label below; half a tick number on the right and
# at the top); minimal figures keep the same plot area with
# ROWS_MARGINS_MINIMAL_CM (tick numbers only, plus a small pad).
ROWS_MARGINS_FULL_CM = {"left": 4.2, "right": 0.5, "bottom": 1.6, "top": 0.4}
ROWS_MARGINS_MINIMAL_CM = {"left": 1.2, "right": 0.5, "bottom": 0.9, "top": 0.4}
# Vertical axis: fixed limits, wide enough for jittered rows at 0 and 1 and
# for a least-squares line to be seen leaving [0, 1]; the label in words
# (the class-label symbol is not fixed in docs/notations.md).
ROWS_Y_LIMITS = (-0.25, 1.25)
ROWS_Y_LABEL = "probability\nof Chinstrap"
# Lines: neutral dark colours, not the species colours. Class levels 0 and 1
# are thin dotted lines below the points (zorder 2 and 3).
ROWS_SIGMOID_KWARGS = dict(color="0.15", lw=2.5, zorder=4)
ROWS_THRESHOLD_KWARGS = dict(color="0.5", lw=0.8, ls="--", zorder=1)
ROWS_LEVEL_KWARGS = dict(color="0.5", lw=0.8, ls=":", zorder=1)
ROWS_TEST_EDGE_LW = 1.0
# Legends, in axes coordinates, in the two areas that stay empty in every
# version of L5_logistic_1d.py (checked on renders of all its options):
#   classes (the points): left, between the logistic curve (near 0 there)
#     and the Chinstrap row, centred at height 0.75 of the y axis;
#   lines (curves, boundary, test points): lower right, below the
#     Chinstrap row and right of the last Adelie point (46 mm), where the
#     curves are near 1 or above; short labels keep it right of about 49 mm.
ROWS_CLASS_LEGEND_ANCHOR = (0.0, (0.75 - ROWS_Y_LIMITS[0]) / (ROWS_Y_LIMITS[1] - ROWS_Y_LIMITS[0]))
ROWS_LEGEND_KWARGS = dict(frameon=False, borderaxespad=0.2, handlelength=1.6, handletextpad=0.5,
                          labelspacing=0.3)


def rows_plot_area_cm(fig_width_cm: float, fig_height_cm: float) -> tuple:
    """(width, height) of the plot area: the full figure minus the full margins."""
    m = ROWS_MARGINS_FULL_CM
    return fig_width_cm - m["left"] - m["right"], fig_height_cm - m["bottom"] - m["top"]


def rows_canvas_cm(fig_width_cm: float, fig_height_cm: float, minimal: bool) -> tuple:
    """(width, height) of the canvas: the full size, or the plot area plus the minimal margins."""
    if not minimal:
        return fig_width_cm, fig_height_cm
    (w, h), m = rows_plot_area_cm(fig_width_cm, fig_height_cm), ROWS_MARGINS_MINIMAL_CM
    return w + m["left"] + m["right"], h + m["bottom"] + m["top"]


def new_rows_canvas(fig_width_cm: float, fig_height_cm: float, minimal: bool):
    """(fig, ax): the canvas of the mode with the plot area at the fixed margins of the mode."""
    return new_margins_canvas(fig_width_cm, fig_height_cm, ROWS_MARGINS_FULL_CM,
                              ROWS_MARGINS_MINIMAL_CM if minimal else None)


def draw_rows(ax, df: pd.DataFrame, feature: str, colors, marker_size: float, marker_alpha: float,
              test: bool = False) -> None:
    """
    The penguins of df at height (class index + df["jitter"]): filled with
    thin white edges for training points, hollow for test points.
    """
    for k, color in enumerate(colors):
        sub = df[df[CLASS_COL] == k]
        values = sub[feature].to_numpy()
        height = k + sub["jitter"].to_numpy()
        if test:
            ax.scatter(values, height, s=marker_size, facecolors="none", edgecolors=color,
                       linewidths=ROWS_TEST_EDGE_LW, alpha=marker_alpha, zorder=3)
        else:
            ax.scatter(values, height, s=marker_size, color=color, edgecolors="white",
                       linewidths=0.4, alpha=marker_alpha, zorder=2)


# The names used by the rest of the script for the rows layout and styles above.
MARGINS_FULL_CM = ROWS_MARGINS_FULL_CM
MARGINS_MINIMAL_CM = ROWS_MARGINS_MINIMAL_CM
Y_LIMITS = ROWS_Y_LIMITS
Y_LABEL = ROWS_Y_LABEL
SIGMOID_KWARGS = ROWS_SIGMOID_KWARGS
LINEAR_FIT_KWARGS = dict(color="0.4", lw=2.0, ls="-.", zorder=4)
THRESHOLD_KWARGS = ROWS_THRESHOLD_KWARGS
LEVEL_KWARGS = ROWS_LEVEL_KWARGS
CLASS_LEGEND_ANCHOR = ROWS_CLASS_LEGEND_ANCHOR
LEGEND_KWARGS = ROWS_LEGEND_KWARGS


# ----------------------------------------------------------------------
# Settings -> output name, layout
# ----------------------------------------------------------------------
def build_stem(cfg: Config) -> str:
    """
    Output name from the settings, e.g.
    L5_logistic1d_Adelie-Chinstrap_bl_threshold_linear_minimal:
    "_train<f>-seed<s>" with a test split, "_test" if the test points are
    drawn, "_nosigmoid", "_threshold", "_linear", "_classnames" (not in the
    minimal version, where it has no effect), "_jitter<a>-seed<s>" when the
    jitter amplitude or the seed differ from the defaults with no split
    (with a split the seed is already in the name), "_minimal".
    """
    defaults = Config()
    parts = ["L5_logistic1d", "-".join(CLASSES), FEATURE_CODE]
    has_split = cfg.train_fraction < 1.0
    if has_split:
        parts.append(f"train{cfg.train_fraction:g}-seed{cfg.random_seed}")
        if cfg.show_test:
            parts.append("test")
    if not cfg.show_sigmoid:
        parts.append("nosigmoid")
    if cfg.show_threshold:
        parts.append("threshold")
    if cfg.show_linear_fit:
        parts.append("linear")
    if cfg.class_names_on_yaxis and not cfg.minimal:
        parts.append("classnames")
    if (cfg.jitter_amplitude != defaults.jitter_amplitude
            or (not has_split and cfg.random_seed != defaults.random_seed)):
        parts.append(f"jitter{cfg.jitter_amplitude:g}" + ("" if has_split else f"-seed{cfg.random_seed}"))
    if cfg.minimal:
        parts.append("minimal")
    return "_".join(parts)


def plot_area_cm(cfg: Config) -> tuple:
    """(width, height) of the plot area: the full figure minus the full margins."""
    return rows_plot_area_cm(cfg.fig_width_cm, cfg.fig_height_cm)


def canvas_cm(cfg: Config) -> tuple:
    """(width, height) of the canvas: the Config size, or the plot area plus the minimal margins."""
    return rows_canvas_cm(cfg.fig_width_cm, cfg.fig_height_cm, cfg.minimal)


def new_canvas(cfg: Config):
    """(fig, ax): the canvas of the mode with the plot area at the fixed margins of the mode."""
    return new_rows_canvas(cfg.fig_width_cm, cfg.fig_height_cm, cfg.minimal)


# ----------------------------------------------------------------------
# Fits
# ----------------------------------------------------------------------
def least_squares_line(bill_length: np.ndarray, target: np.ndarray) -> tuple:
    """(intercept, slope) of the least-squares line target ~ intercept + slope * bill_length."""
    slope, intercept = np.polyfit(bill_length, target, deg=1)
    return float(intercept), float(slope)


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
def draw_points(ax, df, cfg: Config, colors, test: bool = False) -> None:
    """
    The penguins of df at height (class index + jitter): filled with thin
    white edges for training points, hollow for test points.
    """
    draw_rows(ax, df, FEATURE, colors, cfg.marker_size, cfg.marker_alpha, test=test)


def plot_figure(ax, data_df, train_df, test_df, fitted, linear, cfg: Config, colors) -> None:
    """All elements of the figure on one axis: points, curves, threshold, axes, legend."""
    x_limits = feature_axis_limits([FEATURE])[0]
    x_grid = np.linspace(*x_limits, cfg.n_grid)
    class_handles, class_labels = [], []
    handles, labels = [], []            # the lines legend

    # Class levels 0 and 1, behind the points.
    for level in (0, 1):
        ax.axhline(level, **LEVEL_KWARGS)

    # Points: class counts of all the data in the legend.
    draw_points(ax, train_df, cfg, colors)
    show_test = cfg.show_test and test_df is not None
    if show_test:
        draw_points(ax, test_df, cfg, colors, test=True)
    for k, (name, color) in enumerate(zip(CLASSES, colors)):
        class_handles.append(Line2D([], [], marker="o", ls="", color=color,
                                    markeredgecolor="white", markersize=7))
        class_labels.append(f"{name} ({int((data_df[CLASS_COL] == k).sum())})")
    if show_test:
        handles.append(Line2D([], [], marker="o", ls="", markerfacecolor="none",
                              markeredgecolor="0.3", markersize=7))
        labels.append("test penguins")

    if cfg.show_sigmoid:
        ax.plot(x_grid, fitted.predict_proba(x_grid[:, None])[:, 1], **SIGMOID_KWARGS)
        handles.append(Line2D([], [], **SIGMOID_KWARGS))
        labels.append("logistic")
    if cfg.show_linear_fit:
        intercept, slope = linear
        ax.plot(x_grid, intercept + slope * x_grid, **LINEAR_FIT_KWARGS)
        handles.append(Line2D([], [], **LINEAR_FIT_KWARGS))
        labels.append("least squares")
    if cfg.show_threshold:
        ax.axhline(0.5, **THRESHOLD_KWARGS)
        x_star = decision_boundary(fitted)
        ax.axvline(x_star, color=BOUNDARY_COLOR, lw=BOUNDARY_LW, zorder=5)
        handles.append(Line2D([], [], color=BOUNDARY_COLOR, lw=BOUNDARY_LW))
        labels.append("boundary")

    # Axes: shared x limits and ticks; fixed y limits, ticks 0, 0.5, 1.
    ax.set_xlim(x_limits)
    ax.set_xticks(feature_ticks(FEATURE))
    ax.set_ylim(Y_LIMITS)
    ax.set_yticks(POSTERIOR_TICKS)
    if cfg.minimal:
        return
    if cfg.class_names_on_yaxis:
        ax.set_yticklabels([CLASSES[0], "0.5", CLASSES[1]])
    ax.set_xlabel(feature_label(FEATURE, "x"))
    ax.set_ylabel(Y_LABEL)
    # Two legends, in the empty areas (see CLASS_LEGEND_ANCHOR); a second
    # ax.legend() call replaces the first, so the first is re-added.
    class_legend = ax.legend(class_handles, class_labels, loc="center left",
                             bbox_to_anchor=CLASS_LEGEND_ANCHOR, **LEGEND_KWARGS)
    if handles:
        ax.add_artist(class_legend)
        # Opaque white background, no frame: the dotted line at 0 runs
        # through this corner and would otherwise cross the labels.
        lines_legend = ax.legend(handles, labels, loc="lower right", **LEGEND_KWARGS)
        lines_legend.set_frame_on(True)
        lines_legend.get_frame().set(facecolor="white", edgecolor="none", alpha=1.0)


def decision_boundary(fitted) -> float:
    """x* = -beta_0 / beta_1, where the fitted P(Chinstrap | x) is 0.5."""
    return float(-fitted.intercepts[0] / fitted.weights[0, 0])


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def format_report(cfg: Config, data_df, train_df, test_df, fitted, linear, canvas_warnings) -> str:
    """Settings, class counts, fitted coefficients, boundary, errors, least-squares line, warnings."""
    n = len(data_df)
    (canvas_w, canvas_h), (plot_w, plot_h) = canvas_cm(cfg), plot_area_cm(cfg)
    lines = [
        "=== L5 logistic regression on one feature: Adelie vs. Chinstrap ===",
        "  classes        : Adelie (coded 0), Chinstrap (coded 1, the positive class)",
        f"  feature        : x = {FEATURE}",
        f"  train_fraction : {cfg.train_fraction:g}",
        f"  random_seed    : {cfg.random_seed} (jitter"
        + (" and train/test split)" if cfg.train_fraction < 1.0 else "; no split)"),
        f"  n train / test : {len(train_df)} / {0 if test_df is None else len(test_df)}",
        f"  drawn          : points (jitter +-{cfg.jitter_amplitude:g}, marker {cfg.marker_size:g} pt^2, "
        f"alpha {cfg.marker_alpha:g})"
        + (", test points (hollow)" if cfg.show_test and test_df is not None else "")
        + (", logistic curve" if cfg.show_sigmoid else "")
        + (", 0.5 line and boundary" if cfg.show_threshold else "")
        + (", least-squares line" if cfg.show_linear_fit else ""),
        "  y tick labels  : " + ("class names" if cfg.class_names_on_yaxis and not cfg.minimal
                                 else "numbers"
                                 + (" (class_names_on_yaxis has no effect in the minimal version)"
                                    if cfg.class_names_on_yaxis and cfg.minimal else "")),
        f"  minimal        : {'on (no axis labels, no legend)' if cfg.minimal else 'off'}",
        f"  figure         : PDF, {canvas_w:g} x {canvas_h:g} cm canvas, "
        f"plot area {plot_w:g} x {plot_h:g} cm",
        "  note           : the vertical jitter is for display only; the fits use the 0/1 target.",
        "  --- counts and shares (all the data; empirical priors) ---",
    ]
    for k, name in enumerate(CLASSES):
        count = int((data_df[CLASS_COL] == k).sum())
        lines.append(f"    {name:<10}: {count:>4}  ({count / n:.4f})")

    b0, b1 = float(fitted.intercepts[0]), float(fitted.weights[0, 0])
    separable = fitted.separable[CLASSES[1]]
    lines += [
        "  --- logistic regression (unpenalised maximum likelihood, training data) ---",
        "  log-odds of Chinstrap = beta_0 + beta_1 x, x in mm:",
        f"    beta_0 = {b0:.5g}",
        f"    beta_1 = {b1:.5g} per mm",
        f"  boundary x* = -beta_0 / beta_1 = {decision_boundary(fitted):.3f} mm "
        "(P(Chinstrap | x) = 0.5; Chinstrap predicted above it)",
        f"  odds ratio per mm exp(beta_1) = {np.exp(b1):.4f} (the odds of Chinstrap are multiplied "
        "by this for every extra mm of bill length)",
        f"  Chinstrap linearly separable from Adelie (training data): {'yes' if separable else 'no'}",
    ]
    if separable:
        lines.append("  -> complete separation: the maximum-likelihood coefficients do not exist; "
                     "the values above are where the optimizer stopped.")
    lines.append("  fit warnings: " + ("; ".join(fitted.fit_warnings) if fitted.fit_warnings else "none"))

    # Errors of the 0.5 rule, and the baseline that always predicts the
    # majority class of the training data (Adelie).
    majority = int(np.argmax(np.bincount(train_df[CLASS_COL], minlength=len(CLASSES))))
    lines.append("  --- errors (rule: Chinstrap if P(Chinstrap | x) >= 0.5) ---")
    for name, part in [("train", train_df), ("test", test_df)]:
        if part is None:
            lines.append(f"  {name}: no test set (train_fraction = 1.0)")
            continue
        true = part[CLASS_COL].to_numpy()
        predicted = fitted.predict(part[[FEATURE]].to_numpy(dtype=float))
        lines.append(f"  {name} (n = {len(part)}): error rate {error_rate(true, predicted):.4f}"
                     f"   [baseline, always {CLASSES[majority]}: "
                     f"{error_rate(true, np.full(len(true), majority)):.4f}]")
        lines += format_confusion_matrix(CLASSES, true, predicted)

    if cfg.show_linear_fit:
        intercept, slope = linear
        lines += [
            "  --- least-squares line on the 0/1 target (training data, np.polyfit) ---",
            f"    intercept = {intercept:.5g}, slope = {slope:.5g} per mm",
            f"    crosses 0.5 at x = {(0.5 - intercept) / slope:.3f} mm",
            f"    below 0 for x < {-intercept / slope:.3f} mm, above 1 for x > "
            f"{(1 - intercept) / slope:.3f} mm (not a probability there)",
        ]
    lines.append("  figure warnings: " + ("; ".join(canvas_warnings) if canvas_warnings else "none"))
    return "\n".join(lines)


def make_figure(cfg: Config) -> None:
    """One figure and its report, for the settings in cfg."""
    if cfg.jitter_amplitude < 0 or cfg.jitter_amplitude >= 0.5:
        raise ValueError(f"jitter_amplitude must be in [0, 0.5), got {cfg.jitter_amplitude}.")
    data_df = select_classes(load_penguins(), CLASSES)

    # Jitter: one value per penguin, drawn once for all the data (in data
    # order) before the split, so a penguin sits at the same height in every
    # version of the figure.
    rng = np.random.default_rng(cfg.random_seed)
    data_df["jitter"] = rng.uniform(-cfg.jitter_amplitude, cfg.jitter_amplitude, size=len(data_df))
    train_df, test_df = split_train_test(data_df, cfg.train_fraction, cfg.random_seed)

    fitted = fit_classifier("logistic", train_df, CLASSES, [FEATURE])
    linear = least_squares_line(train_df[FEATURE].to_numpy(dtype=float),
                                train_df[CLASS_COL].to_numpy(dtype=float))

    stem = build_stem(cfg)
    fig, ax = new_canvas(cfg)
    plot_figure(ax, data_df, train_df, test_df, fitted, linear, cfg, class_colors(CLASSES))
    # save_pdf() warns if anything reaches beyond the canvas: keep the
    # warning for the report too.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_pdf(fig, cfg.out_dir, stem)
    canvas_warnings = [str(w.message) for w in caught]
    for message in canvas_warnings:
        warnings.warn(message, RuntimeWarning)

    report = format_report(cfg, data_df, train_df, test_df, fitted, linear, canvas_warnings)
    log = Report()
    log(report)
    log.write(cfg.out_dir / f"{stem}.txt")


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """One figure per FIGURE_SET entry (CONFIG with the entry's fields overridden)."""
    apply_style()
    for overrides in figure_set:
        make_figure(replace(cfg, **overrides))
    plt.show()


if __name__ == "__main__":
    main()
