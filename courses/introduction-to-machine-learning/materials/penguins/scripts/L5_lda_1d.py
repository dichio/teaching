"""
Lecture 5, slides 37-38 (and Lecture 6, slides 8 and 12-14): Adelie vs.
Chinstrap on bill length alone with linear discriminant analysis (LDA),
the generative counterpart of L5_logistic_1d.py.

Slide figures (the default FIGURE_SET makes exactly these, a build of
three layers on the same canvas; minimal; results/, PDF, with a report
each):
    L5_lda1d_Adelie-Chinstrap_bl_nofitted_noposterior_noboundary_minimal
        L5 slides 37-38, L6 slides 8 and 12: the class histograms and the
        data rows
    L5_lda1d_Adelie-Chinstrap_bl_noposterior_noboundary_minimal
        L6 slide 13: + the fitted LDA class densities
    L5_lda1d_Adelie-Chinstrap_bl_noboundary_minimal
        L6 slide 14: + the posterior P(Chinstrap | x)
Every layer switched off its default adds "_no<element>" to the name.
Run: python materials/penguins/scripts/L5_lda_1d.py (from any working
directory); edit CONFIG / FIGURE_SET for other figures.

The data: all Adelie (151) and Chinstrap (68) penguins of the cleaned
snapshot (penguins/src/data.py), with their real proportions. Binary
coding as in L5_logistic_1d.py: Adelie = 0, Chinstrap = 1 (class k is
CLASSES[k]), p = 1 feature, K = 2 classes.

Figure: two stacked panels sharing the x axis (the limits and ticks of
every L5 bill-length figure, feature_axis_limits() and feature_ticks() in
src/plotting.py).
    Bottom, the data: the penguins on two rows, Adelie at height 0 and
    Chinstrap at height row_separation (the points of L5_logistic_1d.py:
    the same seeded vertical jitter, thin white edges, marker_alpha, test
    points hollow, dotted level lines behind), on rows closer together
    than there. The y limits are the rows plus ROW_PAD on each side; the
    tick labels are 0 and 1, or the class names (class_names_on_yaxis).
    Top, the distributions (y axis: density in 1/mm). Each element is
    a Config toggle:
    show_empirical        the empirical class distributions: a
                          density-normalised histogram per class (the same
                          bin edges for both, bin_width_mm, class colour
                          with alpha), a Gaussian KDE (scipy, Scott's rule
                          or kde_bandwidth), or both (empirical_style);
    show_fitted           the LDA class densities N(mean_k, sigma^2), one
                          pooled variance, solid, class colour;
    show_separate_variances  the Gaussians with one variance per class (the
                          QDA fit), thin dotted: how good is the
                          shared-variance assumption?
    show_total_density    sum_k pi_k f_k(x), the marginal density of the
                          LDA model, dark grey;
    show_means            the class means (X markers): on their row in the
                          data panel, at the top of the fitted curve above;
    show_sd_band          mean +- 1 sd (the shared sd) as a horizontal bar
                          at the height of the curve's inflection points;
    show_posterior        the LDA posterior P(Chinstrap | x) on a right axis
                          (0 to 1), grey;
    show_regions          the predicted class along x, shaded in both
                          panels; map_mode "regions" (flat tints),
                          "confidence" or "posterior_blend" (with
                          blend_strength), the shared map_colouring();
    show_boundary         the LDA decision boundary x* (where the two
                          pi_k f_k(x) are equal), a black vertical line
                          through both panels;
    show_equal_prior_boundary  the boundary of the same rule with equal
                          priors, dashed brown: the midpoint of the two
                          means (shared variance); show_midpoint adds a
                          brown diamond there between the two rows;
    show_logistic_comparison  the logistic-regression boundary (thin grey
                          line) and, with show_posterior, its posterior
                          (dashed grey): a teaser for the LDA vs. logistic
                          comparison;
    marked_points         white discs on the zero line of the density panel
                          (the shared code of the explorer); the report
                          gives P(k | x), pi_k f_k(x) and their sum;
    show_test             with train_fraction < 1, the test penguins
                          (hollow, data panel); the fits and the empirical
                          distributions use the training penguins only;
    minimal               no labels, no legend, no text: the spines and the
                          tick marks with their numbers only.
weighting applies to the histogram, the KDE and the fitted curves together,
so they stay comparable: "class_conditional" draws f_k(x) (each integrates
to 1), "prior_weighted" draws pi_k f_k(x) (with empirical priors the
histogram height is then count_k / (n bin width)). The total density is
sum_k pi_k f_k(x) in both. The density axis has a fixed top, computed once
per weighting from every element whatever the toggles (largest value of
the histograms, KDEs, LDA and QDA curves and the total density, over both
prior options, plus 5%), so all versions with the same weighting, split,
bin width and KDE bandwidth overlay exactly; the report states it.

Model: penguins.src.models.fit_classifier("lda", ...): pooled variance
normalised by 1/(n - K), priors "empirical" (class shares of the training
data) or "equal"; the log-odds coefficients from models.lda_log_odds().
The per-class Gaussians are fit_classifier("qda", ...) (1/(n_k - 1)), and
the comparison is fit_classifier("logistic", ...). Fitted on all the data
by default (train_fraction = 1.0), otherwise on the stratified training
split of split_train_test(), seeded by random_seed.

Layout: the plot areas have the same width and left margin as in
L5_logistic_1d.py (15.3 cm at 4.2 cm: there, fig_width_cm 20 minus margins
4.2 and 0.5), so the two figures overlay on the slide. The right margin is
wider here, for the posterior axis, and is kept in every version. The full
canvas is fig_width_cm wide and its height is the panels, the gap and the
fixed margins in cm (MARGINS_FULL_CM; the top margin holds the legend of
the lines). The minimal figure has the same plot areas on a tighter canvas
(MARGINS_MINIMAL_CM). No tight_layout: src/plotting.save_pdf() warns if
anything reaches beyond the canvas, and the warning goes into the report.

Output: out_dir/<stem>.pdf (PDF only, byte-stable) and out_dir/<stem>.txt
(the report: settings and drawn elements, class counts and shares, fitted
priors, means, pooled variance and sd, beta_0 and beta_1, the boundary x*,
the midpoint and the prior shift, the equal-prior boundary, errors and the
always-Adelie baseline, the assumption check per class, the density-axis
top, the logistic comparison if drawn, marked points, figure warnings).
The stem is built from the settings (build_stem()), e.g.
L5_lda1d_Adelie-Chinstrap_bl_boundary_posterior_minimal.

Notation: the symbol for the class label is not fixed in
docs/notations.md, so the figure uses words ("density", "probability of
Chinstrap", class names); x is the feature as in docs/notations.md. pi_k,
f_k, mu_k, sigma, beta_0, beta_1 and P(. | x) appear only in this
docstring and in the report.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from scipy import stats

# Make materials/ importable (for common/ and penguins/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import PALETTE, apply_style, hide_top_right_spines, new_figure_cm, save_pdf  # noqa: E402
from penguins.src.data import (  # noqa: E402
    CLASS_COL, RESULTS_DIR, load_penguins, select_classes, split_train_test,
)
from penguins.src.models import (  # noqa: E402
    COVARIANCE_NORMALISATION, PRIOR_OPTIONS, error_rate, fit_classifier, format_confusion_matrix,
    lda_log_odds,
)
from penguins.src.plotting import (  # noqa: E402
    BOUNDARY_COLOR, BOUNDARY_LW, MEAN_MARKER_KWARGS, POSTERIOR_TICKS, check_map_mode,
    check_marked_points, class_colors, draw_marked_points, draw_regions_1d, feature_axis_limits,
    feature_label, feature_ticks, map_colouring, map_mode_suffix, marked_point_lines,
    marked_points_suffix, )


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    train_fraction: float = 1.0       # in (0, 1]; 1.0 = fit on all the data, no test set
    random_seed: int = 24092026       # drives the jitter and the train/test split
    priors: str = "empirical"         # "empirical" (class shares of the training data) or "equal"
    # "class_conditional": f_k(x), each integrates to 1; "prior_weighted":
    # pi_k f_k(x). Applies to the histogram, the KDE and the fitted curves.
    weighting: str = "class_conditional"
    # Top panel, the distributions (True = drawn).
    show_empirical: bool = True       # empirical class distributions ...
    empirical_style: str = "histogram"    # ... as "histogram", "kde" or "both"
    bin_width_mm: float = 1.0         # histogram bin width (same edges for both classes)
    kde_bandwidth: float = None       # scipy gaussian_kde factor; None = Scott's rule
    show_fitted: bool = True          # LDA densities N(mean_k, pooled variance), solid
    show_separate_variances: bool = False  # one variance per class (QDA fit), thin dotted
    show_total_density: bool = False  # sum_k pi_k f_k(x), the marginal density, dark grey
    show_means: bool = False          # class-mean markers, both panels
    show_sd_band: bool = False        # mean +- 1 shared sd
    show_posterior: bool = True      # LDA P(Chinstrap | x) on a right axis (0 to 1)
    # Predicted class along x, both panels. map_mode: "regions" (flat
    # tints), "confidence" (stronger where the largest posterior is higher)
    # or "posterior_blend" (class colours averaged with the posteriors).
    show_regions: bool = False
    map_mode: str = "regions"
    blend_strength: float = 0.6       # posterior_blend only: 0 = white, 1 = the full blended colour
    show_boundary: bool = True       # LDA boundary x*, black, through both panels
    show_equal_prior_boundary: bool = False   # boundary with equal priors (the midpoint), dashed brown
    show_midpoint: bool = False       # midpoint of the two means, brown diamond between the rows
    show_logistic_comparison: bool = False    # logistic boundary (and posterior, with show_posterior)
    # Marked points, bill lengths in mm, e.g. [40.0, 44.5]: white discs on
    # the zero line of the density panel; their values are in the report.
    marked_points: list = field(default_factory=list)
    show_test: bool = True            # test penguins, hollow (only with train_fraction < 1)
    class_names_on_yaxis: bool = False    # "Adelie" / "Chinstrap" instead of 0 / 1 on the data panel
    minimal: bool = True             # no axis labels, no legend, no text (ticks and numbers stay)
    # Bottom panel: Chinstrap row height (Adelie at 0; the logistic figure has
    # 1), vertical jitter (uniform in [-a, a], in units of that axis),
    # marker area (pt^2) and opacity.
    row_separation: float = 0.5
    jitter_amplitude: float = 0.0
    marker_size: float = 100.0
    marker_alpha: float = 0.75
    # Size in cm of the full figure: width (22.1 gives the 15.3 cm plot
    # width of L5_logistic_1d.py), panel heights and the gap between them.
    fig_width_cm: float = 22.1
    data_panel_height_cm: float = 2.5
    density_panel_height_cm: float = 6.0
    panel_gap_cm: float = 0.3
    n_grid: int = 1000                # points of the x grid for the curves
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The figures made by main(): each entry overrides CONFIG for one figure.
# Default: exactly the slide figures (see the docstring).
FIGURE_SET = [
    dict(show_fitted=False, show_posterior=False, show_boundary=False),   # L5 s37-38, L6 s8, 12
    dict(show_posterior=False, show_boundary=False),                      # L6 s13
    dict(show_boundary=False),                                            # L6 s14
]

# The two classes (class k = CLASSES[k], so Adelie = 0, Chinstrap = 1) and the feature.
CLASSES = ["Adelie", "Chinstrap"]
FEATURE = "bill_length_mm"
FEATURE_CODE = "bl"                   # as in the other L5 output names
WEIGHTINGS = ("class_conditional", "prior_weighted")
EMPIRICAL_STYLES = ("histogram", "kde", "both")

# Margins around the plot areas (cm). Full: left as in L5_logistic_1d.py
# (class names and the y labels); right for the posterior axis (tick
# numbers and a two-line label), kept even without it so every version
# overlays; bottom for the tick numbers and the x label; top for the
# legend of the lines (up to four rows of four). Minimal: tick numbers only
# (four characters on the density axis, three on the posterior axis).
MARGINS_FULL_CM = {"left": 4.2, "right": 2.6, "bottom": 1.6, "top": 3.0}
MARGINS_MINIMAL_CM = {"left": 1.5, "right": 1.3, "bottom": 0.9, "top": 0.4}

# Data panel: room above and below the rows (units of its y axis).
ROW_PAD = 0.25
DATA_Y_LABEL = "class"
DENSITY_Y_LABELS = {"class_conditional": "density\n(1/mm)",
                    "prior_weighted": "prior × density\n(1/mm)"}
POSTERIOR_Y_LABEL = "probability\nof Chinstrap"
DENSITY_TOP_MARGIN = 1.05             # density-axis top: largest value of all elements times this

# Points and level lines, as in L5_logistic_1d.py.
LEVEL_KWARGS = dict(color="0.5", lw=0.8, ls=":", zorder=1)
TEST_EDGE_LW = 1.0
# Density panel elements (zorder: regions 0, histograms 1, curves 2-4,
# markers 5-6, marked points 7; the posterior axis is drawn above).
HISTOGRAM_ALPHA = 0.3
HISTOGRAM_EDGE_KWARGS = dict(lw=0.8, alpha=0.8, zorder=1)
KDE_KWARGS = dict(lw=1.6, ls="-.", zorder=2)
SEPARATE_KWARGS = dict(lw=1.6, ls=":", zorder=2.5)
FITTED_KWARGS = dict(lw=2.5, zorder=3)
TOTAL_KWARGS = dict(color="0.2", lw=2.0, zorder=3.5)
SD_BAND_KWARGS = dict(lw=2.0, zorder=4, marker="|", markersize=10, markeredgewidth=2.0)
POSTERIOR_KWARGS = dict(color="0.45", lw=2.0, zorder=4)
LOGISTIC_POSTERIOR_KWARGS = dict(color="0.55", lw=1.8, ls="--", zorder=4)
# Vertical lines through both panels (figure-level, above everything).
EQUAL_PRIOR_KWARGS = dict(color=PALETTE["brown"], lw=BOUNDARY_LW, ls="--", zorder=5)
LOGISTIC_BOUNDARY_KWARGS = dict(color="0.35", lw=0.9, zorder=5)
MIDPOINT_KWARGS = dict(marker="D", s=60, color=PALETTE["brown"], edgecolors="white",
                       linewidths=0.8, zorder=6)

# Legends: the class names with their counts inside the data panel, beside
# their own row in the stretch that is empty in every version (Chinstrap at
# the left, below its first point at 40.9 mm; Adelie at the right, beyond
# its last point at 46.0 mm), on a white box so that the dotted level line
# does not cross the text; the lines in the top margin, centred on the
# canvas, LEGEND_COLUMNS per row (four columns of the longest labels are
# 21 cm wide: wider than the plot area, narrower than the canvas).
LEGEND_KWARGS = dict(frameon=False, borderaxespad=0.2, handlelength=1.6, handletextpad=0.5,
                     labelspacing=0.3, columnspacing=1.0)
LEGEND_COLUMNS = 4
# Density-axis ticks: up to four intervals of 1, 2 or 5 x a power of ten.
DENSITY_TICK_STEPS = [1, 2, 5, 10]


# ----------------------------------------------------------------------
# Settings -> output name, layout
# ----------------------------------------------------------------------
# Toggles in the output name: (Config field, name part when it is off its default).
# The element of each display toggle, in the order of the output name: "_<element>"
# when switched on against a default of False, "_no<element>" when switched off
# against a default of True (build_stem()).
TOGGLE_PARTS = [
    ("show_empirical", "empirical"),
    ("show_fitted", "fitted"),
    ("show_separate_variances", "sepvar"),
    ("show_total_density", "total"),
    ("show_means", "means"),
    ("show_sd_band", "sd"),
    ("show_posterior", "posterior"),
    ("show_regions", "regions"),
    ("show_boundary", "boundary"),
    ("show_equal_prior_boundary", "equalboundary"),
    ("show_midpoint", "midpoint"),
    ("show_logistic_comparison", "logistic"),
]


def check_config(cfg: Config) -> list:
    """Validate the settings; return the marked points as a list of 1-tuples."""
    if cfg.priors not in PRIOR_OPTIONS:
        raise ValueError(f"priors must be one of {PRIOR_OPTIONS}, got {cfg.priors!r}.")
    if cfg.weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {cfg.weighting!r}.")
    if cfg.empirical_style not in EMPIRICAL_STYLES:
        raise ValueError(f"empirical_style must be one of {EMPIRICAL_STYLES}, got {cfg.empirical_style!r}.")
    if cfg.bin_width_mm <= 0:
        raise ValueError(f"bin_width_mm must be positive, got {cfg.bin_width_mm}.")
    if cfg.kde_bandwidth is not None and cfg.kde_bandwidth <= 0:
        raise ValueError(f"kde_bandwidth must be positive or None, got {cfg.kde_bandwidth}.")
    if cfg.row_separation <= 0:
        raise ValueError(f"row_separation must be positive, got {cfg.row_separation}.")
    if not 0 <= cfg.jitter_amplitude < min(cfg.row_separation / 2, ROW_PAD):
        raise ValueError(f"jitter_amplitude must be in [0, {min(cfg.row_separation / 2, ROW_PAD):g}) "
                         f"(half the row separation and the row pad), got {cfg.jitter_amplitude}.")
    check_map_mode(cfg.map_mode, cfg.blend_strength)
    return check_marked_points(cfg.marked_points, [FEATURE])


def draws_histogram(cfg: Config) -> bool:
    return cfg.show_empirical and cfg.empirical_style in ("histogram", "both")


def draws_kde(cfg: Config) -> bool:
    return cfg.show_empirical and cfg.empirical_style in ("kde", "both")


def build_stem(cfg: Config) -> str:
    """
    Output name from the settings, e.g.
    L5_lda1d_Adelie-Chinstrap_bl_noboundary_minimal, with a part
    for each setting off its default, in this order: "_train<f>-seed<s>"
    with a test split and "_test" if the test points are drawn;
    "_priorweighted"; "_equalpriors"; "_kde" or "_histkde" (empirical_style),
    "_bin<w>" (histogram drawn) and "_bw<f>" (KDE drawn) when they differ
    from the defaults; one part per toggle (TOGGLE_PARTS: "_no<element>"
    for an element on by default, "_<element>" otherwise); the map mode
    (with show_regions only); "_classnames" (not in the minimal version);
    "_jitter<a>[-seed<s>]" as in L5_logistic_1d.py; the marked points,
    e.g. "_marked-40-44.5"; "_minimal".
    """
    defaults = Config()
    parts = ["L5_lda1d", "-".join(CLASSES), FEATURE_CODE]
    has_split = cfg.train_fraction < 1.0
    if has_split:
        parts.append(f"train{cfg.train_fraction:g}-seed{cfg.random_seed}")
        if cfg.show_test:
            parts.append("test")
    if cfg.weighting != defaults.weighting:
        parts.append("priorweighted")
    if cfg.priors != defaults.priors:
        parts.append("equalpriors")
    if cfg.show_empirical and cfg.empirical_style != defaults.empirical_style:
        parts.append({"kde": "kde", "both": "histkde"}[cfg.empirical_style])
    if draws_histogram(cfg) and cfg.bin_width_mm != defaults.bin_width_mm:
        parts.append(f"bin{cfg.bin_width_mm:g}")
    if draws_kde(cfg) and cfg.kde_bandwidth != defaults.kde_bandwidth:
        parts.append(f"bw{cfg.kde_bandwidth:g}")
    for name, element in TOGGLE_PARTS:
        if getattr(cfg, name) != getattr(defaults, name):
            parts.append(f"no{element}" if getattr(defaults, name) else element)
    if cfg.show_regions:
        parts += map_mode_suffix(cfg.map_mode, cfg.blend_strength)
    if cfg.class_names_on_yaxis and not cfg.minimal:
        parts.append("classnames")
    if (cfg.jitter_amplitude != defaults.jitter_amplitude
            or (not has_split and cfg.random_seed != defaults.random_seed)):
        parts.append(f"jitter{cfg.jitter_amplitude:g}" + ("" if has_split else f"-seed{cfg.random_seed}"))
    parts += marked_points_suffix(check_config(cfg))
    if cfg.minimal:
        parts.append("minimal")
    return "_".join(parts)


def plot_width_cm(cfg: Config) -> float:
    """Width of the plot areas: the full figure width minus the full margins."""
    return cfg.fig_width_cm - MARGINS_FULL_CM["left"] - MARGINS_FULL_CM["right"]


def canvas_cm(cfg: Config) -> tuple:
    """(width, height) of the canvas: the plot areas plus the margins of the mode."""
    m = MARGINS_MINIMAL_CM if cfg.minimal else MARGINS_FULL_CM
    height = cfg.density_panel_height_cm + cfg.panel_gap_cm + cfg.data_panel_height_cm
    return plot_width_cm(cfg) + m["left"] + m["right"], height + m["bottom"] + m["top"]


def new_canvas(cfg: Config):
    """
    (fig, ax_data, ax_density): the canvas of the mode, the bottom panel
    (the data rows) and the top panel (the distributions) at the fixed margins
    of the mode, sharing the x axis, top and right spines removed.
    """
    plot_w = plot_width_cm(cfg)
    if plot_w <= 0 or min(cfg.data_panel_height_cm, cfg.density_panel_height_cm) <= 0 or cfg.panel_gap_cm < 0:
        raise ValueError(f"fig_width_cm = {cfg.fig_width_cm} is narrower than the margins "
                         f"{MARGINS_FULL_CM}, or a panel height is not positive.")
    width, height = canvas_cm(cfg)
    m = MARGINS_MINIMAL_CM if cfg.minimal else MARGINS_FULL_CM
    fig = new_figure_cm(width, height)
    ax_data = fig.add_axes((m["left"] / width, m["bottom"] / height,
                            plot_w / width, cfg.data_panel_height_cm / height))
    density_bottom = m["bottom"] + cfg.data_panel_height_cm + cfg.panel_gap_cm
    ax_density = fig.add_axes((m["left"] / width, density_bottom / height,
                               plot_w / width, cfg.density_panel_height_cm / height), sharex=ax_data)
    for ax in (ax_data, ax_density):
        hide_top_right_spines(ax)
    ax_density.tick_params(labelbottom=False)
    return fig, ax_data, ax_density


def vertical_line_through_panels(fig, ax_data, ax_density, x: float, **kwargs) -> None:
    """A vertical line at x from the bottom of the data panel to the top of the density panel (and the gap)."""
    x_figure = fig.transFigure.inverted().transform(ax_density.transData.transform((x, 0.0)))[0]
    y_low, y_high = ax_data.get_position().y0, ax_density.get_position().y1
    fig.add_artist(Line2D([x_figure, x_figure], [y_low, y_high], transform=fig.transFigure, **kwargs))


# ----------------------------------------------------------------------
# Fits and curves
# ----------------------------------------------------------------------
def fit_models(train_df, priors: str) -> dict:
    """The LDA model and the per-class-variance Gaussians (QDA), with the given priors option."""
    return {"lda": fit_classifier("lda", train_df, CLASSES, [FEATURE], priors=priors),
            "qda": fit_classifier("qda", train_df, CLASSES, [FEATURE], priors=priors)}


def histogram_edges(cfg: Config) -> np.ndarray:
    """Bin edges: multiples of bin_width_mm covering the x axis, the same for both classes and every split."""
    low, high = feature_axis_limits([FEATURE])[0]
    width = cfg.bin_width_mm
    return np.arange(np.floor(low / width), np.ceil(high / width) + 1) * width


def class_curves(train_df, models: dict, cfg: Config, x_grid: np.ndarray, weighting: str) -> dict:
    """
    Everything drawn in the density panel, under one weighting: for each
    class k, scale_k f_k with scale_k = 1 (class_conditional) or pi_k
    (prior_weighted), pi_k the priors of the fitted models:
        "histogram"  (K, n_bins) density-normalised histogram heights
        "kde"        (K, n_grid) Gaussian KDE (scipy; kde_bandwidth or Scott)
        "lda"        (K, n_grid) N(mean_k, pooled variance)
        "qda"        (K, n_grid) N(mean_k, variance of class k)
        "total"      (n_grid,) sum_k pi_k f_k(x) of the LDA model (any weighting)
    plus "edges" (bin edges) and "kde_factor" (K,) the KDE bandwidth factors.
    """
    lda = models["lda"]
    scale = np.ones(len(CLASSES)) if weighting == "class_conditional" else lda.priors
    edges = histogram_edges(cfg)
    histograms, kdes, kde_factors = [], [], []
    for k in range(len(CLASSES)):
        values = train_df.loc[train_df[CLASS_COL] == k, FEATURE].to_numpy(dtype=float)
        heights, _ = np.histogram(values, bins=edges, density=True)
        histograms.append(scale[k] * heights)
        kde = stats.gaussian_kde(values, bw_method=cfg.kde_bandwidth)
        kdes.append(scale[k] * kde(x_grid))
        kde_factors.append(kde.factor)
    X = x_grid[:, None]
    weighted_lda = lda.weighted_densities(X).T                  # (K, n_grid) pi_k f_k
    class_lda = weighted_lda / lda.priors[:, None]
    class_qda = models["qda"].weighted_densities(X).T / models["qda"].priors[:, None]
    return {"histogram": np.array(histograms), "kde": np.array(kdes),
            "lda": scale[:, None] * class_lda, "qda": scale[:, None] * class_qda,
            "total": weighted_lda.sum(axis=0), "edges": edges, "kde_factor": np.array(kde_factors)}


def density_axis_top(train_df, cfg: Config, x_grid: np.ndarray, weighting: str) -> float:
    """
    Top of the density axis: the largest value of every element (histograms,
    KDEs, LDA and QDA curves, total density), over both prior options, under
    this weighting, times DENSITY_TOP_MARGIN. It does not depend on the toggles.
    """
    largest = 0.0
    for priors in PRIOR_OPTIONS:
        curves = class_curves(train_df, fit_models(train_df, priors), cfg, x_grid, weighting)
        largest = max(largest, *(float(np.max(curves[key]))
                                 for key in ("histogram", "kde", "lda", "qda", "total")))
    return DENSITY_TOP_MARGIN * largest


def lda_boundary(lda) -> float:
    """x* = -beta_0 / beta_1: where the two pi_k f_k(x) of the LDA model are equal."""
    beta_0, beta = lda_log_odds(lda)
    return float(-beta_0 / beta[0])


def logistic_boundary(logistic) -> float:
    """x* = -beta_0 / beta_1 of the logistic model: where P(Chinstrap | x) = 0.5."""
    return float(-logistic.intercepts[0] / logistic.weights[0, 0])


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
def draw_points(ax, df, cfg: Config, colors, test: bool = False) -> None:
    """
    The penguins of df at height (row of the class + jitter), as in
    L5_logistic_1d.py: filled with thin white edges (training) or hollow (test).
    """
    for k, color in enumerate(colors):
        sub = df[df[CLASS_COL] == k]
        bill_length = sub[FEATURE].to_numpy()
        height = k * cfg.row_separation + sub["jitter"].to_numpy()
        if test:
            ax.scatter(bill_length, height, s=cfg.marker_size, facecolors="none", edgecolors=color,
                       linewidths=TEST_EDGE_LW, alpha=cfg.marker_alpha, zorder=3)
        else:
            ax.scatter(bill_length, height, s=cfg.marker_size, color=color, edgecolors="white",
                       linewidths=0.4, alpha=cfg.marker_alpha, zorder=2)


def plot_data_panel(ax, data_df, train_df, test_df, lda, cfg: Config, colors, legend: list) -> None:
    """Data panel (bottom): level lines, points, optional means and midpoint, x label; the class legends."""
    rows = [k * cfg.row_separation for k in range(len(CLASSES))]
    for row in rows:
        ax.axhline(row, **LEVEL_KWARGS)
    draw_points(ax, train_df, cfg, colors)
    if cfg.show_test and test_df is not None:
        draw_points(ax, test_df, cfg, colors, test=True)
        legend.append((Line2D([], [], marker="o", ls="", markerfacecolor="none",
                              markeredgecolor="0.3", markersize=7), "test penguins"))
    if cfg.show_means:
        for k, color in enumerate(colors):
            ax.scatter([lda.means[k, 0]], [rows[k]], color=color, **MEAN_MARKER_KWARGS)
    if cfg.show_midpoint:
        ax.scatter([lda.means[:, 0].mean()], [cfg.row_separation / 2], **MIDPOINT_KWARGS)
        legend.append((Line2D([], [], ls="", marker="D", markersize=7, color=PALETTE["brown"],
                              markeredgecolor="white"), "midpoint"))

    y_limits = (-ROW_PAD, cfg.row_separation + ROW_PAD)
    ax.set_ylim(y_limits)
    ax.set_yticks(rows)
    if cfg.minimal:
        ax.set_yticklabels(["0", "1"])
        return
    ax.set_yticklabels(CLASSES if cfg.class_names_on_yaxis else ["0", "1"])
    ax.set_xlabel(feature_label(FEATURE, "x"))
    ax.set_ylabel(DATA_Y_LABEL)
    # One legend per class beside its own row (see LEGEND_KWARGS); a second
    # ax.legend() call replaces the first, so the first is re-added.
    for k, (name, color) in enumerate(zip(CLASSES, colors)):
        handle = Line2D([], [], marker="o", ls="", color=color, markeredgecolor="white", markersize=7)
        label = f"{name} ({int((data_df[CLASS_COL] == k).sum())})"
        anchor_y = (rows[k] - y_limits[0]) / (y_limits[1] - y_limits[0])
        location = ("center right", (1.0, anchor_y)) if k == 0 else ("center left", (0.0, anchor_y))
        class_legend = ax.legend([handle], [label], loc=location[0], bbox_to_anchor=location[1],
                                 **LEGEND_KWARGS)
        class_legend.set_frame_on(True)
        class_legend.get_frame().set(facecolor="white", edgecolor="none", alpha=1.0)
        ax.add_artist(class_legend)


def plot_density_panel(ax, curves: dict, lda, logistic, top: float, points, cfg: Config, colors,
                       x_grid: np.ndarray, legend: list) -> None:
    """Density panel (top): the elements switched on, the posterior axis, axis limits and y labels."""
    if draws_histogram(cfg):
        for k, color in enumerate(colors):
            ax.stairs(curves["histogram"][k], curves["edges"], fill=True, color=color,
                      alpha=HISTOGRAM_ALPHA, lw=0, zorder=1)
            ax.stairs(curves["histogram"][k], curves["edges"], color=color, **HISTOGRAM_EDGE_KWARGS)
        legend.append((Patch(facecolor="0.5", alpha=HISTOGRAM_ALPHA + 0.2, edgecolor="0.4"), "histogram"))
    if draws_kde(cfg):
        for k, color in enumerate(colors):
            ax.plot(x_grid, curves["kde"][k], color=color, **KDE_KWARGS)
        legend.append((Line2D([], [], color="0.4", **KDE_KWARGS), "KDE"))
    if cfg.show_separate_variances:
        for k, color in enumerate(colors):
            ax.plot(x_grid, curves["qda"][k], color=color, **SEPARATE_KWARGS)
        legend.append((Line2D([], [], color="0.4", **SEPARATE_KWARGS), "own variance"))
    if cfg.show_fitted:
        for k, color in enumerate(colors):
            ax.plot(x_grid, curves["lda"][k], color=color, **FITTED_KWARGS)
        legend.append((Line2D([], [], color="0.4", **FITTED_KWARGS), "LDA density"))
    if cfg.show_total_density:
        ax.plot(x_grid, curves["total"], **TOTAL_KWARGS)
        legend.append((Line2D([], [], **TOTAL_KWARGS), "total density"))

    # Means at the top of their fitted curve; the sd bar at the height of
    # its inflection points (peak x exp(-1/2)), from mean - sd to mean + sd.
    sd = float(np.sqrt(lda.covariances[0, 0, 0]))
    scale = np.ones(len(CLASSES)) if cfg.weighting == "class_conditional" else lda.priors
    peaks = scale / (np.sqrt(2 * np.pi) * sd)
    if cfg.show_sd_band:
        for k, color in enumerate(colors):
            mean = lda.means[k, 0]
            ax.plot([mean - sd, mean + sd], [peaks[k] * np.exp(-0.5)] * 2, color=color, **SD_BAND_KWARGS)
        legend.append((Line2D([], [], color="0.4", **SD_BAND_KWARGS), "mean ± 1 sd"))
    if cfg.show_means:
        for k, color in enumerate(colors):
            ax.scatter([lda.means[k, 0]], [peaks[k]], color=color, **MEAN_MARKER_KWARGS)
        legend.append((Line2D([], [], ls="", marker="X", markersize=9, color="0.6",
                              markeredgecolor="black"), "class mean"))
    draw_marked_points(ax, points)

    ax.set_xlim(feature_axis_limits([FEATURE])[0])
    ax.set_xticks(feature_ticks(FEATURE))
    ax.set_ylim(0.0, top)
    ax.set_yticks([t for t in MaxNLocator(nbins=4, steps=DENSITY_TICK_STEPS).tick_values(0, top)
                   if 0 <= t <= top])

    if cfg.show_posterior:
        ax_posterior = ax.twinx()
        for side in ("top", "left", "bottom"):
            ax_posterior.spines[side].set_visible(False)
        # Not clipped: the curve runs along P = 0 and 1 at the edges of the
        # axis, and clipping would cut the outer half of the line there.
        ax_posterior.plot(x_grid, lda.predict_proba(x_grid[:, None])[:, 1], clip_on=False,
                          **POSTERIOR_KWARGS)
        legend.append((Line2D([], [], **POSTERIOR_KWARGS), "posterior"))
        if cfg.show_logistic_comparison:
            ax_posterior.plot(x_grid, logistic.predict_proba(x_grid[:, None])[:, 1], clip_on=False,
                              **LOGISTIC_POSTERIOR_KWARGS)
            legend.append((Line2D([], [], **LOGISTIC_POSTERIOR_KWARGS), "logistic posterior"))
        ax_posterior.set_ylim(0.0, 1.0)
        ax_posterior.set_yticks(POSTERIOR_TICKS)
        if not cfg.minimal:
            ax_posterior.set_ylabel(POSTERIOR_Y_LABEL)
    if not cfg.minimal:
        ax.set_ylabel(DENSITY_Y_LABELS[cfg.weighting])


def plot_figure(fig, ax_data, ax_density, data_df, train_df, test_df, models, logistic, curves,
                top: float, points, cfg: Config, colors) -> None:
    """Both panels, the regions, the lines through both panels and the legend of the lines."""
    lda = models["lda"]
    x_grid = np.linspace(*feature_axis_limits([FEATURE])[0], cfg.n_grid)
    legend = []                        # (handle, label) of the lines legend, in drawing order
    plot_data_panel(ax_data, data_df, train_df, test_df, lda, cfg, colors, legend)
    plot_density_panel(ax_density, curves, lda, logistic, top, points, cfg, colors, x_grid, legend)

    if cfg.show_regions:
        posteriors = lda.predict_proba(x_grid[:, None])
        confidence, rgb = map_colouring(cfg.map_mode, posteriors, colors, cfg.blend_strength)
        for ax in (ax_data, ax_density):
            draw_regions_1d(ax, x_grid, lda.decision_scores(x_grid[:, None]), colors, ax.get_ylim(),
                            confidence=confidence, show_boundaries=False, rgb=rgb)
    # Lines through both panels (and the gap between them), after the axis
    # limits are set; last drawn on top.
    if cfg.show_logistic_comparison:
        vertical_line_through_panels(fig, ax_data, ax_density, logistic_boundary(logistic),
                                     **LOGISTIC_BOUNDARY_KWARGS)
        legend.append((Line2D([], [], **LOGISTIC_BOUNDARY_KWARGS), "logistic boundary"))
    if cfg.show_equal_prior_boundary:
        equal = fit_classifier("lda", train_df, CLASSES, [FEATURE], priors="equal")
        vertical_line_through_panels(fig, ax_data, ax_density, lda_boundary(equal), **EQUAL_PRIOR_KWARGS)
        legend.append((Line2D([], [], **EQUAL_PRIOR_KWARGS), "equal priors"))
    if cfg.show_boundary:
        vertical_line_through_panels(fig, ax_data, ax_density, lda_boundary(lda),
                                     color=BOUNDARY_COLOR, lw=BOUNDARY_LW, zorder=5)
        legend.append((Line2D([], [], color=BOUNDARY_COLOR, lw=BOUNDARY_LW), "boundary"))

    if not cfg.minimal and legend:
        handles, labels = zip(*legend)
        ax_data.legend(handles, labels, loc="lower center",
                       bbox_to_anchor=(0.5, ax_density.get_position().y1), bbox_transform=fig.transFigure,
                       ncol=min(LEGEND_COLUMNS, len(labels)), **LEGEND_KWARGS)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def drawn_elements(cfg: Config, has_test: bool) -> list:
    """The elements of the figure, in words, for the report."""
    elements = [f"points (rows 0 and {cfg.row_separation:g}, jitter +-{cfg.jitter_amplitude:g}, "
                f"marker {cfg.marker_size:g} pt^2, alpha {cfg.marker_alpha:g})"]
    if cfg.show_test and has_test:
        elements.append("test points (hollow)")
    if draws_histogram(cfg):
        elements.append(f"histograms (bin width {cfg.bin_width_mm:g} mm)")
    if draws_kde(cfg):
        elements.append("KDEs")
    for name, words in [("show_fitted", "LDA densities"),
                        ("show_separate_variances", "per-class-variance Gaussians (QDA)"),
                        ("show_total_density", "total density"), ("show_means", "class means"),
                        ("show_sd_band", "mean +- 1 sd"), ("show_posterior", "LDA posterior")]:
        if getattr(cfg, name):
            elements.append(words)
    if cfg.show_regions:
        elements.append("predicted-class shading"
                        + {"regions": "", "confidence": " (confidence map)",
                           "posterior_blend": f" (posterior blend, strength {cfg.blend_strength:g})"}
                        [cfg.map_mode])
    for name, words in [("show_boundary", "LDA boundary"),
                        ("show_equal_prior_boundary", "equal-prior boundary"),
                        ("show_midpoint", "midpoint marker")]:
        if getattr(cfg, name):
            elements.append(words)
    if cfg.show_logistic_comparison:
        elements.append("logistic boundary" + (" and posterior" if cfg.show_posterior else ""))
    if cfg.marked_points:
        elements.append(f"{len(cfg.marked_points)} marked point(s)")
    return elements


def assumption_lines(train_df, lda) -> list:
    """Per class: n_k, sd (1/(n_k - 1)), variance ratio to the pooled variance, skewness, Shapiro-Wilk p."""
    pooled = float(lda.covariances[0, 0, 0])
    lines = ["  --- assumption check per class (training data) ---",
             "  Gaussian class densities with one shared variance? sd and variance with "
             "1/(n_k - 1); skewness bias-corrected (scipy.stats.skew, bias=False)",
             f"    {'class':<10} {'n_k':>4} {'sd (mm)':>9} {'var / pooled':>13} "
             f"{'skewness':>9} {'Shapiro-Wilk p':>15}"]
    variances = []
    for k, name in enumerate(CLASSES):
        values = train_df.loc[train_df[CLASS_COL] == k, FEATURE].to_numpy(dtype=float)
        variance = float(np.var(values, ddof=1))
        variances.append(variance)
        lines.append(f"    {name:<10} {len(values):>4} {np.sqrt(variance):>9.4f} {variance / pooled:>13.4f} "
                     f"{stats.skew(values, bias=False):>9.4f} {stats.shapiro(values).pvalue:>15.4g}")
    lines.append(f"  variance ratio {CLASSES[1]} / {CLASSES[0]} = {variances[1] / variances[0]:.4f} "
                 f"(sd ratio {np.sqrt(variances[1] / variances[0]):.4f}); 1 = the LDA assumption")
    return lines


def format_report(cfg: Config, data_df, train_df, test_df, models, logistic, curves, tops: dict,
                  points, canvas_warnings) -> str:
    """Settings, counts, the fitted LDA model, boundaries, errors, assumption check, extras, warnings."""
    lda = models["lda"]
    n = len(data_df)
    (canvas_w, canvas_h), plot_w = canvas_cm(cfg), plot_width_cm(cfg)
    notes = []
    if cfg.map_mode != "regions" and not cfg.show_regions:
        notes.append(f"map_mode = {cfg.map_mode!r} has no effect without show_regions")
    if cfg.class_names_on_yaxis and cfg.minimal:
        notes.append("class_names_on_yaxis has no effect in the minimal version")
    if cfg.train_fraction == 1.0 and not cfg.show_test:
        notes.append("show_test has no effect without a split")
    lines = [
        "=== L5 linear discriminant analysis on one feature: Adelie vs. Chinstrap ===",
        "  classes        : Adelie (coded 0), Chinstrap (coded 1)",
        f"  feature        : x = {FEATURE}",
        f"  train_fraction : {cfg.train_fraction:g}",
        f"  random_seed    : {cfg.random_seed} (jitter"
        + (" and train/test split)" if cfg.train_fraction < 1.0 else "; no split)"),
        f"  n train / test : {len(train_df)} / {0 if test_df is None else len(test_df)}",
        f"  priors option  : {cfg.priors}",
        f"  weighting      : {cfg.weighting} ("
        + ("f_k(x), each integrates to 1" if cfg.weighting == "class_conditional"
           else "pi_k f_k(x); histogram = pi_k x the class histogram, i.e. count_k / (n bin width) "
                "with empirical priors") + "; the total density is sum_k pi_k f_k(x) in both)",
        "  drawn          : " + ", ".join(drawn_elements(cfg, test_df is not None)),
        "  y tick labels  : " + ("class names" if cfg.class_names_on_yaxis and not cfg.minimal
                                 else "0 and 1"),
        f"  minimal        : {'on (no axis labels, no legend)' if cfg.minimal else 'off'}",
        f"  figure         : PDF, {canvas_w:g} x {canvas_h:g} cm canvas, plot areas {plot_w:g} cm wide "
        f"(data {cfg.data_panel_height_cm:g} cm, density {cfg.density_panel_height_cm:g} cm, "
        f"gap {cfg.panel_gap_cm:g} cm)",
    ]
    lines += [f"  note           : {note}" for note in notes]
    lines.append("  --- counts and shares (all the data) ---")
    for k, name in enumerate(CLASSES):
        count = int((data_df[CLASS_COL] == k).sum())
        lines.append(f"    {name:<10}: {count:>4}  ({count / n:.4f})")

    mean_0, mean_1 = lda.means[:, 0]
    variance = float(lda.covariances[0, 0, 0])
    beta_0, beta = lda_log_odds(lda)
    x_star, midpoint = lda_boundary(lda), 0.5 * (mean_0 + mean_1)
    equal = fit_classifier("lda", train_df, CLASSES, [FEATURE], priors="equal")
    lines += [
        "  --- LDA (training data) ---",
        f"  priors ({cfg.priors}): " + ", ".join(f"{name} {pi:.4f}" for name, pi in zip(CLASSES, lda.priors)),
        f"  means: {CLASSES[0]} mu_0 = {mean_0:.4f} mm, {CLASSES[1]} mu_1 = {mean_1:.4f} mm",
        f"  pooled variance sigma^2 = {variance:.4f} mm^2, sd sigma = {np.sqrt(variance):.4f} mm",
        f"  normalisation  : {COVARIANCE_NORMALISATION['lda']}",
        "  log-odds of Chinstrap = log(pi_1 f_1(x) / (pi_0 f_0(x))) = beta_0 + beta_1 x, x in mm:",
        f"    beta_1 = (mu_1 - mu_0) / sigma^2 = {beta[0]:.5g} per mm",
        f"    beta_0 = log(pi_1 / pi_0) - (mu_1^2 - mu_0^2) / (2 sigma^2) = {beta_0:.5g}",
        f"  boundary x* = -beta_0 / beta_1 = {x_star:.3f} mm (Chinstrap predicted above it)",
        f"  midpoint of the means (mu_0 + mu_1) / 2 = {midpoint:.3f} mm",
        f"  prior shift x* - midpoint = sigma^2 log(pi_0 / pi_1) / (mu_1 - mu_0) = {x_star - midpoint:+.3f} mm",
        f"  equal-prior boundary = {lda_boundary(equal):.3f} mm (the midpoint: with one shared variance "
        "the equal-prior rule picks the nearer mean)"
        + ("; the drawn LDA uses equal priors already, so x* is this boundary" if cfg.priors == "equal" else ""),
    ]

    majority = int(np.argmax(np.bincount(train_df[CLASS_COL], minlength=len(CLASSES))))
    lines.append("  --- errors (rule: the class with the larger pi_k f_k(x)) ---")
    for name, part in [("train", train_df), ("test", test_df)]:
        if part is None:
            lines.append(f"  {name}: no test set (train_fraction = 1.0)")
            continue
        true = part[CLASS_COL].to_numpy()
        predicted = lda.predict(part[[FEATURE]].to_numpy(dtype=float))
        lines.append(f"  {name} (n = {len(part)}): error rate {error_rate(true, predicted):.4f}"
                     f"   [baseline, always {CLASSES[majority]}: "
                     f"{error_rate(true, np.full(len(true), majority)):.4f}]")
        lines += format_confusion_matrix(CLASSES, true, predicted)

    lines += assumption_lines(train_df, lda)
    lines += ["  --- per-class-variance Gaussians (QDA fit, 1/(n_k - 1)) ---"]
    lines += [f"    {name}: sd {np.sqrt(models['qda'].covariances[k, 0, 0]):.4f} mm"
              for k, name in enumerate(CLASSES)]

    lines += [
        "  --- density axis ---",
        f"  top = {tops[cfg.weighting]:.5g} per mm (this weighting), "
        f"{tops['class_conditional']:.5g} (class_conditional), {tops['prior_weighted']:.5g} (prior_weighted):",
        f"  the largest value of the histograms, KDEs, LDA and QDA curves and the total density, over both "
        f"prior options, times {DENSITY_TOP_MARGIN:g}; the same whatever the toggles, for this split, "
        "bin width and KDE bandwidth",
        f"  histogram bin edges: multiples of {cfg.bin_width_mm:g} mm from {curves['edges'][0]:g} "
        f"to {curves['edges'][-1]:g} mm, the same for both classes",
        "  KDE bandwidth  : " + ("Scott's rule" if cfg.kde_bandwidth is None else f"factor {cfg.kde_bandwidth:g}")
        + "; kernel sd = factor x class sd: "
        + ", ".join(f"{name} factor {f:.4f}" for name, f in zip(CLASSES, curves["kde_factor"])),
    ]

    if cfg.show_logistic_comparison:
        logistic_star = logistic_boundary(logistic)
        lines += [
            "  --- logistic regression (unpenalised maximum likelihood, training data) ---",
            f"    beta_0 = {float(logistic.intercepts[0]):.5g}, beta_1 = {float(logistic.weights[0, 0]):.5g} per mm",
            f"    boundary x* = {logistic_star:.3f} mm; logistic - LDA = {logistic_star - x_star:+.3f} mm",
            "    fit warnings: " + ("; ".join(logistic.fit_warnings) if logistic.fit_warnings else "none"),
        ]
    if points:
        X = np.array(points, dtype=float)
        lines += marked_point_lines(points, CLASSES, [FEATURE], lda.predict_proba(X), lda.predict(X),
                                    f"the LDA model fitted on the training data ({cfg.priors} priors)",
                                    weighted=lda.weighted_densities(X))
    lines.append("  figure warnings: " + ("; ".join(canvas_warnings) if canvas_warnings else "none"))
    return "\n".join(lines)


def make_figure(cfg: Config) -> None:
    """One figure and its report, for the settings in cfg."""
    points = check_config(cfg)
    data_df = select_classes(load_penguins(), CLASSES)

    # Jitter: one value per penguin, drawn once for all the data (in data
    # order) before the split, exactly as in L5_logistic_1d.py, so a penguin
    # sits at the same offset from its row in both figures.
    rng = np.random.default_rng(cfg.random_seed)
    data_df["jitter"] = rng.uniform(-cfg.jitter_amplitude, cfg.jitter_amplitude, size=len(data_df))
    train_df, test_df = split_train_test(data_df, cfg.train_fraction, cfg.random_seed)

    models = fit_models(train_df, cfg.priors)
    logistic = (fit_classifier("logistic", train_df, CLASSES, [FEATURE])
                if cfg.show_logistic_comparison else None)
    x_grid = np.linspace(*feature_axis_limits([FEATURE])[0], cfg.n_grid)
    curves = class_curves(train_df, models, cfg, x_grid, cfg.weighting)
    tops = {weighting: density_axis_top(train_df, cfg, x_grid, weighting) for weighting in WEIGHTINGS}

    stem = build_stem(cfg)
    fig, ax_data, ax_density = new_canvas(cfg)
    plot_figure(fig, ax_data, ax_density, data_df, train_df, test_df, models, logistic, curves,
                tops[cfg.weighting], points, cfg, class_colors(CLASSES))
    # save_pdf() warns if anything reaches beyond the canvas: keep the
    # warning for the report too.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        save_pdf(fig, cfg.out_dir, stem)
    canvas_warnings = [str(w.message) for w in caught]
    for message in canvas_warnings:
        warnings.warn(message, RuntimeWarning)

    report = format_report(cfg, data_df, train_df, test_df, models, logistic, curves, tops, points,
                           canvas_warnings)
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
