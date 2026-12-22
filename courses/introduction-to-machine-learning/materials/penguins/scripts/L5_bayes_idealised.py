"""
Lecture 5, slides 8-16 (and Lecture 6, slide 3): an idealised picture of
the Bayes classifier (decision theory).

Slide figures (the default FIGURE_SET makes exactly these; KDE class model
with bandwidth factor 2, three species, bill length x bill depth, minimal;
results/, PDF, with a report each):
    L5_idealised_kde-bw2_Adelie-Chinstrap-Gentoo_bl-bd_nodata_minimal
        L5 slides 8-9 and 15, L6 slide 3: the Bayes regions and boundaries
    L5_idealised_kde-bw2_Adelie-Chinstrap-Gentoo_bl-bd_nodata_noboundaries_blend-s0.6_minimal
        L5 slides 10-14: the posterior blend, no boundaries
    L5_idealised_kde-bw2_Adelie-Chinstrap-Gentoo_bl-bd_noregions_nocurves_noboundaries_blend-s0.6_minimal
        L5 slide 16: the penguins alone
These use a 12 cm square plot area and training points of size 30 with
0.6 pt white edges (plot_side_cm, train_marker_kwargs), larger and lighter
than the other penguin figures, which have a 10 cm plot area and size-50
points with 1.0 pt edges (penguins/src/plotting.py PLOT_SIDE_CM,
TRAIN_MARKER_KWARGS); set plot_side_cm = 10 and train_marker_kwargs = None
for those.
Run: python materials/penguins/scripts/L5_bayes_idealised.py (from any
working directory); edit CONFIG / FIGURE_SET for other figures.

Under 0-1 loss the Bayes classifier assigns x to the class k with the
largest posterior, i.e. the largest pi_k f_k(x) (prior times class
density; ESL's notation). The true class densities are unknown, so this
script fits a smooth class model on ALL the penguins of the chosen species
and draws the Bayes classifier OF THAT MODEL. It is illustrative: the Bayes
rule of an estimated model, not of the true distributions. The figure's
legend title and the report say so (in the minimal version, only the
report).

Class model (density_model):
    "gaussian"  one Gaussian per class, fitted by maximum likelihood (class
                mean, and covariance normalised by 1/n_k);
    "kde"       a Gaussian kernel density estimate per class
                (scipy.stats.gaussian_kde). The kernel covariance is
                kde_bandwidth^2 times the class's data covariance, which
                scipy normalises by 1/(n_k - 1); None uses Scott's rule for
                the factor. The report gives the resulting kernel standard
                deviations in the feature units.
Priors: pi_k = n_k / n, the class shares in the data.

The boundaries are those of the model itself, computed on a fine grid:
nothing is smoothed after the fact, so any smoothness comes from the model.

Figure, p = 2: the region where each class has the largest pi_k f_k(x)
(shaded over the whole plot area), the boundaries (black), and the
penguins. Figure, p = 1: the curves pi_k f_k(x), the regions shaded along
x, the boundaries (black vertical lines) and the penguins as a rug in a
band below 0, one row per class. The vertical axis has the same top in
every K = 2 and K = 3 figure with the same feature and density model:
common_density_top() fits the same model on every pair of species and on
all three, and takes the largest pi_k f_k(x) over the axis range, plus 5%.
With show_equal_prior_boundary
(p = 1 only; ignored with a note at p = 2), the boundaries of the same rule
with equal priors pi_k = 1/K, i.e. where the largest f_k(x) changes, are
added as dashed lines in an accent colour, to show how the real priors
move the boundaries.

Map colouring (map_mode), the shading of the input space (the plane at
p = 2, a background band over the full height behind the curves at p = 1):
    "regions"          the winning class in its colour at a flat strength
                       (the default);
    "confidence"       the winning class, with a strength following the
                       model's largest posterior: white where the classes
                       are equally likely (posterior 1/K), strongest where
                       one class is certain;
    "posterior_blend"  the colour sum_k P(k | x) colour_k, the species
                       colours of common/plot_style.py averaged with the
                       model's posteriors as weights. The average is taken
                       in linear light (sRGB decoded, averaged, re-encoded),
                       then mixed with white at blend_strength (0 = white,
                       1 = the full blend) as the flat tints are, so where
                       one class is certain the colour is that class's tint
                       at blend_strength.
The black argmax boundaries stay on top in every mode. The colouring
code is in src/plotting.py (map_colouring()), shared with
L5_classifier_explorer.py, which applies it to its fitted classifiers.

Marked points (marked_points): points in the feature units, one per
marker, drawn as small white discs with a black outline, with no text
(at p = 1 on the zero line of the density axis). For each, the report
gives P(k | x), pi_k f_k(x) and their sum, the model's marginal density
at x: the numbers of a stacked bar. They are values of the fitted model
(density_model), not of the true distributions, as the report says. The
markers and the report lines come from src/plotting.py, shared with the
explorer.

Display toggles (Config), each True by default (the full figure):
    show_data        the penguins: points at p = 2, rug at p = 1;
    show_regions     the shaded winning-class regions (at p = 1, the shaded
                     intervals along x);
    show_curves      p = 1 only: the curves pi_k f_k(x) (no effect at p = 2);
    show_boundaries  the black decision boundaries (vertical lines at p = 1,
                     curves at p = 2).
map_mode only changes the shading, so it has an effect only with
show_regions. With only show_boundaries the figure is just
the boundary lines on the usual axes (same limits, ticks and plot area as
every other figure); they are still the boundaries of the model fitted on
the penguin data, which the report says. The class legend lists the
classes only when something is drawn in the class colours. A toggle off
its default adds a suffix to the stem: "_nodata", "_noregions",
"_nocurves", "_noboundaries"; boundaries alone give "_boundaries". The
toggles combine with minimal. The map mode adds "_confidence" or
"_blend-s<blend_strength>" ("regions" adds nothing), and marked points add
"_marked-<points>", e.g. "_marked-39x19-43x17.5" (coordinates joined by
"x", points by "-").

Layout (src/plotting.py): a square plot area of side PLOT_SIDE_CM, the
same physical size in every figure, on a canvas with fixed margins: one
set for full figures (labels and legend), a tighter one for minimal
figures (tick numbers only). The same limits and ticks for a feature in
every figure (computed from all three species). With minimal = True the
figure has no axis labels, no legend and no "illustrative" label, only
the spines and the tick marks with their numbers, on the smaller canvas;
the plot area has the same size, so the two versions overlay exactly when
aligned on it, and the stem gets a "_minimal" suffix.

Output: out_dir/<stem>.pdf (figure, PDF only) and out_dir/<stem>.txt
(report: settings, the elements drawn, priors and fitted parameters, the
boundaries (p = 1), two error rates of the same rule, and the marked
points if any):
    model Bayes error rate  1 - integral of max_k pi_k f_k(x) dx, on a fine
                            grid extending 6 class standard deviations
                            beyond the data (the integral of
                            sum_k pi_k f_k, which should be 1, is reported
                            as a check of the grid);
    empirical error rate    share of the penguins the rule misclassifies.
Deterministic: no randomness.

Notation: the density symbol (f_k, as in ESL; Bishop writes p(x | C_k))
and the class-label symbol are not fixed in docs/notations.md; the figure
uses words ("prior × density").

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.special import softmax
from scipy.stats import gaussian_kde, multivariate_normal

# Make materials/ importable (for common/ and penguins/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import PALETTE, apply_style, save_pdf  # noqa: E402
from penguins.src.data import (  # noqa: E402
    CLASS_COL, RESULTS_DIR, SPECIES, check_features, load_penguins, select_classes,
)
from penguins.src.models import error_rate  # noqa: E402
from penguins.src.plotting import (  # noqa: E402
    check_config, figure_size_text,
    FEATURE_NAMES, PLOT_SIDE_CM, boundaries_1d, canvas_size_cm, check_map_mode,
    check_marked_points, check_view, class_colors, curve_axis, draw_marked_points,
    draw_regions_1d, draw_regions_2d, draw_rug, feature_axis_limits, feature_label,
    feature_symbols, grid_2d, legend_above, map_colouring, map_mode_suffix, marked_point_lines,
    marked_points_suffix, new_lecture_figure, scatter_2d, set_feature_axes,
)


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # 2 or 3 of "Adelie", "Chinstrap", "Gentoo"; class k is classes[k].
    classes: list = field(default_factory=lambda: ["Adelie", "Chinstrap", "Gentoo"])
    # 1 or 2 of "bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g".
    features: list = field(default_factory=lambda: ["bill_length_mm", "bill_depth_mm"])
    density_model: str = "kde"   # "gaussian" or "kde"
    # KDE only: kernel covariance = kde_bandwidth^2 x class data covariance;
    # None = Scott's rule. Smaller = wigglier densities and boundaries.
    kde_bandwidth: float | None = 2.0
    # Display toggles (True = drawn); the defaults give the full figure.
    show_data: bool = True            # the penguins: points (p = 2), rug (p = 1)
    show_regions: bool = False         # shaded winning-class regions / intervals
    show_curves: bool = False          # p = 1 only: the prior x density curves
    show_boundaries: bool = False      # black decision boundaries
    # Colour of the input-space map (drawn with show_regions):
    #   "regions"          winning class in its colour, flat strength;
    #   "confidence"       winning class, strength following the largest posterior;
    #   "posterior_blend"  sum_k P(k | x) colour_k, blended in linear light.
    map_mode: str = "posterior_blend"
    blend_strength: float = 0.6       # posterior_blend only: 0 = white, 1 = the full blended colour
    show_equal_prior_boundary: bool = False   # p = 1 only: dashed boundaries with pi_k = 1/K
    minimal: bool = False             # no axis labels, no legend/"illustrative" label
    # Points to mark, in the feature units, one per marker: (x,) or x at
    # p = 1, (x_1, x_2) at p = 2. The report gives their posteriors and
    # prior x densities. Empty = none.
    marked_points: list = field(default_factory=list)
    n_grid_plot_2d: int = 400         # mesh points per axis for the figure (p = 2)
    n_grid_plot_1d: int = 2000        # grid points for the figure (p = 1)
    n_grid_integral_2d: int = 801     # mesh points per axis for the error integral (p = 2)
    n_grid_integral_1d: int = 20001   # grid points for the error integral (p = 1)
    # Layout of the slide figures (see the docstring): plot area side (cm)
    # and training-point markers; None = the course defaults of src/plotting.py.
    plot_side_cm: float = 12.0
    train_marker_kwargs: dict = field(default_factory=lambda: dict(s=30, edgecolors="white", linewidths=0.6,
                                                                   zorder=3))
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The figures made by main(): each entry overrides CONFIG for one figure.
# Default: exactly the slide figures (see the docstring).
FIGURE_SET = [
    dict(show_data=False, show_regions=True, show_curves=True, show_boundaries=True, map_mode="regions",
         minimal=True),                                                               # L5 s8-9, 15; L6 s3
    dict(show_data=False, show_regions=True, show_curves=True, show_boundaries=False, minimal=True),   # L5 s10-14
    dict(show_data=True, show_regions=False, show_curves=False, show_boundaries=False, minimal=True),  # L5 s16
]


DENSITY_MODELS = ("gaussian", "kde")
FEATURE_CODES = {"bill_length_mm": "bl", "bill_depth_mm": "bd",
                 "flipper_length_mm": "fl", "body_mass_g": "bm"}
CURVE_LW = 2.0
# Equal-prior boundaries: dashed brown, distinct from the three species
# colours also for colour-blind viewers (see common/plot_style.py).
EQUAL_PRIOR_KWARGS = dict(color=PALETTE["brown"], ls="--", lw=1.8, zorder=2.5)
INTEGRAL_MARGIN_SD = 6.0
DENSITY_HEADROOM = 1.05


class ClassDensityModel:
    """Priors and one smooth density per class, fitted on all the data (module docstring)."""

    def __init__(self, df, classes, features, density_model: str, kde_bandwidth):
        if density_model not in DENSITY_MODELS:
            raise ValueError(f"density_model must be one of {DENSITY_MODELS}, got {density_model!r}.")
        self.classes, self.features, self.density_model = classes, features, density_model
        y = df[CLASS_COL].to_numpy()
        X = df[features].to_numpy(dtype=float)
        self.counts = np.array([np.sum(y == k) for k in range(len(classes))])
        self.priors = self.counts / len(y)
        self.class_sd = np.array([X[y == k].std(axis=0) for k in range(len(classes))])
        if density_model == "gaussian":
            self.means = np.array([X[y == k].mean(axis=0) for k in range(len(classes))])
            # bias=True: covariance normalised by 1/n_k (maximum likelihood).
            self.covariances = np.array([np.atleast_2d(np.cov(X[y == k].T, bias=True))
                                         for k in range(len(classes))])
        else:
            self.kdes = [gaussian_kde(X[y == k].T, bw_method=kde_bandwidth) for k in range(len(classes))]

    def log_weighted_densities(self, X: np.ndarray) -> np.ndarray:
        """(m, K) log(pi_k f_k(x)) at an (m, p) array of points."""
        if self.density_model == "gaussian":
            columns = [multivariate_normal(self.means[k], self.covariances[k]).logpdf(X).reshape(len(X))
                       for k in range(len(self.classes))]
        else:
            columns = [kde.logpdf(X.T) for kde in self.kdes]
        return np.log(self.priors) + np.column_stack(columns)

    def parameter_lines(self) -> list:
        """The fitted model as report lines."""
        normalisation = ("1/n_k (maximum likelihood), per class" if self.density_model == "gaussian"
                         else "kernel covariance = factor^2 x class data covariance, the latter "
                              "normalised by 1/(n_k - 1) (scipy.stats.gaussian_kde)")
        lines = [f"  covariance normalisation: {normalisation}",
                 "  priors (class shares): "
                 + ", ".join(f"{name} {pi:.4f} (n = {n})"
                             for name, pi, n in zip(self.classes, self.priors, self.counts))]
        for k, name in enumerate(self.classes):
            if self.density_model == "gaussian":
                lines.append(f"  {name}: mean " + ", ".join(f"{m:.4f}" for m in self.means[k]))
                lines.append("    covariance (divided by n_k):")
                lines += ["      " + "  ".join(f"{v:>12.5g}" for v in row) for row in self.covariances[k]]
            else:
                kernel_sd = np.sqrt(np.diag(np.atleast_2d(self.kdes[k].covariance)))
                lines.append(f"  {name}: bandwidth factor {self.kdes[k].factor:.4f}; kernel sd "
                             + ", ".join(f"{col} {sd:.4f}" for col, sd in zip(self.features, kernel_sd)))
        return lines


def build_stem(cfg: Config) -> str:
    """
    Output name from the settings, e.g.
    L5_idealised_kde-bw0.5_Adelie-Chinstrap-Gentoo_bl-bd_confidence or
    L5_idealised_gaussian_Adelie-Gentoo_bl_blend-s0.6_marked-40-46.5_minimal.
    """
    model = cfg.density_model
    if model == "kde":
        model += "-scott" if cfg.kde_bandwidth is None else f"-bw{cfg.kde_bandwidth:g}"
    parts = ["L5_idealised", model, "-".join(cfg.classes),
             "-".join(FEATURE_CODES[col] for col in cfg.features)]
    parts += toggle_suffixes(cfg)
    parts += map_mode_suffix(cfg.map_mode, cfg.blend_strength)
    if cfg.show_equal_prior_boundary and len(cfg.features) == 1:
        parts.append("equalpriors")
    parts += marked_points_suffix(check_config(cfg))
    if cfg.minimal:
        parts.append("minimal")
    return "_".join(parts)


def toggle_suffixes(cfg: Config) -> list:
    """
    Stem parts for the display toggles that are off their default (True):
    ["boundaries"] when only the boundaries are drawn, otherwise one
    "no<element>" per element switched off.
    """
    off = [name for name, shown in (("data", cfg.show_data), ("regions", cfg.show_regions),
                                    ("curves", cfg.show_curves), ("boundaries", cfg.show_boundaries))
           if not shown]
    if off == ["data", "regions", "curves"]:
        return ["boundaries"]
    return [f"no{name}" for name in off]


def drawn_elements(cfg: Config) -> list:
    """Names of the elements this figure draws, for the report."""
    p = len(cfg.features)
    elements = []
    if cfg.show_data:
        elements.append("penguins (" + ("points" if p == 2 else "rug") + ")")
    if cfg.show_regions and cfg.map_mode == "posterior_blend":
        elements.append("posterior blend (sum_k P(k | x) x class colour, in linear light; "
                        f"strength {cfg.blend_strength:g})")
    elif cfg.show_regions:
        elements.append("winning-class regions" + (" (confidence map)" if cfg.map_mode == "confidence" else ""))
    if cfg.show_curves and p == 1:
        elements.append("prior x density curves")
    if cfg.show_boundaries:
        elements.append("decision boundaries")
    if cfg.show_equal_prior_boundary and p == 1:
        elements.append("equal-prior boundaries")
    if cfg.marked_points:
        elements.append(f"{len(cfg.marked_points)} marked point(s)")
    return elements


def class_handles(cfg: Config, colors) -> list:
    """
    Legend handles for the classes, styled after what is drawn in the class
    colours (curve, point, or shaded region); none if nothing is.
    """
    p = len(cfg.features)
    if cfg.show_curves and p == 1:
        return [Line2D([], [], color=c, lw=CURVE_LW) for c in colors]
    if cfg.show_data:
        return [Line2D([], [], marker="o", ls="", color=c, markersize=7) for c in colors]
    if cfg.show_regions:
        return [Line2D([], [], marker="s", ls="", color=c, markersize=9, alpha=0.5) for c in colors]
    return []


def common_density_top(cfg: Config) -> float:
    """
    Top of the p = 1 density axis, common to every K = 2 and K = 3 figure
    with this feature and density model: the largest pi_k f_k(x) over the
    axis range among the models fitted on each species pair and on all three
    species, times DENSITY_HEADROOM.
    """
    data = load_penguins(verbose=False)
    (xlim,) = feature_axis_limits(cfg.features)
    grid = np.linspace(*xlim, cfg.n_grid_plot_1d)[:, None]
    largest = 0.0
    for size in (2, 3):
        for classes in combinations(SPECIES, size):
            subset = select_classes(data, classes, verbose=False)
            model = ClassDensityModel(subset, list(classes), cfg.features, cfg.density_model,
                                      cfg.kde_bandwidth)
            largest = max(largest, float(np.exp(model.log_weighted_densities(grid)).max()))
    return DENSITY_HEADROOM * largest


def bayes_error_on_grid(model: ClassDensityModel, df, cfg: Config) -> tuple:
    """
    (model Bayes error rate, integral of sum_k pi_k f_k) on a regular grid
    covering the data range extended by INTEGRAL_MARGIN_SD times the largest
    class standard deviation, for each feature; trapezoidal rule.
    """
    axes = []
    n_grid = cfg.n_grid_integral_1d if len(cfg.features) == 1 else cfg.n_grid_integral_2d
    for j, col in enumerate(cfg.features):
        margin = INTEGRAL_MARGIN_SD * model.class_sd[:, j].max()
        axes.append(np.linspace(df[col].min() - margin, df[col].max() + margin, n_grid))
    if len(axes) == 1:
        weighted = np.exp(model.log_weighted_densities(axes[0][:, None]))
        integrate = lambda values: np.trapezoid(values, axes[0])
    else:
        xx, yy = np.meshgrid(*axes)
        points = np.column_stack([xx.ravel(), yy.ravel()])
        weighted = np.exp(model.log_weighted_densities(points))
        integrate = lambda values: np.trapezoid(np.trapezoid(values.reshape(xx.shape), axes[0], axis=1), axes[1])
    return 1.0 - integrate(weighted.max(axis=1)), integrate(weighted.sum(axis=1))


def legend_title(cfg: Config) -> str:
    return f"illustrative: fitted {'Gaussian' if cfg.density_model == 'gaussian' else 'KDE'} model"


def plot_2d(ax, model, cfg: Config, df, colors) -> None:
    """p = 2 view: regions over the full axis range, boundaries, the penguins."""
    xlim, ylim = feature_axis_limits(cfg.features)
    xx, yy, points = grid_2d(xlim, ylim, cfg.n_grid_plot_2d)
    log_scores = model.log_weighted_densities(points)
    confidence, rgb = map_colouring(cfg.map_mode, softmax(log_scores, axis=1), colors, cfg.blend_strength)
    draw_regions_2d(ax, xx, yy, log_scores, colors, confidence=confidence,
                    show_regions=cfg.show_regions, show_boundaries=cfg.show_boundaries, rgb=rgb)
    if cfg.show_data:
        scatter_2d(ax, df, cfg.features, colors, train_marker_kwargs=cfg.train_marker_kwargs)
    draw_marked_points(ax, check_config(cfg))
    set_feature_axes(ax, cfg.features)
    if not cfg.minimal:
        symbols = feature_symbols(2)
        ax.set_xlabel(feature_label(cfg.features[0], symbols[0]))
        ax.set_ylabel(feature_label(cfg.features[1], symbols[1]))
        handles = class_handles(cfg, colors)
        legend_above(ax, handles, cfg.classes if handles else [], title=legend_title(cfg))


def plot_1d(ax, model, cfg: Config, df, colors) -> tuple:
    """
    p = 1 view: pi_k f_k(x) curves on a common vertical axis, regions,
    boundaries, rug. Returns (boundaries, equal-prior boundaries or None,
    axis top).
    """
    feature = cfg.features[0]
    (xlim,) = feature_axis_limits([feature])
    x = np.linspace(*xlim, cfg.n_grid_plot_1d)
    log_scores = model.log_weighted_densities(x[:, None])
    weighted = np.exp(log_scores)
    top = common_density_top(cfg)
    rows, ylim = curve_axis(ax, top)
    confidence, rgb = map_colouring(cfg.map_mode, softmax(log_scores, axis=1), colors, cfg.blend_strength)
    boundaries = draw_regions_1d(ax, x, log_scores, colors, ylim, confidence=confidence,
                                 show_regions=cfg.show_regions, show_boundaries=cfg.show_boundaries,
                                 rgb=rgb)
    equal_boundaries = None
    if cfg.show_equal_prior_boundary:
        # Same rule with pi_k = 1/K: compare log f_k(x) alone.
        equal_boundaries = boundaries_1d(x, log_scores - np.log(model.priors))
        for position, _, _ in equal_boundaries:
            ax.axvline(position, **EQUAL_PRIOR_KWARGS)
    if cfg.show_curves:
        for k, color in enumerate(colors):
            ax.plot(x, weighted[:, k], color=color, lw=CURVE_LW, zorder=3)
    if cfg.show_data:
        draw_rug(ax, df, feature, colors, rows)
    # Marked points on the zero line of the density axis.
    draw_marked_points(ax, check_config(cfg))
    set_feature_axes(ax, [feature])
    if not cfg.minimal:
        ax.set_xlabel(feature_label(feature, feature_symbols(1)[0]))
        ax.set_ylabel(f"prior × density (1/{FEATURE_NAMES[feature][1]})")
        handles = class_handles(cfg, colors)
        labels = list(cfg.classes) if handles else []
        if cfg.show_equal_prior_boundary:
            handles.append(Line2D([], [], **{k: v for k, v in EQUAL_PRIOR_KWARGS.items() if k != "zorder"}))
            labels.append("equal priors")
        legend_above(ax, handles, labels, title=legend_title(cfg))
    return boundaries, equal_boundaries, top


def format_report(cfg: Config, model, df, boundaries, equal_boundaries, density_top) -> str:
    symbols = feature_symbols(len(cfg.features))
    lines = [
        "=== L5 idealised Bayes classifier (ILLUSTRATIVE: the Bayes rule of a fitted model, "
        "not of the true distributions) ===",
        "  classes        : " + ", ".join(f"{name} (k = {k})" for k, name in enumerate(cfg.classes)),
        "  features       : " + ", ".join(f"{s} = {col}" for s, col in zip(symbols, cfg.features)),
        f"  density_model  : {cfg.density_model}",
    ]
    if cfg.density_model == "kde":
        lines.append("  kde_bandwidth  : " + ("Scott's rule" if cfg.kde_bandwidth is None
                                              else f"{cfg.kde_bandwidth:g}"))
    lines.append(f"  fitted on      : all {len(df)} penguins of these species")
    lines.append(f"  minimal        : {'on (no axis labels, no legend, no illustrative label)' if cfg.minimal else 'off'}")
    lines.append("  drawn          : " + (", ".join(drawn_elements(cfg)) or "nothing but the axes"))
    if cfg.show_boundaries or (cfg.show_equal_prior_boundary and len(cfg.features) == 1):
        lines.append("  boundaries     : the Bayes rule of the model fitted on the penguin data above "
                     "(illustrative), drawn" + ("" if cfg.show_data else " without the penguins"))
    if cfg.map_mode != "regions" and not cfg.show_regions:
        lines.append(f"  note           : map_mode = {cfg.map_mode!r} has no effect without show_regions")
    if not cfg.show_curves and len(cfg.features) == 2:
        lines.append("  note           : show_curves has no effect at p = 2")
    lines.append(f"  figure         : PDF, {figure_size_text(cfg.minimal, cfg.plot_side_cm)}")
    if density_top is not None:
        lines.append(f"  density axis   : 0 to {density_top:.5g} (common to all K = 2 and K = 3 figures "
                     "with this feature and density model)")
    lines.append("  --- fitted model ---")
    lines += model.parameter_lines()
    if boundaries is not None:
        lines.append("  boundaries along x: " + ("none in the plotted range" if not boundaries else
                     ", ".join(f"{pos:.3f} ({cfg.classes[a]} | {cfg.classes[b]})"
                               for pos, a, b in boundaries)))
    if equal_boundaries is not None:
        lines.append("  boundaries with equal priors: " + ("none in the plotted range"
                     if not equal_boundaries else
                     ", ".join(f"{pos:.3f} ({cfg.classes[a]} | {cfg.classes[b]})"
                               for pos, a, b in equal_boundaries)))
    elif cfg.show_equal_prior_boundary:
        lines.append("  show_equal_prior_boundary: ignored at p = 2 (p = 1 only)")

    model_error, total_mass = bayes_error_on_grid(model, df, cfg)
    X = df[cfg.features].to_numpy(dtype=float)
    true = df[CLASS_COL].to_numpy()
    predicted = np.argmax(model.log_weighted_densities(X), axis=1)
    majority = int(np.argmax(model.counts))
    lines += [
        "  --- error rates of this rule ---",
        f"  model Bayes error rate (1 - integral of max_k pi_k f_k): {model_error:.4f}",
        f"    grid check, integral of sum_k pi_k f_k (should be 1): {total_mass:.6f}",
        f"  empirical error rate on the {len(df)} penguins: {error_rate(true, predicted):.4f}",
        f"  baseline, always {cfg.classes[majority]}: "
        f"{error_rate(true, np.full(len(true), majority)):.4f}",
    ]
    lines += marked_point_report(cfg, model)
    return "\n".join(lines)


def marked_point_report(cfg: Config, model) -> list:
    """
    Report lines for the marked points (src/plotting.py's marked_point_lines()):
    P(k | x), pi_k f_k(x) and their sum, the marginal density of the model at x.
    """
    points = check_config(cfg)
    if not points:
        return []
    model_name = "Gaussian" if cfg.density_model == "gaussian" else "KDE"
    log_scores = model.log_weighted_densities(np.array(points))
    source = (f"the fitted {model_name} model (density_model = {cfg.density_model!r}), "
              "NOT of the true class distributions")
    return marked_point_lines(points, cfg.classes, cfg.features, softmax(log_scores, axis=1),
                              np.argmax(log_scores, axis=1), source, weighted=np.exp(log_scores))


def make_figure(cfg: Config) -> None:
    """One figure and its report, for the settings in cfg."""
    p = check_view(check_features(cfg.features))
    check_config(cfg)
    df = select_classes(load_penguins(), cfg.classes)
    model = ClassDensityModel(df, cfg.classes, cfg.features, cfg.density_model, cfg.kde_bandwidth)
    colors = class_colors(cfg.classes)

    fig, ax = new_lecture_figure(cfg.minimal, cfg.plot_side_cm)
    boundaries = equal_boundaries = density_top = None
    if p == 2:
        if cfg.show_equal_prior_boundary:
            print("note: show_equal_prior_boundary is ignored at p = 2 (p = 1 only)")
        plot_2d(ax, model, cfg, df, colors)
    else:
        boundaries, equal_boundaries, density_top = plot_1d(ax, model, cfg, df, colors)

    stem = build_stem(cfg)
    save_pdf(fig, cfg.out_dir, stem)
    report = format_report(cfg, model, df, boundaries, equal_boundaries, density_top)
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
