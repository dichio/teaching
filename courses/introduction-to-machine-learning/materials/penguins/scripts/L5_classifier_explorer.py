"""
Lecture 5, slides 27-28 and 32-33 (and Lecture 6, slides 5, 15-16, 28-29;
Lecture 7, slides 3 and 5): a classification explorer on the penguins.
One figure per FIGURE_SET entry (each overrides CONFIG): 2 or 3 penguin
species (one class each), 1 or 2 features, a method and its settings.

Slide figures (the default FIGURE_SET makes exactly these; all on bill
length x bill depth, trained on all the penguins, minimal: no labels or
legend, tick numbers kept; results/, PDF, with a report each):
    L5_explorer_logistic_Adelie-Chinstrap_bl-bd_trainall_noregions_noboundaries_minimal
        L5 slide 27: the two species, points only
    L5_explorer_logistic_Adelie-Chinstrap_bl-bd_trainall_confidence_minimal
        L5 slide 28, L6 slide 5: logistic regression, confidence map
    L5_explorer_lda_Adelie-Chinstrap-Gentoo_bl-bd_trainall_priors-empirical_noregions_noboundaries_minimal
        L5 slide 32: the three species, points only
    L5_explorer_logistic_Adelie-Chinstrap-Gentoo_bl-bd_trainall_confidence_minimal
        L5 slide 33, L6 slides 28-29, L7 slide 5: multinomial logistic regression
    L5_explorer_lda_Adelie-Chinstrap_bl-bd_trainall_priors-empirical_overlay_confidence_minimal
        L6 slide 15: LDA, two species, means and ellipses
    L5_explorer_lda_Adelie-Chinstrap-Gentoo_bl-bd_trainall_priors-empirical_overlay_confidence_minimal
        L6 slide 16, L7 slide 3: LDA, three species
Run: python materials/penguins/scripts/L5_classifier_explorer.py (from any
working directory); edit CONFIG / FIGURE_SET for other figures.

Methods (penguins/src/models.py): "logistic" (logistic regression,
unpenalised, binary for K = 2 and multinomial for K = 3), "lda", "qda",
"naive_bayes" (Gaussian). The class model, the posterior probabilities
P(class k | x) and the priors pi_k are those of models.py. Covariance
normalisation (also in the report): none for logistic regression, 1/(n - K)
pooled for LDA, 1/(n_k - 1) per class for QDA and naive Bayes.

Scatter-only mode, method = None: the data of the chosen classes, all of
them (no split, no model), in the class colours with each class count in
the legend; at p = 1, one row of points per class. The report gives the
class counts and shares. train_fraction, priors, threshold, random_seed,
show_test, the display toggles, map_mode and marked_points have no effect
in this mode. It is kept as it was, as a shortcut for a data-only figure;
the other way to get one, with a method and show_data alone (below),
draws the training penguins of the split on the usual axes of that view
(at p = 1, the posterior axis with the rug below 0).

Figure, p = 2 features (x_1, x_2):
    training points filled (test points hollow, with show_test), the
    predicted class shaded over the whole plot area, the decision
    boundaries as black lines; with show_overlay, for the generative
    methods, the fitted class means (X) and the ellipses at 1 and 2
    standard deviations of each class Gaussian (one shared shape for LDA,
    one per class for QDA, axis-aligned for naive Bayes).
Figure, p = 1 feature (x):
    the posterior probability of each class along x (solid curves, axis
    from 0 to 1), the predicted class shaded along x, the boundaries as
    black vertical lines, and the points as a rug in a band below 0 (one
    row per class; test points hollow, with show_test); with show_overlay,
    for the generative methods, the fitted prior-weighted class densities
    pi_k f_k(x) (dashed, right axis). The right axis has the same top in
    every K = 2 and K = 3 run with the same feature, train_fraction and
    random_seed: common_density_top() fits the three generative methods,
    with both prior options, on every pair of species and on all three,
    and takes the largest pi_k f_k(x) over the axis range, plus 5%.
show_overlay does nothing for logistic regression (no class densities);
the report says so when a display setting is off its default (below).

Display toggles (Config), with the names and meaning of
L5_bayes_idealised.py, each True by default (the full figure above):
    show_data              the training penguins: points at p = 2, rug at
                           p = 1 (show_test, separately, adds the test
                           penguins, hollow, when there are any);
    show_regions           the shaded predicted-class regions (at p = 1,
                           the shaded intervals along x);
    show_boundaries        the black decision boundaries;
    show_posterior_curves  p = 1 only: the posterior curves (no effect at
                           p = 2).
A data-only figure is show_data alone (show_overlay off too for the
generative methods); boundaries alone give the boundary lines on the usual
axes, still those of the model fitted on the training split, which the
report says. The class legend lists the classes only when something is
drawn in the class colours.

Map colouring (map_mode), the shading drawn with show_regions, from the
posteriors P(k | x) of the FITTED classifier (any method), as in
L5_bayes_idealised.py (the code is shared, in src/plotting.py):
    "regions"          the predicted class in its colour at a flat strength
                       (the default);
    "confidence"       the predicted class, with a strength following the
                       largest posterior: white where the classes are
                       equally likely (posterior 1/K), strongest where one
                       class is certain;
    "posterior_blend"  the colour sum_k P(k | x) colour_k, averaged in
                       linear light and mixed with white at blend_strength
                       (0 = white, 1 = the full blend).
The black boundaries stay on top in every mode. With a threshold (K = 2),
the predicted class and the boundaries follow the threshold rule while the
colours follow the posteriors; the report notes it.

Marked points (marked_points): points in the feature units, one per
marker, drawn as small white discs with a black outline, with no text (at
p = 1 on the zero line of the posterior axis). For each, the report gives
P(k | x) and the predicted class of the model fitted on the training split,
and, for the generative methods, pi_k f_k(x) and their sum, the model's
marginal density at x (as in L5_bayes_idealised.py).

Output names: a setting off its default adds a suffix before "_minimal":
"_nodata", "_noregions", "_noboundaries", "_nocurves" (p = 1 only), or
"_boundaries" when only the boundaries are drawn; "_confidence" or
"_blend-s<blend_strength>" for the map mode (with show_regions only: it
has no effect otherwise); "_marked-<points>", e.g. "_marked-39x19-43x17.5"
(coordinates joined by "x", points by "-"). The report then also lists the
elements drawn, notes the settings that have no effect, and says that the
map colours and the marked-point values come from the model fitted on the
training split. With every display setting at its default, the report is
as before.

Layout (src/plotting.py): a square plot area of side PLOT_SIDE_CM, the
same physical size in every figure, on a canvas with fixed margins: one
set for full figures (labels and legend), a tighter one for minimal
figures (tick numbers only). The same limits and ticks for a feature in
every figure (computed from all three species), whatever is drawn. With
minimal = True the figure has no axis labels and no legend, only the
spines and the tick marks with their numbers, on the smaller canvas; the
plot area has the same size, so the two versions overlay exactly when
aligned on it, and the stem gets a "_minimal" suffix.

Output: out_dir/<stem>.pdf (figure, PDF only) and out_dir/<stem>.txt
(report: the settings, the fitted parameters, the train and test error
rates and confusion matrices, the baseline that always predicts the
majority class of the training data, the marked points if any; at p = 1,
QDA and naive Bayes are the same model, and the report says so). The stem
is built from the settings (build_stem()), so runs with different settings
do not overwrite each other. Randomness: only the train/test split, seeded
by random_seed.

Notation: the class-label symbol and the density symbol (f_k, as in ESL;
Bishop writes p(x | C_k)) are not fixed in docs/notations.md. The figure
uses words for them ("posterior probability", "prior × density"); the
feature symbols x, x_1, x_2 follow docs/notations.md.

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

# Make materials/ importable (for common/ and penguins/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import apply_style, save_pdf  # noqa: E402
from penguins.src.data import (  # noqa: E402
    CLASS_COL, RESULTS_DIR, SPECIES, load_penguins, select_classes, split_train_test,
)
from penguins.src.models import (  # noqa: E402
    GENERATIVE_METHODS, METHOD_NAMES, PRIOR_OPTIONS, error_rate, fit_classifier,
    format_confusion_matrix, format_parameters,
)
from penguins.src.plotting import (  # noqa: E402
    check_config, figure_size_text,
    FEATURE_NAMES, PLOT_SIDE_CM, POSTERIOR_TICKS, POSTERIOR_TOP, canvas_size_cm, check_map_mode,
    check_marked_points, check_view, class_colors, curve_axis, draw_marked_points,
    draw_means_and_ellipses, draw_regions_1d, draw_regions_2d, draw_rug, feature_axis_limits,
    feature_label, feature_symbols, grid_2d, legend_above, map_colouring, map_mode_suffix,
    marked_point_lines, marked_points_suffix, new_lecture_figure, scatter_2d,
    set_feature_axes,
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
    # "logistic", "lda", "qda", "naive_bayes", or None for scatter only (no model).
    method: str | None = "lda"
    train_fraction: float = 1.0       # in (0, 1]; 1.0 = fit on all data, no test set
    priors: str = "empirical"         # "empirical" or "equal"; not used by "logistic"
    # K = 2 only: assign classes[1] when its posterior is >= threshold.
    # None = the class with the largest posterior (same as 0.5 for K = 2).
    threshold: float | None = None
    random_seed: int = 24092026       # drives the train/test split
    # Display toggles (True = drawn); the defaults give the full figure.
    show_data: bool = True            # the training penguins: points (p = 2), rug (p = 1)
    show_test: bool = False           # also draw the test points (hollow)
    show_regions: bool = True         # shaded predicted-class regions (p = 2) / intervals (p = 1)
    show_boundaries: bool = True      # black decision boundaries
    show_posterior_curves: bool = False    # p = 1 only: the posterior curves P(k | x)
    show_overlay: bool = True         # generative methods: means/ellipses (p = 2), densities (p = 1)
    # Colour of the input-space map (drawn with show_regions), from the
    # posteriors of the fitted classifier:
    #   "regions"          predicted class in its colour, flat strength;
    #   "confidence"       predicted class, strength following the largest posterior;
    #   "posterior_blend"  sum_k P(k | x) colour_k, blended in linear light.
    map_mode: str = "confidence"
    blend_strength: float = 0.6       # posterior_blend only: 0 = white, 1 = the full blended colour
    # Points to mark, in the feature units, one per marker: (x,) or x at
    # p = 1, (x_1, x_2) at p = 2. The report gives their posteriors (and,
    # for the generative methods, prior x densities). Empty = none.
    marked_points: list = field(default_factory=list)
    minimal: bool = True             # no axis labels, no legend (ticks and numbers stay)
    n_grid_2d: int = 400              # mesh points per axis for the shaded regions (p = 2)
    n_grid_1d: int = 2000             # grid points for the curves (p = 1)
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The figures made by main(): each entry overrides CONFIG for one figure.
# Default: exactly the slide figures (see the docstring).
_AC = ["Adelie", "Chinstrap"]
FIGURE_SET = [
    dict(method="logistic", classes=_AC, show_regions=False, show_boundaries=False),   # L5 s27
    dict(method="logistic", classes=_AC),                                               # L5 s28, L6 s5
    dict(method="lda", show_regions=False, show_boundaries=False, show_overlay=False),  # L5 s32
    dict(method="logistic"),                                                            # L5 s33, L6 s28-29, L7 s5
    dict(method="lda", classes=_AC),                                                    # L6 s15
    dict(method="lda"),                                                                 # L6 s16, L7 s3
]

# Short codes of the features in output names.
FEATURE_CODES = {"bill_length_mm": "bl", "bill_depth_mm": "bd",
                 "flipper_length_mm": "fl", "body_mass_g": "bm"}
POSTERIOR_LW = 2.0
DENSITY_LINE_KWARGS = dict(ls="--", lw=1.5)
DENSITY_HEADROOM = 1.05


def build_stem(cfg: Config) -> str:
    """
    Output name from the settings, e.g.
    L5_explorer_lda_Adelie-Chinstrap_bl-bd_train0.7-seed24092026_priors-empirical_overlay.
    Settings that have no effect in a run (priors for logistic regression,
    the seed without a test split, the overlay for logistic regression, the
    posterior curves at p = 2, map_mode without show_regions) are left out.
    Then the display toggles off their default (toggle_suffixes()), the map
    mode ("_confidence" or "_blend-s<blend_strength>"), the marked points
    (e.g. "_marked-39x19-43x17.5") and "_minimal" for the minimal version.
    """
    parts = ["L5_explorer", cfg.method or "scatter", "-".join(cfg.classes),
             "-".join(FEATURE_CODES[col] for col in cfg.features)]
    if cfg.method is not None:
        parts.append("trainall" if cfg.train_fraction == 1.0
                     else f"train{cfg.train_fraction:g}-seed{cfg.random_seed}")
        if cfg.method in GENERATIVE_METHODS:
            parts.append(f"priors-{cfg.priors}")
        if cfg.threshold is not None:
            parts.append(f"thr{cfg.threshold:g}")
        if cfg.show_test and cfg.train_fraction < 1.0:
            parts.append("test")
        if overlay_drawn(cfg):
            parts.append("overlay")
        parts += toggle_suffixes(cfg)
        if cfg.show_regions:
            parts += map_mode_suffix(cfg.map_mode, cfg.blend_strength)
        parts += marked_points_suffix(check_config(cfg))
    if cfg.minimal:
        parts.append("minimal")
    return "_".join(parts)


def toggle_suffixes(cfg: Config) -> list:
    """
    Stem parts for the display toggles that are off their default (True),
    as in L5_bayes_idealised.py: ["boundaries"] when the boundaries are the
    only element on (data, regions and, at p = 1, posterior curves off),
    otherwise one "no<element>" per element switched off. The posterior
    curves count only at p = 1; show_overlay has its own "_overlay".
    """
    toggles = [("data", cfg.show_data), ("regions", cfg.show_regions)]
    if len(cfg.features) == 1:
        toggles.append(("curves", cfg.show_posterior_curves))
    toggles.append(("boundaries", cfg.show_boundaries))
    off = [name for name, shown in toggles if not shown]
    if cfg.show_boundaries and len(off) == len(toggles) - 1:
        return ["boundaries"]
    return [f"no{name}" for name in off]


def overlay_drawn(cfg: Config) -> bool:
    """show_overlay has an effect only for the generative methods."""
    return cfg.show_overlay and cfg.method in GENERATIVE_METHODS


def display_is_default(cfg: Config) -> bool:
    """True if every display toggle, map_mode and marked_points is at its default."""
    return (cfg.show_data and cfg.show_regions and cfg.show_boundaries and cfg.show_posterior_curves
            and cfg.map_mode == "regions" and not cfg.marked_points)


def drawn_elements(cfg: Config, test_df) -> list:
    """Names of the elements this figure draws, for the report."""
    p = len(cfg.features)
    view = "points" if p == 2 else "rug"
    elements = []
    if cfg.show_data:
        elements.append(f"training penguins ({view})")
    if cfg.show_test and test_df is not None:
        elements.append(f"test penguins (hollow, {view})")
    if cfg.show_regions and cfg.map_mode == "posterior_blend":
        elements.append("posterior blend (sum_k P(k | x) x class colour, in linear light; "
                        f"strength {cfg.blend_strength:g})")
    elif cfg.show_regions:
        elements.append("predicted-class " + ("regions" if p == 2 else "intervals")
                        + (" (confidence map)" if cfg.map_mode == "confidence" else ""))
    if cfg.show_posterior_curves and p == 1:
        elements.append("posterior curves")
    if cfg.show_boundaries:
        elements.append("decision boundaries")
    if overlay_drawn(cfg):
        elements.append("class means and 1, 2 sd ellipses" if p == 2 else "prior x density curves")
    if cfg.marked_points:
        elements.append(f"{len(cfg.marked_points)} marked point(s)")
    return elements


def display_lines(cfg: Config, fitted, test_df) -> list:
    """
    Report lines on what is drawn. Only when a display setting is off its
    default, so the reports of the default figures stay as they were.
    """
    if display_is_default(cfg):
        return []
    source = f"the model fitted on the training split (n = {fitted.n_train})"
    lines = ["  drawn          : " + (", ".join(drawn_elements(cfg, test_df)) or "nothing but the axes")]
    if cfg.show_boundaries:
        lines.append(f"  boundaries     : the decision rule of {source}, drawn"
                     + ("" if cfg.show_data else " without the training penguins"))
    if cfg.show_regions and cfg.map_mode != "regions":
        lines.append(f"  map colours    : the posteriors P(k | x) of {source}")
        if cfg.threshold is not None:
            lines.append("  note           : with a threshold, the predicted class and the boundaries "
                         "follow the threshold rule, the map colours the posteriors")
    if cfg.map_mode != "regions" and not cfg.show_regions:
        lines.append(f"  note           : map_mode = {cfg.map_mode!r} has no effect without show_regions")
    if not cfg.show_posterior_curves and len(cfg.features) == 2:
        lines.append("  note           : show_posterior_curves has no effect at p = 2")
    if cfg.show_overlay and not overlay_drawn(cfg):
        lines.append("  note           : show_overlay has no effect for logistic regression "
                     "(no class densities)")
    return lines


def common_density_top(feature: str, cfg: Config) -> float:
    """
    Top of the p = 1 density axis, common to every K = 2 and K = 3 run with
    this feature, train_fraction and random_seed: the largest pi_k f_k(x)
    over the axis range among the three generative methods, both prior
    options and all species pairs and the triple, times DENSITY_HEADROOM.
    """
    data = load_penguins(verbose=False)
    (xlim,) = feature_axis_limits([feature])
    grid = np.linspace(*xlim, cfg.n_grid_1d)[:, None]
    largest = 0.0
    for size in (2, 3):
        for classes in combinations(SPECIES, size):
            subset = select_classes(data, classes, verbose=False)
            train_df, _ = split_train_test(subset, cfg.train_fraction, cfg.random_seed)
            for method in GENERATIVE_METHODS:
                for priors in PRIOR_OPTIONS:
                    fitted = fit_classifier(method, train_df, list(classes), [feature], priors=priors)
                    largest = max(largest, float(fitted.weighted_densities(grid).max()))
    return DENSITY_HEADROOM * largest


def map_arguments(fitted, grid: np.ndarray, cfg: Config, colors) -> dict:
    """
    Keyword arguments of draw_regions_2d() / draw_regions_1d(): what to
    draw, and the map colouring (map_mode) from the fitted posteriors at
    the grid points.
    """
    confidence = rgb = None
    if cfg.show_regions and cfg.map_mode != "regions":
        confidence, rgb = map_colouring(cfg.map_mode, fitted.predict_proba(grid), colors,
                                        cfg.blend_strength)
    return dict(confidence=confidence, rgb=rgb, show_regions=cfg.show_regions,
                show_boundaries=cfg.show_boundaries)


def class_handles(cfg: Config, test_df, colors) -> list:
    """
    Legend handles for the classes, styled after what is drawn in the class
    colours (posterior curve, point, density curve, mean, or shaded region);
    none if nothing is.
    """
    p = len(cfg.features)
    if cfg.show_posterior_curves and p == 1:
        return [Line2D([], [], color=c, lw=POSTERIOR_LW) for c in colors]
    if cfg.show_data:
        return [Line2D([], [], marker="o", ls="", color=c, markersize=7) for c in colors]
    if cfg.show_test and test_df is not None:
        return [Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=c,
                       markersize=7) for c in colors]
    if overlay_drawn(cfg):
        if p == 1:
            return [Line2D([], [], color=c, **DENSITY_LINE_KWARGS) for c in colors]
        return [Line2D([], [], marker="X", ls="", color=c, markeredgecolor="black", markersize=9)
                for c in colors]
    if cfg.show_regions:
        return [Line2D([], [], marker="s", ls="", color=c, markersize=9, alpha=0.5) for c in colors]
    return []


def plot_2d(ax, fitted, train_df, test_df, cfg: Config, colors, points) -> None:
    """
    p = 2 view: regions over the full axis range, boundaries, points,
    optional means and ellipses, marked points; each as the toggles say.
    """
    xlim, ylim = feature_axis_limits(cfg.features)
    xx, yy, grid = grid_2d(xlim, ylim, cfg.n_grid_2d)
    if cfg.show_regions or cfg.show_boundaries:
        draw_regions_2d(ax, xx, yy, fitted.decision_scores(grid), colors,
                        **map_arguments(fitted, grid, cfg, colors))
    if cfg.show_data:
        scatter_2d(ax, train_df, cfg.features, colors)
    if cfg.show_test and test_df is not None:
        scatter_2d(ax, test_df, cfg.features, colors, test=True)
    if overlay_drawn(cfg):
        draw_means_and_ellipses(ax, fitted.means, fitted.covariances, colors)
    draw_marked_points(ax, points)
    set_feature_axes(ax, cfg.features)
    if not cfg.minimal:
        symbols = feature_symbols(2)
        ax.set_xlabel(feature_label(cfg.features[0], symbols[0]))
        ax.set_ylabel(feature_label(cfg.features[1], symbols[1]))
        handles = class_handles(cfg, test_df, colors)
        if handles:
            legend_above(ax, handles, cfg.classes)


def plot_1d(ax, fitted, train_df, test_df, cfg: Config, colors, points) -> tuple:
    """
    p = 1 view: posterior curves, regions, boundaries, rug, optional
    densities, marked points; each as the toggles say. Returns
    (boundaries, drawn or not; density axis top or None).
    """
    feature = cfg.features[0]
    (xlim,) = feature_axis_limits([feature])
    x = np.linspace(*xlim, cfg.n_grid_1d)
    grid = x[:, None]
    rows, ylim = curve_axis(ax, POSTERIOR_TOP, POSTERIOR_TICKS)

    boundaries = draw_regions_1d(ax, x, fitted.decision_scores(grid), colors, ylim,
                                 **map_arguments(fitted, grid, cfg, colors))
    if cfg.show_posterior_curves:
        proba = fitted.predict_proba(grid)
        for k, color in enumerate(colors):
            # clip_on=False: the curves reach 0 and 1 exactly; keep their full line width.
            ax.plot(x, proba[:, k], color=color, lw=POSTERIOR_LW, zorder=3, clip_on=False)
    if cfg.show_data:
        draw_rug(ax, train_df, feature, colors, rows)
    if cfg.show_test and test_df is not None:
        draw_rug(ax, test_df, feature, colors, rows, test=True)
    # Marked points on the zero line of the posterior axis.
    draw_marked_points(ax, points)
    set_feature_axes(ax, [feature])
    ax.set_ylim(ylim)

    density_top = None
    if overlay_drawn(cfg):
        # Right axis for pi_k f_k(x): its 0 and top line up with the
        # posterior axis's 0 and 1; the top is common to all K (see docstring).
        density_top = common_density_top(feature, cfg)
        densities = fitted.weighted_densities(grid)
        density_ax = ax.twinx()
        for k, color in enumerate(colors):
            density_ax.plot(x, densities[:, k], color=color, zorder=3, **DENSITY_LINE_KWARGS)
        curve_axis(density_ax, density_top)
        density_ax.spines["top"].set_visible(False)
        if not cfg.minimal:
            density_ax.set_ylabel(f"prior × density (1/{FEATURE_NAMES[feature][1]})")

    if not cfg.minimal:
        ax.set_xlabel(feature_label(feature, feature_symbols(1)[0]))
        ax.set_ylabel("posterior probability")
        handles = class_handles(cfg, test_df, colors)
        if handles:
            legend_above(ax, handles, cfg.classes)
    return boundaries, density_top


def marked_point_report(cfg: Config, fitted, points) -> list:
    """
    Report lines for the marked points (src/plotting.py's
    marked_point_lines()): P(k | x) and the predicted class of the model
    fitted on the training split, and for the generative methods
    pi_k f_k(x) and their sum, the model's marginal density at x.
    """
    if not points:
        return []
    X = np.array(points)
    source = (f"the {METHOD_NAMES[cfg.method]} fitted on the training split "
              f"(n = {fitted.n_train}), NOT of the true class distributions")
    weighted = fitted.weighted_densities(X) if cfg.method in GENERATIVE_METHODS else None
    lines = marked_point_lines(points, cfg.classes, cfg.features, fitted.predict_proba(X),
                               fitted.predict(X), source, weighted=weighted)
    if cfg.threshold is not None:
        lines.append(f"  predicted class: threshold rule, {cfg.classes[1]} when its P(k | x) "
                     f">= {cfg.threshold:g}")
    return lines


def format_report(cfg: Config, fitted, train_df, test_df, boundaries, density_top, points) -> str:
    """Settings, what is drawn, fitted parameters, errors and baseline, marked points, as text."""
    symbols = feature_symbols(len(cfg.features))
    lines = [
        f"=== L5 classifier explorer: {METHOD_NAMES[cfg.method]} ===",
        "  classes        : " + ", ".join(f"{name} (k = {k})" for k, name in enumerate(cfg.classes)),
        "  features       : " + ", ".join(f"{s} = {col}" for s, col in zip(symbols, cfg.features)),
        f"  method         : {cfg.method}",
        "  priors         : " + (cfg.priors if cfg.method in GENERATIVE_METHODS
                                 else "does not apply (logistic regression)"),
        "  threshold      : " + ("none (largest posterior)" if cfg.threshold is None
                                 else f"{cfg.threshold:g} on the posterior of {cfg.classes[1]}"),
        f"  train_fraction : {cfg.train_fraction:g}",
        f"  random_seed    : {cfg.random_seed}" + ("  (not used: no split)" if cfg.train_fraction == 1.0 else ""),
        f"  n train / test : {len(train_df)} / {0 if test_df is None else len(test_df)}",
        f"  minimal        : {'on (no axis labels, no legend)' if cfg.minimal else 'off'}",
    ]
    lines += display_lines(cfg, fitted, test_df)
    lines.append(f"  figure         : PDF, {figure_size_text(cfg.minimal)}")
    if density_top is not None:
        lines.append(f"  density axis   : 0 to {density_top:.5g} (common to all K = 2 and K = 3 runs "
                     "with this feature and split)")
    lines.append("  --- fitted parameters ---")
    lines += format_parameters(fitted)
    if len(cfg.features) == 1 and cfg.method in ("qda", "naive_bayes"):
        lines.append("  note: with p = 1 feature, QDA and naive Bayes are the same model (one "
                     "Gaussian per class, each with its own variance), so they give identical "
                     "results; this is expected, not a bug.")

    # Baseline: always predict the most frequent class of the training data.
    train_counts = np.bincount(train_df[CLASS_COL], minlength=len(cfg.classes))
    majority = int(np.argmax(train_counts))
    lines.append("  --- errors ---")
    for name, part in [("train", train_df), ("test", test_df)]:
        if part is None:
            lines.append(f"  {name}: no test set (train_fraction = 1.0)")
            continue
        true = part[CLASS_COL].to_numpy()
        predicted = fitted.predict(part[cfg.features].to_numpy(dtype=float))
        lines.append(f"  {name} (n = {len(part)}): error rate {error_rate(true, predicted):.4f}"
                     f"   [baseline, always {cfg.classes[majority]}: "
                     f"{error_rate(true, np.full(len(true), majority)):.4f}]")
        lines += format_confusion_matrix(cfg.classes, true, predicted)
    if boundaries is not None:
        lines.append("  boundaries along x: " + ("none in the plotted range" if not boundaries else
                     ", ".join(f"{pos:.3f} ({cfg.classes[a]} | {cfg.classes[b]})"
                               for pos, a, b in boundaries)))
    lines += marked_point_report(cfg, fitted, points)
    return "\n".join(lines)


def plot_scatter_only(ax, data_df, cfg: Config, colors) -> None:
    """method = None: all points of the chosen classes, coloured by class, counts in the legend."""
    if len(cfg.features) == 2:
        scatter_2d(ax, data_df, cfg.features, colors)
        set_feature_axes(ax, cfg.features)
    else:
        # One row of points per class (class 0 on top), no vertical scale.
        rows = [2 - k for k in range(len(cfg.classes))]
        draw_rug(ax, data_df, cfg.features[0], colors, rows)
        set_feature_axes(ax, cfg.features)
        ax.set_ylim(-0.7, 2.7)          # room for three rows, whatever K
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    if not cfg.minimal:
        symbols = feature_symbols(len(cfg.features))
        ax.set_xlabel(feature_label(cfg.features[0], symbols[0]))
        if len(cfg.features) == 2:
            ax.set_ylabel(feature_label(cfg.features[1], symbols[1]))
        counts = [int((data_df[CLASS_COL] == k).sum()) for k in range(len(cfg.classes))]
        labels = [f"{name} ({count})" for name, count in zip(cfg.classes, counts)]
        handles = [Line2D([], [], marker="o", ls="", color=c, markersize=7) for c in colors]
        legend_above(ax, handles, labels)


def format_scatter_report(cfg: Config, data_df) -> str:
    """method = None: settings and class counts and shares, as text."""
    symbols = feature_symbols(len(cfg.features))
    n = len(data_df)
    lines = [
        "=== L5 classifier explorer: scatter only (no model) ===",
        "  classes  : " + ", ".join(f"{name} (k = {k})" for k, name in enumerate(cfg.classes)),
        "  features : " + ", ".join(f"{s} = {col}" for s, col in zip(symbols, cfg.features)),
        f"  n        : {n} (all penguins of these species; no split)",
        f"  minimal  : {'on (no axis labels, no legend)' if cfg.minimal else 'off'}",
        f"  figure   : PDF, {figure_size_text(cfg.minimal)}",
        "  counts and shares (empirical priors):",
    ]
    for k, name in enumerate(cfg.classes):
        count = int((data_df[CLASS_COL] == k).sum())
        lines.append(f"    {name:<10}: {count:>4}  ({count / n:.4f})")
    return "\n".join(lines)


def write_report(report: str, out_dir: Path, stem: str) -> None:
    """Print the report and write it to out_dir/<stem>.txt."""
    log = Report()
    log(report)
    log.write(out_dir / f"{stem}.txt")


def make_figure(cfg: Config) -> None:
    """One figure and its report, for the settings in cfg."""
    p = check_view(cfg.features)
    points = check_config(cfg)
    data_df = select_classes(load_penguins(), cfg.classes)
    colors = class_colors(cfg.classes)
    stem = build_stem(cfg)
    fig, ax = new_lecture_figure(cfg.minimal)

    if cfg.method is None:
        plot_scatter_only(ax, data_df, cfg, colors)
        save_pdf(fig, cfg.out_dir, stem)
        write_report(format_scatter_report(cfg, data_df), cfg.out_dir, stem)
        return

    train_df, test_df = split_train_test(data_df, cfg.train_fraction, cfg.random_seed)
    fitted = fit_classifier(cfg.method, train_df, cfg.classes, cfg.features,
                            priors=cfg.priors, threshold=cfg.threshold)
    boundaries = density_top = None
    if p == 2:
        plot_2d(ax, fitted, train_df, test_df, cfg, colors, points)
    else:
        boundaries, density_top = plot_1d(ax, fitted, train_df, test_df, cfg, colors, points)

    save_pdf(fig, cfg.out_dir, stem)
    write_report(format_report(cfg, fitted, train_df, test_df, boundaries, density_top, points),
                 cfg.out_dir, stem)


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """One figure per FIGURE_SET entry (CONFIG with the entry's fields overridden)."""
    apply_style()
    for overrides in figure_set:
        make_figure(replace(cfg, **overrides))
    plt.show()


if __name__ == "__main__":
    main()
