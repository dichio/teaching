"""
Shared matplotlib styling helper for the course's teaching scripts.

Centralizing this here means every script (data simulators, model-fitting
scripts, etc.) sizes figures in centimeters instead of each script
hardcoding its own inch-based figsize, and uses the same font sizes, so
all lecture figures look consistent with each other.

Usage: call apply_style() once, after the imports and before creating any
figure; create figures with new_figure() or new_figure_cm(), or with
new_figure_margins_cm() when the plot area must sit at fixed margins in cm
(so that several versions of a figure overlay exactly), or new_canvas()
when the variants of a figure have different margins around one plot area
(e.g. full and minimal). These helpers give a canvas of exactly the
requested size in cm under every backend (exact_size(): the macOS backend
would otherwise round it to whole screen pixels), so the figures are the
same whichever backend runs the script; do not create figures with
plt.figure() / plt.subplots() directly. Save them with
save_figure(), which keeps the output byte-stable across reruns, and check
with canvas_overflow() that nothing is clipped (save_pdf_png() writes a
PNG as well). Take qualitative colours
from PALETTE (and, for the Lecture 6 method comparisons, METHOD_COLORS;
for the Lecture 7 and 8 error curves, ERROR_COLORS). Decision maps (shaded class
regions with black boundaries) are drawn with draw_regions_2d().

Figures built up over several slides: save_pdf(fig, out_dir, stem,
minimal=True) removes every piece of text (strip_text()) and saves
<stem>_minimal.pdf on the same canvas, so it overlays the full version.
set_inv_k_axis() is the log axis of k-NN flexibility 1/k (runner L7_* and
L8_* scripts).

Lecture 9 (basis functions and regularisation; runner L9_age_* and the
penguins L9 scripts): ROLE_COLORS (a knob value is coloured by its role),
the styles of the error curves against a knob (KNOB_*), SCAFFOLD_KWARGS,
SEX_COLORS and SPECIES_MARKERS, WINNER_MARKER, draw_error_curves(),
penalty_axis() / draw_zero_penalty_points() (the log lambda axis with
lambda = 0 as a separate tick) and OverlayCheck.

Lecture 10 (PCA): PC_COLORS, PC_POINT_COLOR and PC_RECORDED_COLOR
(penguins L10_penguin_pca.py, fish L11_fish_pca.py); PC_KEPT_COLOR and
PC_ERROR_COLOR (the variance decomposition).

Lecture 11 (clustering): CLUSTER_COLORS and CLUSTER_COLOR_NAMES (penguins
L11_penguin_*.py).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import warnings
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter

# matplotlib's figsize is in inches; this is the cm -> inch conversion factor.
CM = 1 / 2.54

# Default figure size, in centimeters (width, height).
DEFAULT_FIGSIZE_CM = (14.0, 9.0)

# Font sizes (pt), large enough to read on a projected slide at the figure
# sizes used in the course (12 x 8 cm for most 2D figures).
TICK_FONTSIZE = 14     # tick labels; also legends and any other text
LABEL_FONTSIZE = 16    # axis labels and titles

# Shared qualitative palette (hex), keyed by hue rather than by meaning, so
# each example maps its own classes onto it (the penguins species colours
# are SPECIES_COLORS below). Brown, teal and orange are the colours already
# used in the runner and paris_trees examples; purple is the Chinstrap
# colour of penguins/scripts/L2_penguins.py.
#
# Colour-vision-deficiency check: Machado et al. (2009)
# simulation at full severity, CIEDE2000 colour difference between every
# pair of full-strength colours on white. Smallest difference per type:
#   protanopia   24.7 (teal-orange)
#   deuteranopia 18.3 (purple-teal)
#   tritanopia   15.7 (purple-brown)
# All pairs stay distinguishable as points and lines. Two weak spots:
#   - pale tints (purple and brown at alpha 0.25 over white, as in
#     region shading) differ by only 4.2 under tritanopia, so always draw
#     the decision boundary as a line as well;
#   - teal is almost indistinguishable from mid grey (#929292) under
#     protanopia and deuteranopia (6.3 and 3.0): don't pair them.
PALETTE = {
    "purple": "#bf5cca",
    "brown": "#8B5E3C",
    "teal": "#44AA99",
    "orange": "#F1A226",
}

# One colour per penguin species: the single place every penguins figure
# takes its class colours from.
#
# Colour-vision-deficiency check, same method as above
# (Machado et al. 2009, full severity; CIEDE2000 difference, < 10 = hard
# to tell apart):
#   points and lines (full colour on white): all pairs distinguishable;
#     smallest: Adelie-Chinstrap 16.2 (tritanopia), Chinstrap-Gentoo 19.3
#     (deuteranopia), 20.3 (protanopia).
#   region tints at 25% strength (flat shading), HARD to tell apart:
#     Chinstrap-Gentoo 4.9 (deuteranopia) and 8.1 (protanopia),
#     Adelie-Chinstrap 6.3 (tritanopia). Hence the decision boundaries are
#     always drawn as black lines too.
#   region tints at 60% strength (strongest confidence-map shading):
#     borderline, Chinstrap-Gentoo 10.7 (deuteranopia), Adelie-Chinstrap
#     11.4 (tritanopia).
#   the equal-prior dashed brown (PALETTE["brown"]) against the species:
#     smallest 15.7 (Chinstrap, tritanopia), 18.8 (Adelie, protanopia).
SPECIES_COLORS = {
    "Adelie": "#ff6e02",
    "Chinstrap": "#bf5cca",
    "Gentoo": "#0f7274",
}


# One colour per method family in the Lecture 6 comparisons (now used by
# the runner L7 / L8 scripts), taken from PALETTE so the checks
# above apply: the global, linear methods in brown (OLS, logistic
# regression) and purple (LDA), the local ones in orange (k-NN with a small
# k) and teal (k-NN with a larger k). Reference levels (noise floor, Bayes
# error) are drawn as black dashed lines, never grey (teal-grey clash).
METHOD_COLORS = {
    "ols": PALETTE["brown"],
    "logistic": PALETTE["brown"],
    "lda": PALETTE["purple"],
    "knn_small": PALETTE["orange"],
    "knn_large": PALETTE["teal"],
}
# Lecture 8 showcase, data figures coloured by fold (runner/scripts/L8_showcase.py,
# layers show_folds_all and highlight_fold): one colour per fold of the main
# 5-fold split (L8 slide 24): five Okabe-Ito colours (colour-vision-deficiency safe
# by design) that are none of the candidate colours of the showcase (orange
# #F1A226, blue #2066A8, brown #8B5E3C, oxblood #8C2F3A), nor the CV purple
# (#bf5cca), nor the teal of D_test (#44AA99): sky blue, vermillion, bluish
# green, reddish purple, yellow. Distance to the six colours above (CIELAB,
# normal vision): sky blue 32, vermillion 30, reddish purple 34, yellow 38,
# bluish green 19 (the closest: teal; D_test is never drawn in these figures).
# Among the five, the smallest Machado et al. (2009) difference (full
# severity, CIELAB) is 16 (tritanopia), 18 (deuteranopia), 21 (protanopia);
# 57 for normal vision.
FOLD_COLORS = ("#56B4E9", "#D55E00", "#009E73", "#CC79A7", "#F0E442")
FOLD_COLOR_NAMES = ("sky blue", "vermillion", "bluish green", "reddish purple", "yellow")
REFERENCE_LINE_KWARGS = dict(color="black", ls="--", lw=1.2, zorder=1)

# Lectures 7 and 8 (runner/ L7_* and L8_* scripts): one colour per error
# quantity, from PALETTE (so the checks above apply). The k-NN test error
# keeps the teal of METHOD_COLORS["knn_large"] (and OLS its brown); the
# training error is orange; in the decomposition, squared bias purple,
# variance orange and the total teal (it is the k-NN expected test error).
# In the model-selection protocol, the CV estimate is purple, the
# test-set estimate orange and the oracle error teal (the true error, as
# Err_D above). Variance, training error and test-set estimate never share
# a figure.
ERROR_COLORS = {
    "train": PALETTE["orange"],
    "test": PALETTE["teal"],
    "bias2": PALETTE["purple"],
    "variance": PALETTE["orange"],
    "total": PALETTE["teal"],
    "cv": PALETTE["purple"],
    "test_set": PALETTE["orange"],
    "oracle": PALETTE["teal"],
}

# Lecture 7 bias-variance figures (runner/scripts/L7_bias_variance_knn.py):
# one colour per term of the decomposition and per OLS level. Only bias^2 (brown) and the OLS levels (orange,
# purple) come from PALETTE; the other three have not had the
# colour-vision-deficiency check above.
BIAS_VARIANCE_COLORS = {
    "bias2": PALETTE["brown"],         # #8B5E3C
    "variance": "#2066A8",
    "reducible": "#298C8C",           # bias^2 + variance
    "total": "black",                  # sigma^2 + bias^2 + variance
    "noise": "#8C2F3A",                # irreducible error sigma^2
    "ols_distance": PALETTE["orange"],  # #F1A226
    "ols_log_distance": PALETTE["purple"],
}

# ----------------------------------------------------------------------
# Lecture 9 (basis functions and regularisation), used by every L9 figure (runner L9_age_*, penguins L9_*).
# None of these has had the colour-vision-deficiency check above.
# ----------------------------------------------------------------------
# A knob shown at several values (polynomial degree, lambda, number of
# Gaussian centres, knots, span, leaf size, C) is coloured by the ROLE of
# the value, not by the value: the fit colours of the L8 slides
# 23-26 (the line orange, k = 1 dark grey, k_hat brown, k = 50 oxblood).
# The middle value shown is the cross-validation choice.
ROLE_COLORS = {
    "baseline": "#F1A226",    # orange: the linear fit (d = 1, linear logistic)
    "rigid": "#8C2F3A",       # oxblood: too rigid
    "chosen": "#8B5E3C",      # brown: the CV choice
    "flexible": "#555555",    # dark grey: too flexible
}
# Error against a knob: training error black (line + small dots), CV error
# grey (the test curve of L2, runner/scripts/L2_runner_fits.py) with +- 1 SE
# bars, the one-SE band in a light grey, the CV minimum a black star.
KNOB_TRAIN_KWARGS = dict(color="black", lw=1.5, marker="o", ms=3.5, mec="white", mew=0.5, zorder=4)
KNOB_CV_COLOR = "#929292"
KNOB_CV_KWARGS = dict(color=KNOB_CV_COLOR, lw=1.5, marker="o", ms=3.5, mec="white", mew=0.5, zorder=5)
KNOB_CV_BAR_KWARGS = dict(elinewidth=0.8, capsize=2.5, capthick=0.8)
KNOB_BAND_KWARGS = dict(color=KNOB_CV_COLOR, alpha=0.2, lw=0, zorder=1)
# The minimum-CV star (L8 scoreboard and Quest; runner/src/showcase.py imports it).
WINNER_MARKER = dict(marker="*", ms=15, color="black", ls="", zorder=7)
# Scaffolding (Gaussian basis functions, the weighted components
# beta_j phi_j, step cut points): thin light grey lines, never a role colour.
SCAFFOLD_KWARGS = dict(color="#929292", lw=0.8, alpha=0.6, zorder=2)
# Penguin sex (the two ends of matplotlib's RdBu) and species as marker shapes.
SEX_COLORS = {"male": "#2166AC", "female": "#B2182B"}
SPECIES_MARKERS = {"Adelie": "o", "Chinstrap": "s", "Gentoo": "^"}

# Lecture 10 (PCA, penguins and fish): one colour per principal component
# k = 1, 2, 3 (arrows, eigenshapes, loadings, scores), taken from PALETTE,
# so the colour-vision check above applies (all pairs distinguishable as
# lines and points); observations are drawn in PC_POINT_COLOR (dark grey,
# never next to teal: the teal-grey clash above). A recorded midline is
# black or PC_RECORDED_COLOR (light grey, thick, under the reconstructions).
PC_COLORS = (PALETTE["orange"], PALETTE["purple"], PALETTE["teal"])
PC_POINT_COLOR = "#555555"
PC_RECORDED_COLOR = "#BBBBBB"
# The variance decomposition of PCA (variance kept + reconstruction error =
# total variance): the variance kept
# (of the projections) in PC1's marigold, the reconstruction error (mean
# squared distance to the line or subspace) in the course's error red, the
# oxblood of the irreducible error (BIAS_VARIANCE_COLORS["noise"]).
PC_KEPT_COLOR = PC_COLORS[0]          # #F1A226
PC_ERROR_COLOR = "#8C2F3A"

# Lecture 11 (clustering, penguins L11_penguin_*.py): one
# colour per cluster C_1, C_2, ... (clusters numbered by their centroid, see
# penguins/src/clustering.py relabel_by_centroids), for K up to 5. Chosen so that
# clusters are never mistaken for species: no orange, purple or teal (the
# SPECIES_COLORS), the species being shown only in the reveal figure. Same
# method as above (Machado et al. 2009, full severity; CIEDE2000):
#   to the species, normal vision: at least 23.6 (dark blue-Gentoo), gold
#     -Adelie 24.5; under colour-vision deficiency some pairs come close
#     (gold-Adelie 5.6 deuteranopia, dark blue-Gentoo 6.0 tritanopia, dark
#     blue-Chinstrap 7.2 protanopia): never rely on colour alone to tell a
#     cluster from a species (the reveal has separate panels and legends);
#   among the first three (K = 3): at least 30.9 (red-gold, deuteranopia);
#     normal vision 43.6;
#   among all five: at least 16.5 (dark blue-bluish green, tritanopia);
#   to the grey points (PC_POINT_COLOR #555555): at least 13.8 (red,
#     protanopia); to black (centroid edges): at least 23.2.
CLUSTER_COLORS = ("#2166AC", "#B2182B", "#E6AB02", "#009E73", "#88CCEE")
CLUSTER_COLOR_NAMES = ("dark blue", "red", "gold", "bluish green", "cyan")

# Canvas of the Lecture 6 line plots (the curse geometry and the runner
# L7 / L8 figures): 12 x 8 cm with the plot area at fixed margins in cm (room for
# 4-character tick numbers and a label on the left, tick numbers, also
# 10^k on log axes, and a label below), so all of them overlay; use with
# new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM).
L6_FIGSIZE_CM = (12.0, 8.0)
L6_MARGINS_CM = {"left": 2.1, "right": 0.4, "bottom": 1.6, "top": 0.4}
L6_LEGEND_KWARGS = dict(frameon=False, borderaxespad=0.3, handlelength=1.8, handletextpad=0.5,
                        labelspacing=0.3)

# Decision maps (penguins L5 / L6 figures): regions
# are the class colour blended with white. REGION_ALPHA is the flat
# strength; with a confidence map the strength grows from 0 (posterior
# 1/K, no preference) to CONFIDENCE_ALPHA_MAX (posterior 1). Boundaries are
# always drawn as lines too (pale tints can be hard to tell apart, see above).
REGION_ALPHA = 0.25
CONFIDENCE_ALPHA_MAX = 0.6
BOUNDARY_COLOR = "black"
BOUNDARY_LW = 1.5


def apply_style() -> None:
    """
    Set the course-wide font sizes in matplotlib's rcParams.

    Affects every figure created afterwards in the same Python process, so
    call it once, before the first figure. Text drawn with an explicit
    fontsize= keeps that size; relative sizes such as fontsize="small" are
    scaled from TICK_FONTSIZE.
    """
    plt.rcParams.update({
        "font.size": TICK_FONTSIZE,
        "xtick.labelsize": TICK_FONTSIZE,
        "ytick.labelsize": TICK_FONTSIZE,
        "legend.fontsize": TICK_FONTSIZE,
        "axes.labelsize": LABEL_FONTSIZE,
        "axes.titlesize": LABEL_FONTSIZE,
        "figure.titlesize": LABEL_FONTSIZE,
    })


def figsize_cm(width_cm: float = None, height_cm: float = None) -> tuple[float, float]:
    """Convert a (width_cm, height_cm) figure size to matplotlib's inches, filling in defaults."""
    w = width_cm if width_cm is not None else DEFAULT_FIGSIZE_CM[0]
    h = height_cm if height_cm is not None else DEFAULT_FIGSIZE_CM[1]
    return (w * CM, h * CM)


def hide_top_right_spines(ax) -> None:
    """Hide the top and right spines (they carry no information on a standard x-y plot)."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def exact_size(fig, width_in: float, height_in: float) -> None:
    """
    Set the figure size again, without resizing any window, so that the saved
    file has exactly this size under every backend. The macOS backend rounds a
    new figure to whole screen pixels when it creates its window (a 12 x 8 cm
    figure becomes 11.99 x 7.98 cm with matplotlib 3.11.1); Agg does not. With this call both give the same file. Every
    figure-creating helper below calls it.
    """
    fig.set_size_inches(width_in, height_in, forward=False)


def tight_layout(fig, **kwargs) -> None:
    """
    fig.tight_layout(**kwargs), laid out at the figure's own dpi. On a
    high-resolution (Retina) screen the macOS backend doubles fig.dpi, and
    tight_layout() rounds the layout at that resolution, which moves the axes
    visibly; laying out at the dpi the figure was
    created with gives the same figure under every backend. Use it instead
    of fig.tight_layout().
    """
    original, current = getattr(fig, "_original_dpi", fig.dpi), fig.dpi
    if current != original:
        fig._set_dpi(original, forward=False)
    fig.tight_layout(**kwargs)
    if current != original:
        fig._set_dpi(current, forward=False)


def new_figure_cm(width_cm: float, height_cm: float, **figure_kwargs):
    """
    plt.figure() of exactly width_cm x height_cm under every backend;
    figure_kwargs (e.g. dpi, layout) go to plt.figure().
    """
    size = figsize_cm(width_cm, height_cm)
    fig = plt.figure(figsize=size, **figure_kwargs)
    exact_size(fig, *size)
    return fig


def new_figure(width_cm: float = None, height_cm: float = None, **subplots_kwargs):
    """
    Create a (fig, ax) pair sized in centimeters (exactly, under every
    backend), with the top/right spines already removed; subplots_kwargs
    (e.g. dpi) go to plt.subplots().
    """
    size = figsize_cm(width_cm, height_cm)
    fig, ax = plt.subplots(figsize=size, **subplots_kwargs)
    exact_size(fig, *size)
    hide_top_right_spines(ax)
    return fig, ax


def save_figure(fig, path, **savefig_kwargs) -> None:
    """
    fig.savefig(path, **savefig_kwargs), without a creation date in the file,
    so that rerunning a script with the same settings writes identical bytes.

    matplotlib stamps PDFs with the current time unless CreationDate is set
    to None; its PNGs carry no date (only a "Software" version string).
    """
    if Path(path).suffix.lower() == ".pdf":
        savefig_kwargs.setdefault("metadata", {"CreationDate": None})
    fig.savefig(path, **savefig_kwargs)


def new_figure_margins_cm(width_cm: float, height_cm: float, margins_cm: dict):
    """
    (fig, ax): a canvas of width_cm x height_cm with the axes inset by fixed
    margins in cm (margins_cm has the keys "left", "right", "bottom" and
    "top"), top and right spines hidden.

    The plot area is (width - left - right) x (height - bottom - top) cm,
    whatever the tick labels or legends, so two figures with the same size
    and margins overlay exactly. Do not call tight_layout() on it; check
    with canvas_overflow() that nothing reaches beyond the canvas. Raises
    ValueError if the margins leave no plot area.
    """
    missing = {"left", "right", "bottom", "top"} - set(margins_cm)
    if missing:
        raise ValueError(f"margins_cm lacks the key(s) {sorted(missing)}.")
    plot_w = width_cm - margins_cm["left"] - margins_cm["right"]
    plot_h = height_cm - margins_cm["bottom"] - margins_cm["top"]
    if plot_w <= 0 or plot_h <= 0:
        raise ValueError(f"margins {margins_cm} leave no plot area on a "
                         f"{width_cm} x {height_cm} cm canvas.")
    fig = new_figure_cm(width_cm, height_cm)
    ax = fig.add_axes((margins_cm["left"] / width_cm, margins_cm["bottom"] / height_cm,
                       plot_w / width_cm, plot_h / height_cm))
    hide_top_right_spines(ax)
    return fig, ax


def new_canvas(fig_width_cm: float, fig_height_cm: float, margins_full_cm: dict, margins_cm: dict = None):
    """
    (fig, ax): a plot area of fixed size, placed in a canvas whose margins
    depend on what the variant shows, so that every variant of a figure
    overlays exactly (e.g. a full and a minimal version).

    The plot area is the full figure, fig_width_cm x fig_height_cm, minus
    margins_full_cm (the margins with every element shown); the canvas is
    that plot area plus margins_cm (default: margins_full_cm, i.e. the full
    figure itself). Margins are dicts in cm with the keys left, right,
    bottom and top. Top and right spines hidden. Raises ValueError if the
    full margins leave no plot area.
    """
    full = margins_full_cm
    plot_w = fig_width_cm - full["left"] - full["right"]
    plot_h = fig_height_cm - full["bottom"] - full["top"]
    if plot_w <= 0 or plot_h <= 0:
        raise ValueError(f"fig_width_cm x fig_height_cm = {fig_width_cm} x {fig_height_cm} "
                         f"is smaller than the margins {full}.")
    m = full if margins_cm is None else margins_cm
    if margins_cm is None:      # the full figure itself (exactly: no float round trip)
        width, height = fig_width_cm, fig_height_cm
    else:
        width, height = plot_w + m["left"] + m["right"], plot_h + m["bottom"] + m["top"]
    fig = new_figure_cm(width, height)
    ax = fig.add_axes((m["left"] / width, m["bottom"] / height, plot_w / width, plot_h / height))
    hide_top_right_spines(ax)
    return fig, ax


def canvas_overflow(fig, slack_cm: float = 0.0127):
    """
    None if everything drawn on fig (labels, tick numbers, legends) lies on
    the canvas; otherwise a message giving the drawn extent in cm, i.e.
    what would be clipped when saved without bbox_inches="tight".
    """
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())       # inches
    width, height = fig.get_size_inches()
    slack = slack_cm * CM
    if box.x0 < -slack or box.y0 < -slack or box.x1 > width + slack or box.y1 > height + slack:
        return (f"content reaches beyond the {width / CM:.2f} x {height / CM:.2f} cm canvas "
                f"(drawn extent {box.x0 / CM:.2f}..{box.x1 / CM:.2f} x "
                f"{box.y0 / CM:.2f}..{box.y1 / CM:.2f} cm): it will be clipped.")
    return None


def strip_text(fig, keep_tick_labels: bool = False) -> None:
    """
    Remove every piece of text from fig, in place: figure-level texts and
    legends, and on every axes (colour bars included) the titles, axis
    labels, tick numbers (and the axis offset text, e.g. "1e-3"), legends
    and texts/annotations (an annotation's arrow goes with it). Tick marks,
    spines, lines, markers and images are kept, and nothing moves. With
    keep_tick_labels=True the tick numbers are kept too.
    """
    for text in list(fig.texts):
        text.remove()
    for legend in list(fig.legends):
        legend.remove()
    for ax in fig.axes:
        for loc in ("center", "left", "right"):
            ax.set_title("", loc=loc)
        ax.set_xlabel("")
        ax.set_ylabel("")
        if not keep_tick_labels:
            ax.tick_params(axis="both", which="both", labelbottom=False, labeltop=False, labelleft=False,
                           labelright=False)
            ax.xaxis.get_offset_text().set_visible(False)
            ax.yaxis.get_offset_text().set_visible(False)
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        for text in list(ax.texts):
            text.remove()


def save_pdf(fig, out_dir: Path, stem: str, minimal: bool = False, keep_tick_labels: bool = False) -> list:
    """
    Save fig as out_dir/<stem>.pdf (byte-stable), or, with minimal=True,
    without any text (strip_text(); keep_tick_labels=True keeps the tick
    numbers) as out_dir/<stem>_minimal.pdf. Returns
    [] or a one-item list with the clipping warning (also issued), for the
    report.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if minimal:
        strip_text(fig, keep_tick_labels)
        stem = f"{stem}_minimal"
    problem = canvas_overflow(fig)
    found = []
    if problem:
        found.append(f"{stem}: {problem}")
        warnings.warn(found[0], RuntimeWarning)
    path = out_dir / f"{stem}.pdf"
    save_figure(fig, path)
    print(f"Saved figure to {path}")
    return found


def save_pdf_png(fig, out_dir: Path, stem: str, png_dpi: int = 300, **savefig_kwargs) -> None:
    """
    Save fig as out_dir/<stem>.pdf (byte-stable, save_figure()) and as
    out_dir/<stem>.png at png_dpi (a raster fallback, e.g. for 3D figures,
    whose PDFs can render poorly); never bbox_inches="tight", so the size
    stays fixed. savefig_kwargs (e.g. transparent=True) go to both.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext, kwargs in [("pdf", {}), ("png", {"dpi": png_dpi})]:
        fig_path = out_dir / f"{stem}.{ext}"
        save_figure(fig, fig_path, **kwargs, **savefig_kwargs)
        print(f"Saved figure to {fig_path}")


def set_inv_k_axis(ax, k_values) -> None:
    """Log axis of flexibility 1/k, from 1/max(k) to 1 (plus a small pad)."""
    ax.set_xscale("log")
    ax.set_xlim(0.8 / max(k_values), 1.25)
    ax.xaxis.set_major_locator(LogLocator(base=10))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("flexibility $1/k$")


# ----------------------------------------------------------------------
# Decision maps: shaded predicted-class regions and boundary lines
# ----------------------------------------------------------------------
def region_rgb(predicted: np.ndarray, colors, strength) -> np.ndarray:
    """RGB image: each point's class colour blended with white at the given strength."""
    palette = np.array([to_rgb(c) for c in colors])
    strength = np.broadcast_to(strength, predicted.shape)[..., None]
    return 1.0 - strength * (1.0 - palette[predicted])


def region_strength(confidence, n_classes: int):
    """Shading strength: flat, or growing with the largest posterior (confidence map)."""
    if confidence is None:
        return REGION_ALPHA
    return CONFIDENCE_ALPHA_MAX * np.clip((confidence - 1.0 / n_classes) / (1.0 - 1.0 / n_classes), 0, 1)


def draw_regions_2d(ax, xx, yy, scores: np.ndarray, colors, confidence: np.ndarray = None,
                    show_regions: bool = True, show_boundaries: bool = True,
                    rgb: np.ndarray = None, boundary_style: dict = None) -> None:
    """
    Shade the predicted class over the mesh (xx, yy) (show_regions) and
    draw the decision boundaries as black lines (show_boundaries).
    boundary_style: optional keyword arguments of ax.contour() replacing
    the default black solid line (e.g. dict(linestyles="--") for a
    reference boundary).

    scores: (n_grid**2, K) decision scores at the mesh points (row-major,
    as from grid_2d()). confidence: optional (n_grid**2,) largest posterior,
    for a confidence map (paler = less certain). rgb: optional
    (n_grid**2, 3) colours to shade instead of the class tints (e.g. a
    posterior blend); confidence is then ignored.
    """
    shape, K = xx.shape, scores.shape[1]
    predicted = np.argmax(scores, axis=1).reshape(shape)
    if show_regions:
        if rgb is None:
            strength = region_strength(None if confidence is None else confidence.reshape(shape), K)
            image = region_rgb(predicted, colors, strength)
        else:
            image = rgb.reshape(shape + (3,))
        ax.imshow(image, origin="lower", aspect="auto",
                  extent=(xx.min(), xx.max(), yy.min(), yy.max()), interpolation="bilinear", zorder=0)
    if not show_boundaries:
        return

    # Boundary between classes j and k: where their scores are equal, drawn
    # only where one of the two is the predicted class (a smooth curve, not
    # the staircase of the shaded mesh).
    for j, k in combinations(range(K), 2):
        difference = (scores[:, j] - scores[:, k]).reshape(shape)
        mask = (predicted != j) & (predicted != k)
        visible = difference[~mask]
        if visible.size and visible.min() < 0 < visible.max():
            style = dict(colors=BOUNDARY_COLOR, linewidths=BOUNDARY_LW, zorder=2)
            style.update(boundary_style or {})
            ax.contour(xx, yy, np.ma.masked_array(difference, mask), levels=[0.0], **style)


# ----------------------------------------------------------------------
# Lecture 9: training and cross-validation error against a knob
# ----------------------------------------------------------------------
ERROR_CURVE_LAYERS = ("train", "cv", "best", "onese")


OVERFLOW_MARKER_KWARGS = dict(marker="^", ms=5, ls="", mec="white", mew=0.5, clip_on=False, zorder=6)


def draw_error_curves(ax, knob, train_error, cv_mean, cv_se, layers, best_index: int, one_se_index: int = None,
                      y_cap: float = None, y_top: float = None) -> tuple:
    """
    Training error and K-fold CV error against a knob on ax, in the Lecture 9
    style (KNOB_* above). layers: any of ERROR_CURVE_LAYERS,
        "train"  the training error (black line with dots);
        "cv"     the CV mean (grey) with +- 1 SE bars;
        "best"   a black star on the CV curve at best_index (the minimum);
        "onese"  the one-standard-error band, from the minimum CV to the
                 minimum + its SE across the whole axis, and, if
                 one_se_index is given, an open star at that candidate.
    knob: the x values (the caller sets the scale and direction of the
    axis). y_cap: values above it are drawn at y_cap (well above the top y
    limit, set by the caller), so that a CV error that explodes leaves the
    figure through the top without huge coordinates in the file. y_top
    (the top y limit, instead of y_cap): a value above it is not drawn as
    a point but as a small triangle on the top edge, in its curve's
    colour (OVERFLOW_MARKER_KWARGS), the line stops at the last point
    inside and the error bars are drawn only for points inside (the
    caller reports the values). Returns (legend handles, labels).
    """
    unknown = set(layers) - set(ERROR_CURVE_LAYERS)
    if unknown:
        raise ValueError(f"unknown layer(s) {sorted(unknown)}; choose from {ERROR_CURVE_LAYERS}.")
    knob = np.asarray(knob, dtype=float)
    cap = (lambda v: np.asarray(v, dtype=float)) if y_cap is None else (lambda v: np.minimum(np.asarray(v, dtype=float), y_cap))
    handles, labels = [], []
    if "onese" in layers:
        ax.axhspan(cv_mean[best_index], cv_mean[best_index] + cv_se[best_index], **KNOB_BAND_KWARGS)
    def overflow(values, color) -> np.ndarray:
        """values with those above y_top masked (NaN: the line breaks), a triangle on the top edge for each."""
        values = np.asarray(values, dtype=float)
        if y_top is None:
            return cap(values)
        above = values > y_top
        if above.any():
            ax.plot(knob[above], np.full(above.sum(), y_top), color=color, mfc=color, **OVERFLOW_MARKER_KWARGS)
        return np.where(above, np.nan, values)

    if "train" in layers:
        ax.plot(knob, overflow(train_error, KNOB_TRAIN_KWARGS["color"]), **KNOB_TRAIN_KWARGS)
        handles.append(Line2D([], [], **KNOB_TRAIN_KWARGS))
        labels.append("training error")
    if "cv" in layers and y_top is not None:
        mean = overflow(cv_mean, KNOB_CV_COLOR)
        inside = ~np.isnan(mean)
        ax.plot(knob, mean, **KNOB_CV_KWARGS)
        ax.errorbar(knob[inside], mean[inside], yerr=np.asarray(cv_se, dtype=float)[inside], ls="", color=KNOB_CV_COLOR,
                    **KNOB_CV_BAR_KWARGS, zorder=KNOB_CV_KWARGS["zorder"])
        handles.append(Line2D([], [], **KNOB_CV_KWARGS))
        labels.append(r"CV error $\pm$ 1 SE")
        if (~inside).any():
            handles.append(Line2D([], [], color=KNOB_CV_COLOR, mfc=KNOB_CV_COLOR, **{**OVERFLOW_MARKER_KWARGS,
                                                                                    "clip_on": True}))
            labels.append("CV error above the axis")
    elif "cv" in layers:
        mean = cap(cv_mean)
        upper, lower = cap(np.asarray(cv_mean) + cv_se) - mean, mean - cap(np.asarray(cv_mean) - cv_se)
        ax.errorbar(knob, mean, yerr=[np.maximum(lower, 0.0), np.maximum(upper, 0.0)], **KNOB_CV_KWARGS,
                    **KNOB_CV_BAR_KWARGS)
        handles.append(Line2D([], [], **KNOB_CV_KWARGS))
        labels.append(r"CV error $\pm$ 1 SE")
    if "best" in layers:
        ax.plot(knob[best_index], cv_mean[best_index], **WINNER_MARKER)
        handles.append(Line2D([], [], **{**WINNER_MARKER, "ms": 9}))
        labels.append("minimum CV")
    if "onese" in layers and one_se_index is not None:
        style = {**WINNER_MARKER, "mfc": "white", "mec": "black", "mew": 1.0, "ms": 13}
        ax.plot(knob[one_se_index], cv_mean[one_se_index], **style)
        handles.append(Line2D([], [], **{**style, "ms": 9}))
        labels.append("one-SE choice")
    return handles, labels


# ----------------------------------------------------------------------
# Lecture 9: the penalty axis, with lambda = 0 as a separate point
# ----------------------------------------------------------------------
ZERO_PENALTY_KWARGS = dict(marker="D", ms=5, ls="", mec="white", mew=0.5, clip_on=False, zorder=6)


def zero_penalty_position(penalties, offset_decades: float = 1.5) -> float:
    """Where lambda = 0 is drawn on a log lambda axis: offset_decades past the smallest lambda of the grid."""
    return float(np.min(penalties)) / 10.0 ** offset_decades


def penalty_axis(ax, penalties, reverse: bool = True, offset_decades: float = 1.5, tick_every: int = 3) -> float:
    """
    The log lambda axis of the Lecture 9 ridge figures: the grid's range
    plus, past its flexible (small) end, the place of lambda = 0 (a tick
    "0" at zero_penalty_position()), with a thin dotted line between them
    (the axis is broken there); reversed by default, so that flexibility
    grows to the right as in Lecture 8. Ticks every tick_every decades from
    the largest lambda. Returns the x of lambda = 0.
    """
    from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator
    penalties = np.asarray(penalties, dtype=float)
    ax.set_xscale("log")
    zero = zero_penalty_position(penalties, offset_decades)
    lo, hi = zero / 10.0 ** 0.4, penalties.max() * 2.0
    ax.set_xlim((hi, lo) if reverse else (lo, hi))
    top = int(np.floor(np.log10(penalties.max())))
    decades = list(range(top, int(np.ceil(np.log10(penalties.min()))) - 1, -tick_every))
    ax.xaxis.set_major_locator(FixedLocator([10.0 ** k for k in decades] + [zero]))
    ax.xaxis.set_major_formatter(FixedFormatter([f"$10^{{{k}}}$" for k in decades] + ["0"]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(np.sqrt(penalties.min() * zero), color="#929292", ls=":", lw=0.8, zorder=1)
    ax.set_xlabel(r"penalty $\lambda$")
    return zero


def draw_zero_penalty_points(ax, x_zero: float, train_error: float, cv_mean: float, cv_se: float, layers,
                             y_top: float) -> tuple:
    """
    lambda = 0 on an error-against-penalty figure: diamonds at x_zero, black
    the training error ("train" layer), grey the CV error +- SE ("cv"
    layer; a triangle on the top edge if above y_top, as the curve's).
    Returns (legend handles, labels): one entry "lambda = 0".
    """
    if "train" in layers:
        ax.plot(x_zero, min(train_error, y_top), color="black", **ZERO_PENALTY_KWARGS)
    if "cv" in layers:
        if cv_mean > y_top:
            ax.plot(x_zero, y_top, color=KNOB_CV_COLOR, mfc=KNOB_CV_COLOR, **OVERFLOW_MARKER_KWARGS)
        else:
            ax.errorbar(x_zero, cv_mean, yerr=cv_se, color=KNOB_CV_COLOR, **ZERO_PENALTY_KWARGS, **KNOB_CV_BAR_KWARGS)
    if "train" not in layers and "cv" not in layers:
        return [], []
    return ([Line2D([], [], color="black", mfc="white", **{**ZERO_PENALTY_KWARGS, "mec": "black", "clip_on": True})],
            [r"$\lambda$ = 0"])


# ----------------------------------------------------------------------
# Overlay check
# ----------------------------------------------------------------------
class OverlayCheck:
    """
    Records the axes of every saved figure by family (rectangle on the
    canvas in cm, axis limits and scales): the figures of one family must
    overlay, so each family must have a single signature. Used by both
    showcase scripts; the "scores" and "pace" families are shared between
    them (their signatures are printed in both reports).
    """
    def __init__(self):
        self.families = {}

    def record(self, family: str, name: str, fig) -> None:
        ax = fig.axes[0]
        width, height = fig.get_size_inches() / CM
        x0, y0, w, h = ax.get_position().bounds
        signature = (tuple(round(float(v), 3) for v in (x0 * width, y0 * height, w * width, h * height)),
                     tuple(round(float(v), 6) for v in ax.get_xlim()), tuple(round(float(v), 6) for v in ax.get_ylim()),
                     ax.get_xscale(), ax.get_yscale())
        self.families.setdefault(family, []).append((name, signature))

    def ok(self) -> bool:
        return all(len({s for _, s in entries}) == 1 for entries in self.families.values())

    def lines(self, show=("scores", "pace")) -> list:
        out = []
        for family, entries in self.families.items():
            signatures = {s for _, s in entries}
            out.append(f"  {family}: {len(entries)} PDF(s), one axes rectangle and the same limits: "
                       f"{'PASS' if len(signatures) == 1 else 'FAIL (' + str(len(signatures)) + ' signatures)'}"
                       + (f"; axes (x0, y0, w, h) cm, xlim, ylim, scales = {entries[0][1]}" if family in show else ""))
        return out
