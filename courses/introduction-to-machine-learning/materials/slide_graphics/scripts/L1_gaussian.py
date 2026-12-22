"""
The Gaussian (normal) density on a generic x axis (no dataset): the
decorative bell curve of Lectures 1-3 and the effect of the mean and of the
standard deviation (the counterpart of L5_logistic_parameters.py).

The density is

    p(x) = 1 / (sigma sqrt(2 pi)) exp(-(x - mu)^2 / (2 sigma^2)).

Slides (the default Config.figure_set makes exactly these):
    L1_gaussian_fancy_teal.png      Lecture 1, slide 37; Lecture 2, slide 6 (on black)
    L1_gaussian_fancy_black.png     Lecture 2, slide 18; Lecture 3, slides 27-32
    L1_gaussian_vary_mean_bare.pdf  Lecture 6, slide 11 (two class densities, LDA)

Three figure kinds (Config.figure, one entry of figure_set per output):
    "fancy"      the decorative bell: one curve, mu = 0, sigma = 4, over
                 mu +- 4 sigma, line width 4 pt, no ticks or labels, the
                 left and bottom spines in white (visible on a black slide,
                 invisible on white), transparent PNG, 15.24 x 10.16 cm at
                 300 dpi (1800 x 1200 px). This is the design of the
                 gaussian_fancy.png files on the slides; the margins are
                 fixed at 0.381 cm.
    "vary_mean"  sigma fixed (fixed_std), one curve per value of mu (means):
                 the mean shifts the bell without changing its shape.
    "vary_std"   mu fixed (fixed_mean), one curve per value of sigma (stds):
                 the standard deviation sets the width; since the area stays
                 1, a wider bell is also lower (peak 1 / (sigma sqrt(2 pi))).
A list with a single value gives a single bell.

In the vary figures every element apart from the curves is optional
(Config, "Elements"):
    show_x_axis / show_y_axis   the spine with its tick marks
    show_tick_labels            the tick numbers (on the axes shown)
    show_axis_labels            x and p(x) (on the axes shown)
    show_legend                 the varying parameter, one entry per curve
    show_fixed_text             the fixed parameter, upper right corner
    show_mean_lines             a dashed vertical line from 0 to the peak at mu
    show_std_bars               a horizontal bar from mu - sigma to mu + sigma,
                                at the height of the inflection points
    fill_alpha                  shading under each curve (0 = none)
bare = True overrides all of them: the curves alone, no axes, no text, no
shading. No title (the slide carries it), no grid. The curves are not
clipped at the axes, so the tails at 0 are drawn at full line width.

Colours (vary figures): sampled from Crameri's scientific colour maps
(cmcrameri), lajolla for vary_mean and oslo for vary_std (as for the
intercept and the slope in L5_logistic_parameters.py): one colour per curve,
evenly spaced over a sub-range of the map that leaves out its near-black
and near-white ends, light (first value) to dark (last). curve_color, if
set, replaces them with one colour for every curve; it is also the colour
of the fancy bell (teal #298C8C, the y_star teal of the Lecture 3 slides,
or black).

Layout (vary figures): the plot area is fixed, fig_width_cm x
fig_height_cm minus the margins needed when every element is shown
(MARGINS_CM below); the canvas of each variant is that plot area plus only
the margins of the elements it shows (common.plot_style.new_canvas), so
all variants (bare included) overlay exactly. The y range is
[0, y_headroom x the highest peak], or y_max if set.

Inputs: none (no data, no randomness).
Outputs (results/): L1_gaussian_<name>[_bare].<ext> for each entry of
figure_set and each format in formats (PNG at png_dpi, PDF byte-stable via
common.plot_style.save_figure()), transparent background.

Run: python materials/slide_graphics/scripts/L1_gaussian.py (from any
working directory).

Notation: the y label p(x) uses p for a density, which clashes with p as
the number of features (docs/notations.md uses both; Y_LABEL below);
it appears on no slide (every slide figure is bare or fancy).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator

# Make materials/ importable (for common/ and slide_graphics/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.plot_style import apply_style, new_canvas, new_figure_margins_cm, save_figure  # noqa: E402
from slide_graphics.src.curves import format_value, sample_colormap  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"   # scripts/ -> sibling results/
STEM = "L1_gaussian"


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # Which figure: "fancy", "vary_mean" or "vary_std" (each entry of
    # FIGURE_SET below overrides the fields it names); name: the output name
    # after "L1_gaussian_" (None: the figure kind).
    figure: str = "vary_mean"
    name: str = None
    # vary_mean: the means mu drawn, at the fixed standard deviation sigma.
    means: list = field(default_factory=lambda: [-1.5, 1.5])
    fixed_std: float = 1.0
    # vary_std: the standard deviations sigma drawn, at the fixed mean mu.
    stds: list = field(default_factory=lambda: [0.5, 1.0, 2.0])
    fixed_mean: float = 0.0
    # Horizontal axis of the vary figures: range, ticks, grid points.
    x_limits: tuple = (-8.0, 8.0)
    x_ticks: list = field(default_factory=lambda: [-8, -4, 0, 4, 8])
    n_grid: int = 1000
    # Vertical axis: top = y_headroom x highest peak, unless y_max is set;
    # y_ticks = None lets matplotlib choose (round steps, at most 2 intervals).
    y_headroom: float = 1.05
    y_max: float = None
    y_ticks: list = None
    # Canvas of the vary figures in cm with every element shown (the course
    # default for 2D figures); variants with fewer elements keep the plot area.
    fig_width_cm: float = 12.0
    fig_height_cm: float = 8.0
    # Elements of the vary figures (see the docstring); bare = True switches them all off.
    bare: bool = True
    show_x_axis: bool = True
    show_y_axis: bool = True
    show_tick_labels: bool = True
    show_axis_labels: bool = True
    show_legend: bool = True
    show_fixed_text: bool = True
    show_mean_lines: bool = False
    show_std_bars: bool = False
    fill_alpha: float = 0.0
    # Colours: a cmcrameri map per vary figure, sampled evenly from (start,
    # end) (0 = dark end, 1 = light end), first curve at start; curve_color
    # (e.g. "k") overrides them with one colour for all curves.
    cmap_mean: str = "lajolla"
    cmap_range_mean: tuple = (0.75, 0.2)
    cmap_std: str = "oslo"
    cmap_range_std: tuple = (0.7, 0.2)
    curve_color: str = None
    # Lines of the vary figures.
    curve_lw: float = 2.5
    mean_line_lw: float = 1.0
    std_bar_lw: float = 1.5
    # The fancy bell (see the docstring).
    fancy_mean: float = 0.0
    fancy_std: float = 4.0
    fancy_half_width_std: float = 4.0   # x from mean - 4 sigma to mean + 4 sigma: the classic bell proportion
    fancy_width_cm: float = 15.24       # 6 x 4 inches
    fancy_height_cm: float = 10.16
    fancy_margin_cm: float = 0.381      # on every side
    fancy_lw: float = 4.0
    fancy_spine_color: str = "white"
    fancy_spine_lw: float = 1.5
    # Output.
    formats: tuple = ("pdf",)           # any of "pdf", "png"
    png_dpi: int = 300
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The figures made by main(): each entry overrides CONFIG for one output.
# Default: exactly the figures used on the slides.
FIGURE_SET = [
    dict(figure="fancy", name="fancy_teal", curve_color="#298C8C", formats=("png",)),   # L1 s37, L2 s6
    dict(figure="fancy", name="fancy_black", curve_color="k", formats=("png",)),        # L2 s18, L3 s27-32
    dict(figure="vary_mean", bare=True),                                               # L6 s11
]

# Margins around the plot area of the vary figures (cm), per element: the
# side margin of a variant is PAD_CM plus the widths of the elements it
# shows on that side. With everything shown: left 2.3, bottom 1.7, as in
# L5_logistic_parameters.py.
PAD_CM = 0.15                       # room for the line width at the edges
TICK_MARKS_CM = 0.25                # tick marks alone
TICK_LABELS_CM = {"left": 0.95, "bottom": 0.65}   # tick numbers (added to the tick marks)
AXIS_LABEL_CM = {"left": 1.1, "bottom": 0.8}      # axis label (added to the tick numbers)
RIGHT_CM = 0.5                      # room for the last x tick number
FIRST_X_TICK_CM = 0.5               # room for the first x tick number when there is no y axis
TOP_CM = 0.3

X_LABEL = r"$x$"
Y_LABEL = r"$p(x)$"                 # p for a density: see the docstring

LEGEND_KWARGS = dict(loc="upper left", frameon=False, borderaxespad=0.2, handlelength=1.4,
                     handletextpad=0.5, labelspacing=0.25)
# The fixed parameter: upper right corner, in axes coordinates.
FIXED_TEXT_KWARGS = dict(x=0.98, y=0.98, ha="right", va="top")
ELEMENTS = ["show_x_axis", "show_y_axis", "show_tick_labels", "show_axis_labels", "show_legend",
            "show_fixed_text", "show_mean_lines", "show_std_bars"]


# ----------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------
def gaussian(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    """The normal density with mean mu = mean and standard deviation sigma = std, at x."""
    return np.exp(-0.5 * ((x - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))


# ----------------------------------------------------------------------
# The fancy bell
# ----------------------------------------------------------------------
def plot_fancy(cfg: Config):
    """The decorative bell: one curve, no ticks or labels, white left and bottom spines. Returns the figure."""
    margins = {side: cfg.fancy_margin_cm for side in ("left", "right", "bottom", "top")}
    fig, ax = new_figure_margins_cm(cfg.fancy_width_cm, cfg.fancy_height_cm, margins)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    half_width = cfg.fancy_half_width_std * cfg.fancy_std
    x = np.linspace(cfg.fancy_mean - half_width, cfg.fancy_mean + half_width, 1000)
    ax.plot(x, gaussian(x, cfg.fancy_mean, cfg.fancy_std), color=cfg.curve_color, linewidth=cfg.fancy_lw,
            solid_capstyle="round")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_color(cfg.fancy_spine_color)
        ax.spines[side].set_linewidth(cfg.fancy_spine_lw)
    ax.set_ylim(bottom=0)
    ax.set_xlim(x.min(), x.max())
    return fig


# ----------------------------------------------------------------------
# The vary figures
# ----------------------------------------------------------------------
def shown(cfg: Config) -> dict:
    """The element switches actually in effect: all off in the bare version."""
    flags = {n: (False if cfg.bare else getattr(cfg, n)) for n in ELEMENTS}
    flags["fill_alpha"] = 0.0 if cfg.bare else cfg.fill_alpha
    return flags


def axis_margin(side: str, axis_shown: bool, tick_labels: bool, axis_label: bool) -> float:
    """Margin (cm) on the left or bottom side for an axis with the given elements."""
    margin = PAD_CM
    if axis_shown:
        margin += TICK_MARKS_CM
        if tick_labels:
            margin += TICK_LABELS_CM[side]
            if axis_label:
                margin += AXIS_LABEL_CM[side]
    return margin


def margins(show: dict) -> dict:
    """The margins (cm) of a variant with the elements in `show`."""
    left = axis_margin("left", show["show_y_axis"], show["show_tick_labels"], show["show_axis_labels"])
    if show["show_x_axis"] and show["show_tick_labels"]:
        left = max(left, FIRST_X_TICK_CM)
    return {
        "left": left,
        "bottom": axis_margin("bottom", show["show_x_axis"], show["show_tick_labels"],
                              show["show_axis_labels"]),
        "right": RIGHT_CM if (show["show_x_axis"] and show["show_tick_labels"]) else PAD_CM,
        "top": TOP_CM if (show["show_y_axis"] and show["show_tick_labels"]) else PAD_CM,
    }


def style_axes(ax, cfg: Config, show: dict) -> None:
    """Spines, ticks, tick numbers and axis labels, each only if switched on."""
    ax.spines["bottom"].set_visible(show["show_x_axis"])
    ax.spines["left"].set_visible(show["show_y_axis"])

    ax.set_xticks(cfg.x_ticks)
    ax.set_xticklabels([format_value(t) for t in cfg.x_ticks])
    if cfg.y_ticks is not None:
        ax.set_yticks(cfg.y_ticks)
        ax.set_yticklabels([format_value(t) for t in cfg.y_ticks])
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=2, steps=[1, 2, 4, 5, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: format_value(round(t, 10))))
    ax.tick_params(axis="x", bottom=show["show_x_axis"],
                   labelbottom=show["show_x_axis"] and show["show_tick_labels"])
    ax.tick_params(axis="y", left=show["show_y_axis"],
                   labelleft=show["show_y_axis"] and show["show_tick_labels"])

    if show["show_axis_labels"] and show["show_tick_labels"]:
        if show["show_x_axis"]:
            ax.set_xlabel(X_LABEL)
        if show["show_y_axis"]:
            ax.set_ylabel(Y_LABEL)


def plot_curves(cfg: Config, means, stds, labels, colors, fixed_text):
    """
    One Gaussian density per (mean, std) pair, with the optional elements
    switched on in the Config (see the docstring). Returns the figure.
    """
    show = shown(cfg)
    fig, ax = new_canvas(cfg.fig_width_cm, cfg.fig_height_cm, margins({k: True for k in show}), margins(show))
    ax.set_facecolor("none")
    x = np.linspace(*cfg.x_limits, cfg.n_grid)
    if cfg.curve_color is not None:
        colors = [cfg.curve_color] * len(means)

    for mean, std, label, color in zip(means, stds, labels, colors):
        y = gaussian(x, mean, std)
        if show["fill_alpha"] > 0:
            ax.fill_between(x, y, color=color, alpha=show["fill_alpha"], lw=0, zorder=1)
        ax.plot(x, y, color=color, lw=cfg.curve_lw, label=label, zorder=3, clip_on=False,
                solid_capstyle="round")
        if show["show_mean_lines"]:
            ax.plot([mean, mean], [0, gaussian(mean, mean, std)], color=color, lw=cfg.mean_line_lw,
                    ls="--", zorder=2, clip_on=False)
        if show["show_std_bars"]:
            # The inflection points of the bell are at mu +/- sigma.
            height = gaussian(mean + std, mean, std)
            ax.plot([mean - std, mean + std], [height, height], color=color, lw=cfg.std_bar_lw,
                    marker="|", markersize=8, markeredgewidth=cfg.std_bar_lw, zorder=2, clip_on=False)

    peak = max(gaussian(m, m, s) for m, s in zip(means, stds))
    ax.set_xlim(cfg.x_limits)
    ax.set_ylim(0.0, cfg.y_max if cfg.y_max is not None else cfg.y_headroom * peak)
    style_axes(ax, cfg, show)
    if show["show_legend"]:
        ax.legend(**LEGEND_KWARGS)
    if show["show_fixed_text"]:
        ax.text(s=fixed_text, transform=ax.transAxes, **FIXED_TEXT_KWARGS)
    return fig


def make_figure(cfg: Config):
    """The figure of cfg.figure."""
    if cfg.figure == "fancy":
        return plot_fancy(cfg)
    if cfg.figure == "vary_mean":
        # Varying the mean mu at fixed sigma.
        return plot_curves(
            cfg, means=cfg.means, stds=[cfg.fixed_std] * len(cfg.means),
            labels=[rf"$\mu = ${format_value(mu)}" for mu in cfg.means],
            colors=sample_colormap(cfg.cmap_mean, cfg.cmap_range_mean, len(cfg.means)),
            fixed_text=rf"$\sigma = ${format_value(cfg.fixed_std)}")
    if cfg.figure == "vary_std":
        # Varying the standard deviation sigma at fixed mu.
        return plot_curves(
            cfg, means=[cfg.fixed_mean] * len(cfg.stds), stds=cfg.stds,
            labels=[rf"$\sigma = ${format_value(s)}" for s in cfg.stds],
            colors=sample_colormap(cfg.cmap_std, cfg.cmap_range_std, len(cfg.stds)),
            fixed_text=rf"$\mu = ${format_value(cfg.fixed_mean)}")
    raise ValueError(f"figure must be 'fancy', 'vary_mean' or 'vary_std', not {cfg.figure!r}.")


def output_name(cfg: Config) -> str:
    """L1_gaussian_<name>, with _bare for a bare vary figure."""
    name = f"{STEM}_{cfg.name or cfg.figure}"
    return name + ("_bare" if cfg.bare and cfg.figure != "fancy" else "")


def save(fig, cfg: Config) -> None:
    """Save the figure as out_dir/<output_name>.<ext> in every format, with a transparent background."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in cfg.formats:
        path = cfg.out_dir / f"{output_name(cfg)}.{ext}"
        kwargs = {"dpi": cfg.png_dpi} if ext == "png" else {}
        save_figure(fig, path, transparent=True, **kwargs)
        print(f"Saved figure to {path}")


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    for overrides in figure_set:
        figure_cfg = replace(cfg, **overrides)
        save(make_figure(figure_cfg), figure_cfg)
    plt.show()


if __name__ == "__main__":
    main()
