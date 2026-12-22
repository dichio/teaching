"""
Lecture 5, slides 23-24: the logistic (sigmoid) function for different
parameter values, on a generic x axis (no dataset).

Slide figures (the default FIGURE_SET makes exactly these; results/, PDF):
    L5_logistic_vary_slope.pdf              beta_1 = 0.5, 1, 2, 5 at beta_0 = 0
    L5_logistic_vary_intercept.pdf          beta_0 = -4, -2, 0, 2 at beta_1 = 1
    L5_logistic_vary_intercept_minimal.pdf  the single curve beta_0 = 0,
                                            beta_1 = 1, minimal (it overlays
                                            the full figures on the slides)
Run: python
materials/slide_graphics/scripts/L5_logistic_parameters.py (from any working
directory); edit CONFIG / FIGURE_SET for other figures.

The model is

    P(Y = 1 | x) = sigma(beta_0 + beta_1 x),   sigma(z) = 1 / (1 + exp(-z)).

Two kinds of figure (Config.figure), saved separately so that they can be
placed independently on the slides:
    A  "varying the slope": beta_0 fixed (default 0), one curve per value
       of beta_1. The slope sets how sharp the transition from 0 to 1 is;
       with beta_0 = 0 every curve crosses 0.5 at x = 0.
    B  "varying the intercept": beta_1 fixed (default 1), one curve per
       value of beta_0. The intercept shifts the curve horizontally; each
       curve crosses 0.5 at x* = -beta_0 / beta_1, marked by a dot on the
       0.5 line in the colour of the curve.
Both: a thin dashed line at probability 0.5, y axis [0, 1] with ticks 0,
0.5 and 1, an x range wide enough to show the flat tails, a legend with
the varying parameter (one entry per curve, upper left, above the 0.5
line) and the fixed parameter as a text in the lower right corner (both
areas are empty in either figure). No title (the slide carries it), no
grid. The curves are not clipped at the axes, so the flat tails at 0 and
1 are drawn at full line width.
With minimal = True (Config), as in the penguins L5 scripts: no axis
labels, no legend and no fixed-parameter text, only the curves, the 0.5
line, the dots, the spines and the tick marks with their numbers.

Colours: sampled from Crameri's scientific colour maps (cmcrameri, in
requirements.txt), oslo for figure A and lajolla for figure B: one colour
per curve, evenly spaced over a sub-range of the map that leaves out its
near-black and near-white ends. The maps are perceptually uniform and
readable under colour-vision deficiency; the curves differ mainly in
lightness, from light (first value in the list) to dark (last value).

Layout: canvas of fig_width_cm x fig_height_cm with fixed margins in cm
(MARGINS_CM), so the two figures have identical plot areas and overlay
exactly. The minimal version keeps that same plot area with tighter
margins (MARGINS_MINIMAL_CM, tick numbers only), so its canvas is
smaller and it overlays the full version exactly. No tight_layout: the
margins are sized for the default labels.

Output: out_dir/<name>.pdf for each figure (<name>_minimal.pdf in the
minimal version, so the two never overwrite each other), PDF only (byte-stable, via
common.plot_style.save_figure()), with a transparent background (no
figure or axes fill), so the figure sits directly on the slide colour.

Notation: the y label P(Y = 1 | x) uses Y for the class label, an open
item in docs/notations.md (the penguins L5 figures write the probability
in words instead); it is the Y_LABEL constant below. Capital P is a
probability, not the density p(.), so it does not touch the p clash.
No randomness.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Make materials/ importable (for common/ and slide_graphics/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.plot_style import apply_style, new_canvas, save_figure  # noqa: E402
from slide_graphics.src.curves import format_value, sample_colormap  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"   # scripts/ -> sibling results/


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # Which figure: "slope" (A) or "intercept" (B); FIGURE_SET entries override it.
    figure: str = "slope"
    # Figure A: the slopes beta_1 drawn, at the fixed intercept beta_0.
    slopes: list = field(default_factory=lambda: [1.0])
    fixed_intercept: float = 0.0
    # Figure B: the intercepts beta_0 drawn, at the fixed slope beta_1.
    intercepts: list = field(default_factory=lambda: [0.0])
    fixed_slope: float = 1.0
    # Horizontal axis: range, ticks, number of grid points for the curves.
    x_limits: tuple = (-8.0, 8.0)
    x_ticks: list = field(default_factory=lambda: [-8, -4, 0, 4, 8])
    n_grid: int = 1000
    # Canvas size in cm (the course default for 2D figures).
    fig_width_cm: float = 12.0
    fig_height_cm: float = 8.0
    # Colours: a cmcrameri map per figure, sampled evenly from (start, end)
    # (0 = dark end, 1 = light end of both maps), first curve at start.
    cmap_slope: str = "oslo"
    cmap_range_slope: tuple = (0.7, 0.2)
    cmap_intercept: str = "lajolla"
    cmap_range_intercept: tuple = (0.75, 0.2)
    # Lines and markers.
    curve_lw: float = 2.5
    half_line_lw: float = 1.0          # the dashed line at 0.5
    half_line_color: str = "0.5"
    crossing_marker_size: float = 7.0  # points; the dots at x* in figure B
    # Minimal version: no axis labels, no legend, no text (ticks and numbers stay).
    minimal: bool = True
    # Output.
    name_slope: str = "L5_logistic_vary_slope"
    name_intercept: str = "L5_logistic_vary_intercept"
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The figures made by main(): each entry overrides CONFIG for one figure.
# Default: exactly the slide figures (L5 slides 23-24; see the docstring).
FIGURE_SET = [
    dict(figure="slope", slopes=[0.5, 1.0, 2.0, 5.0], minimal=False),
    dict(figure="intercept", intercepts=[-4.0, -2.0, 0.0, 2.0], minimal=False),
    dict(figure="intercept", intercepts=[0.0], minimal=True),
]

# Margins around the plot area (cm): tick numbers and axis label on the
# left and below, a little room on the right for the last tick number.
MARGINS_CM = {"left": 2.3, "right": 0.5, "bottom": 1.7, "top": 0.3}
# Minimal version: tick numbers only, plus a small pad.
MARGINS_MINIMAL_CM = {"left": 1.2, "right": 0.5, "bottom": 0.9, "top": 0.3}

X_LABEL = r"$x$"
Y_LABEL = r"$P(Y = 1 \mid x)$"     # Y for the class label: not fixed in docs/notations.md
Y_TICKS = [0.0, 0.5, 1.0]
Y_TICK_LABELS = ["0", "0.5", "1"]

LEGEND_KWARGS = dict(loc="upper left", frameon=False, borderaxespad=0.2, handlelength=1.4,
                     handletextpad=0.5, labelspacing=0.25)
# The fixed parameter: lower right corner, in axes coordinates.
FIXED_TEXT_KWARGS = dict(x=0.98, y=0.04, ha="right", va="bottom")


# ----------------------------------------------------------------------
# Model and figure
# ----------------------------------------------------------------------
def sigmoid(z: np.ndarray) -> np.ndarray:
    """The logistic function sigma(z) = 1 / (1 + exp(-z))."""
    return 1.0 / (1.0 + np.exp(-z))


def plot_curves(cfg: Config, intercepts, slopes, labels, colors, fixed_text, mark_crossings: bool):
    """
    One logistic curve per (intercept, slope) pair, with the dashed 0.5
    line, the axes, the legend and the fixed parameter (fixed_text; no
    axis labels, legend or text in the minimal version); with
    mark_crossings, a dot where each curve crosses 0.5, at
    x* = -intercept / slope. Returns the figure.
    """
    fig, ax = new_canvas(cfg.fig_width_cm, cfg.fig_height_cm, MARGINS_CM,
                         MARGINS_MINIMAL_CM if cfg.minimal else MARGINS_CM)
    x = np.linspace(*cfg.x_limits, cfg.n_grid)

    ax.axhline(0.5, color=cfg.half_line_color, lw=cfg.half_line_lw, ls="--", zorder=1)
    for intercept, slope, label, color in zip(intercepts, slopes, labels, colors):
        ax.plot(x, sigmoid(intercept + slope * x), color=color, lw=cfg.curve_lw, label=label, zorder=2,
                clip_on=False)
        if mark_crossings:
            ax.plot(-intercept / slope, 0.5, "o", color=color, markersize=cfg.crossing_marker_size,
                    markeredgecolor="white", markeredgewidth=0.8, zorder=3, clip_on=False)

    ax.set_xlim(cfg.x_limits)
    ax.set_xticks(cfg.x_ticks)
    ax.set_xticklabels([format_value(t) for t in cfg.x_ticks])
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks(Y_TICKS)
    ax.set_yticklabels(Y_TICK_LABELS)
    if cfg.minimal:
        return fig
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.legend(**LEGEND_KWARGS)
    ax.text(s=fixed_text, transform=ax.transAxes, **FIXED_TEXT_KWARGS)
    return fig


def save(fig, cfg: Config, name: str) -> None:
    """Save the figure as out_dir/<name>.pdf (<name>_minimal.pdf), with a transparent background."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    path = cfg.out_dir / f"{name}{'_minimal' if cfg.minimal else ''}.pdf"
    save_figure(fig, path, transparent=True)
    print(f"Saved figure to {path}")


def make_figure(cfg: Config) -> None:
    """The figure of cfg.figure, saved."""
    if cfg.figure == "slope":
        # Figure A: varying the slope beta_1 at fixed beta_0.
        fig = plot_curves(
            cfg,
            intercepts=[cfg.fixed_intercept] * len(cfg.slopes),
            slopes=cfg.slopes,
            labels=[rf"$\beta_1 = ${format_value(b1)}" for b1 in cfg.slopes],
            colors=sample_colormap(cfg.cmap_slope, cfg.cmap_range_slope, len(cfg.slopes)),
            fixed_text=rf"$\beta_0 = ${format_value(cfg.fixed_intercept)}",
            mark_crossings=False,
        )
        save(fig, cfg, cfg.name_slope)
    elif cfg.figure == "intercept":
        # Figure B: varying the intercept beta_0 at fixed beta_1, crossings marked.
        fig = plot_curves(
            cfg,
            intercepts=cfg.intercepts,
            slopes=[cfg.fixed_slope] * len(cfg.intercepts),
            labels=[rf"$\beta_0 = ${format_value(b0)}" for b0 in cfg.intercepts],
            colors=sample_colormap(cfg.cmap_intercept, cfg.cmap_range_intercept, len(cfg.intercepts)),
            fixed_text=rf"$\beta_1 = ${format_value(cfg.fixed_slope)}",
            mark_crossings=True,
        )
        save(fig, cfg, cfg.name_intercept)
    else:
        raise ValueError(f"figure must be 'slope' or 'intercept', not {cfg.figure!r}.")


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """One figure per FIGURE_SET entry (CONFIG with the entry's fields overridden)."""
    apply_style()
    for overrides in figure_set:
        make_figure(replace(cfg, **overrides))
    plt.show()


if __name__ == "__main__":
    main()
