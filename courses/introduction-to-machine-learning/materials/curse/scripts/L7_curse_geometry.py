"""
Lecture 6, slide 35: the geometry of the curse of dimensionality, three
figures saved separately (ESL 2.5), all for data spread uniformly over the
unit p-ball (radius 1, centred at the origin).

Slide figures (the default figure_set makes exactly these; full versions,
results/, PDF, with one common report L7_curse_geometry.txt):
    L7_curse_side_length.pdf       L6 slide 35
    L7_curse_nearest_distance.pdf  L6 slide 35
    L7_curse_boundary.pdf          L6 slide 35
The figure names start with L7_ although Lecture 6 is the first to use
them. Run: python
materials/curse/scripts/L7_curse_geometry.py (from any working directory).

A  "side_length": the radius of the ball, centred at the centre, that
   captures a fraction r of the data is

       e_p(r) = r^(1/p),

   since a ball of radius e holds a share e^p of the volume of the unit
   ball. Drawn against r in (0, 1] for p in Config.side_length_dims (1, 2,
   3, 10), with a dashed vertical line at r = Config.marked_fraction (0.1)
   and a dot on each curve there. ESL's numbers (ESL Fig. 2.6, the same
   formula for the side of a sub-cube of the unit cube): e_10(0.01) = 0.63,
   e_10(0.1) = 0.80: to capture 1% or 10% of the data in 10 dimensions, the
   neighbourhood must reach 63% or 80% of the way to the boundary in every
   direction, so it is no longer local. (The figure is named side_length
   after ESL's cube side, though it shows a radius.)
B  "nearest_distance": the median distance from the centre of the unit
   p-ball to the nearest of n points drawn uniformly in it is

       d(p, n) = (1 - (1/2)^(1/n))^(1/p)      (ESL eq. 2.24),

   drawn against p = 1..20 for n in Config.nearest_sizes (100, 1000,
   10000), with a dashed line at 0.5, "halfway to the boundary" (legend:
   "half the radius"). ESL's
   number: d(10, 500) = 0.52, i.e. the nearest point is more than halfway
   to the boundary. (Derivation: the distance R of one uniform point from
   the centre has P(R <= d) = d^p, so P(min of n distances > d) =
   (1 - d^p)^n; setting it to 1/2 gives d(p, n).)
C  "boundary": the fraction of uniform points in the unit p-ball that lie
   within eps of its surface (at distance more than 1 - eps from the
   centre) is

       1 - (1 - eps)^p,

   drawn against p = 1..20 for eps in Config.boundary_eps (0.01, 0.05,
   0.1; the legend writes eps as a Greek epsilon), with a dashed vertical
   line at p = Config.boundary_marked_dim (10): in high dimension almost
   every point is near the boundary, where prediction is extrapolation
   (ESL 2.5).

Monte Carlo check (report only): each formula is compared with a seeded
brute-force estimate for a few cells, all with the same sampler of uniform
points in the unit p-ball, uniform_ball() (a direction from N(0, I),
normalised, times a radius U^(1/p)):
    A  M uniform points in the ball; the share within e_p(r) of the centre
       (should be r);
    B  M_B replications of n uniform points in the ball; the median over
       replications of the smallest distance to the centre;
    C  M uniform points in the ball; the share within eps of the surface.
RNG: one generator per cell, rng_for(random_seed, STREAM_EXTRA, panel,
cell index) = np.random.default_rng([random_seed, 3, panel, cell])
(below; panel 0, 1, 2 for A, B, C; cells
in the order of the Config lists). Each call of uniform_ball(rng, m, p)
draws the m x p Gaussian directions, then the m radii: A and C call it
once per cell (m = M), B once per replication (m = n). The figures
themselves have no randomness.

Colours: one per curve, sampled from Crameri's sequential map lajolla
(cmcrameri), light to dark as p, n or eps grows (sequential_colors()
below). Layout: 12 x 8 cm canvas, plot area at fixed margins in cm (the
L6 layout of common/plot_style.py, new_curse_figure() below), no title, no grid, legend in the
empty area of each figure (A lower right, B and C upper left).

Output (results/): L7_curse_<name>.pdf and a common report
L7_curse_geometry.txt (formulas, the analytic values and the Monte Carlo
check, the seed).

Notation: p = number of features (dimension), n = number of points, r =
fraction of the data; e_p(r) and d(p, n) as in ESL (e_p(r) is here a
radius, not ESL's cube side). No k-NN fit here, so
no k.

With minimal = True the figures are saved without any text (no axis
labels, tick numbers, legends or annotations; common/plot_style.py
strip_text()), on the same canvas and plot area, as <name>_minimal.pdf;
the report and the table are written as without it.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cmcrameri.cm as cmc
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Make materials/ importable (for common/), whatever the working directory
# the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import (  # noqa: E402
    L6_FIGSIZE_CM, L6_LEGEND_KWARGS, L6_MARGINS_CM, REFERENCE_LINE_KWARGS, apply_style, new_figure_margins_cm,
    save_pdf,
)

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"   # scripts/ -> sibling results/


# ----------------------------------------------------------------------
# Canvas, colours and random streams
# ----------------------------------------------------------------------
# Canvas and fixed margins (cm), and the legend style (no frame, compact,
# placed in an empty area): the Lecture 6 line-plot layout of
# common/plot_style.py.
FIGSIZE_CM = L6_FIGSIZE_CM
MARGINS_CM = L6_MARGINS_CM
LEGEND_KWARGS = L6_LEGEND_KWARGS
LINE_LW = 2.0

# Default seed: the date of the Lecture 6 it was written for, 22/10/2026.
DEFAULT_SEED = 22102026
# Stream identifier for the Monte Carlo check (the second entry of every seed list, see rng_for()).
STREAM_EXTRA = 3


def rng_for(random_seed: int, stream: int, *indices: int) -> np.random.Generator:
    """
    Independent generator for (random_seed, stream, *indices):
    np.random.default_rng([random_seed, stream, *indices]), a SeedSequence
    over the whole list, so each cell of the check gets its own generator
    and no result depends on the order of the loops.
    """
    return np.random.default_rng([int(random_seed), int(stream), *(int(i) for i in indices)])


def sequential_colors(n_colors: int, name: str = "lajolla", value_range: tuple = (0.8, 0.25)) -> list:
    """
    n_colors evenly spaced colours of the cmcrameri sequential map `name`
    (perceptually uniform, colour-vision-deficiency safe), from
    value_range[0] (light) to value_range[1] (dark), leaving out the
    near-white and near-black ends: for curves of an ordered parameter.
    """
    colormap = getattr(cmc, name)
    if n_colors == 1:
        return [colormap(value_range[1])]
    return [colormap(v) for v in np.linspace(*value_range, n_colors)]


def new_curse_figure(width_cm: float = FIGSIZE_CM[0], height_cm: float = FIGSIZE_CM[1],
                     margins_cm: dict = None):
    """(fig, ax) on the curse canvas: fixed size and margins in cm."""
    return new_figure_margins_cm(width_cm, height_cm, margins_cm or MARGINS_CM)


def figure_lines(width_cm: float = FIGSIZE_CM[0], height_cm: float = FIGSIZE_CM[1],
                 margins_cm: dict = None) -> list:
    """Report line on the canvas and plot area."""
    m = margins_cm or MARGINS_CM
    return [f"  figure         : PDF, {width_cm:g} x {height_cm:g} cm canvas, plot area "
            f"{width_cm - m['left'] - m['right']:g} x {height_cm - m['bottom'] - m['top']:g} cm "
            f"at fixed margins {m}"]


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # Figures made (default: the three slide figures).
    figure_set: list = field(default_factory=lambda: ["side_length", "nearest_distance", "boundary"])
    # A: dimensions drawn, and the fraction marked by the dashed line and dots.
    side_length_dims: list = field(default_factory=lambda: [1, 2, 3, 10])
    marked_fraction: float = 0.1
    # B: sample sizes drawn, against p = 1..max_dim.
    nearest_sizes: list = field(default_factory=lambda: [100, 1000, 10000])
    max_dim: int = 20
    # C: distances to the boundary drawn, and the dimension marked by the dashed line.
    boundary_eps: list = field(default_factory=lambda: [0.01, 0.05, 0.1])
    boundary_marked_dim: int = 10
    # Monte Carlo check (report only).
    random_seed: int = DEFAULT_SEED
    mc_points: int = 200_000                  # A and C: uniform points in the ball per cell
    mc_replications: int = 2_000              # B: replications per cell
    mc_side_cells: list = field(default_factory=lambda: [(1, 0.1), (2, 0.1), (10, 0.01), (10, 0.1)])
    mc_nearest_cells: list = field(default_factory=lambda: [(1, 100), (2, 100), (10, 500), (10, 1000), (20, 1000)])
    mc_boundary_cells: list = field(default_factory=lambda: [(2, 0.05), (10, 0.05), (20, 0.05), (10, 0.1)])
    n_grid: int = 500
    minimal: bool = False                 # no text at all (labels, numbers, legends); same layout; <name>_minimal.pdf
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

FIGURES = ("side_length", "nearest_distance", "boundary")
STEM_PREFIX = "L7_curse_"
REPORT_STEM = "L7_curse_geometry"
DOT_KWARGS = dict(marker="o", ms=6, mec="white", mew=1.0, zorder=5, ls="")


# ----------------------------------------------------------------------
# Formulas
# ----------------------------------------------------------------------
def capture_radius(fraction, dim: int):
    """e_p(r) = r^(1/p): radius of the centred ball holding a fraction r of uniform data in the unit p-ball."""
    return np.asarray(fraction, dtype=float) ** (1.0 / dim)


def median_nearest_distance(dim, n: int):
    """d(p, n) = (1 - (1/2)^(1/n))^(1/p) (ESL eq. 2.24)."""
    return (1.0 - 0.5 ** (1.0 / n)) ** (1.0 / np.asarray(dim, dtype=float))


def boundary_fraction(dim, eps: float):
    """1 - (1 - eps)^p: share of uniform points in the unit p-ball within eps of its surface."""
    return 1.0 - (1.0 - eps) ** np.asarray(dim, dtype=float)


# ----------------------------------------------------------------------
# Monte Carlo check
# ----------------------------------------------------------------------
def uniform_ball(rng: np.random.Generator, n: int, dim: int) -> np.ndarray:
    """
    (n, p) points drawn uniformly in the unit p-ball: a uniform direction
    (an N(0, I) draw, normalised) times a radius U^(1/p), U ~ U(0, 1), since
    P(R <= d) = d^p. Draw order: the n x p Gaussian directions, then the n
    radii.
    """
    directions = rng.standard_normal((n, dim))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return directions * rng.random(n)[:, None] ** (1.0 / dim)


def mc_capture_radius(dim: int, fraction: float, cfg: Config, cell: int) -> float:
    """Share of M uniform points of the unit p-ball within e_p(r) of the centre (should be r)."""
    points = uniform_ball(rng_for(cfg.random_seed, STREAM_EXTRA, 0, cell), cfg.mc_points, dim)
    return float(np.mean(np.linalg.norm(points, axis=1) <= capture_radius(fraction, dim)))


def mc_nearest_distance(dim: int, n: int, cfg: Config, cell: int) -> float:
    """Median over replications of the smallest distance to the centre of n uniform points in the unit p-ball."""
    rng = rng_for(cfg.random_seed, STREAM_EXTRA, 1, cell)
    smallest = np.empty(cfg.mc_replications)
    for r in range(cfg.mc_replications):
        smallest[r] = np.linalg.norm(uniform_ball(rng, n, dim), axis=1).min()
    return float(np.median(smallest))


def mc_boundary(dim: int, eps: float, cfg: Config, cell: int) -> float:
    """Share of M uniform points of the unit p-ball within eps of its surface (distance > 1 - eps from the centre)."""
    points = uniform_ball(rng_for(cfg.random_seed, STREAM_EXTRA, 2, cell), cfg.mc_points, dim)
    return float(np.mean(np.linalg.norm(points, axis=1) > 1.0 - eps))


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def plot_side_length(cfg: Config) -> list:
    """Figure A: the capture radius e_p(r) against r, one curve per p, dashed line and dots at marked_fraction."""
    fig, ax = new_curse_figure()
    fraction = np.linspace(1e-4, 1.0, cfg.n_grid)
    colors = sequential_colors(len(cfg.side_length_dims))
    handles = []
    ax.axvline(cfg.marked_fraction, **REFERENCE_LINE_KWARGS)
    for dim, color in zip(cfg.side_length_dims, colors):
        ax.plot(fraction, capture_radius(fraction, dim), color=color, lw=LINE_LW, zorder=3, clip_on=False)
        ax.plot([cfg.marked_fraction], [capture_radius(cfg.marked_fraction, dim)], color=color, **DOT_KWARGS)
        handles.append(Line2D([], [], color=color, lw=LINE_LW))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("fraction of the data captured $r$")
    ax.set_ylabel("radius")
    ax.legend(handles, [f"$p$ = {d}" for d in cfg.side_length_dims], loc="lower right", **LEGEND_KWARGS)
    return save_pdf(fig, cfg.out_dir, STEM_PREFIX + "side_length", minimal=cfg.minimal)


def plot_nearest_distance(cfg: Config) -> list:
    """Figure B: d(p, n) against p, one curve per n, dashed line at 0.5."""
    fig, ax = new_curse_figure()
    dims = np.arange(1, cfg.max_dim + 1)
    colors = sequential_colors(len(cfg.nearest_sizes))
    handles = []
    ax.axhline(0.5, **REFERENCE_LINE_KWARGS)
    for n, color in zip(cfg.nearest_sizes, colors):
        ax.plot(dims, median_nearest_distance(dims, n), color=color, lw=LINE_LW, marker="o", ms=4,
                zorder=3, clip_on=False)
        handles.append(Line2D([], [], color=color, lw=LINE_LW, marker="o", ms=4))
    ax.set_xlim(0, cfg.max_dim + 0.5)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("number of features $p$")
    ax.set_ylabel("nearest distance")
    # Legend in the empty upper-left corner; the dashed line is "half the
    # radius", i.e. halfway from the centre to the boundary.
    handles.append(Line2D([], [], **REFERENCE_LINE_KWARGS))
    labels = [f"$n$ = {n:,}".replace(",", " ") for n in cfg.nearest_sizes] + ["half the radius"]
    ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1.05), **LEGEND_KWARGS)
    return save_pdf(fig, cfg.out_dir, STEM_PREFIX + "nearest_distance", minimal=cfg.minimal)


def plot_boundary(cfg: Config) -> list:
    """Figure C: 1 - (1 - eps)^p against p, one curve per eps, dashed line at boundary_marked_dim."""
    fig, ax = new_curse_figure()
    dims = np.arange(1, cfg.max_dim + 1)
    colors = sequential_colors(len(cfg.boundary_eps))
    handles = []
    ax.axvline(cfg.boundary_marked_dim, **REFERENCE_LINE_KWARGS)
    for eps, color in zip(cfg.boundary_eps, colors):
        ax.plot(dims, boundary_fraction(dims, eps), color=color, lw=LINE_LW, marker="o", ms=4,
                zorder=3, clip_on=False)
        handles.append(Line2D([], [], color=color, lw=LINE_LW, marker="o", ms=4))
    ax.set_xlim(0, cfg.max_dim + 0.5)
    ax.set_ylim(0, 1)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("number of features $p$")
    ax.set_ylabel("share near boundary")
    # Legend in the empty upper-left corner, above the curves.
    ax.legend(handles, [rf"$\varepsilon$ = {eps:g}" for eps in cfg.boundary_eps], loc="upper left",
              bbox_to_anchor=(0.0, 1.05), **LEGEND_KWARGS)
    return save_pdf(fig, cfg.out_dir, STEM_PREFIX + "boundary", minimal=cfg.minimal)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def format_report(cfg: Config, canvas_warnings: list) -> list:
    lines = [
        "=== L7 curse of dimensionality: geometry (ESL 2.5) ===",
        f"  figures        : {', '.join(STEM_PREFIX + name for name in cfg.figure_set)}",
        f"  random_seed    : {cfg.random_seed} (Monte Carlo check only; the figures are analytic)",
        "  k              : no k-NN fit in this script (in Lecture 6 k is never tuned)",
        *figure_lines(),
        "",
        "--- A: radius e_p(r) = r^(1/p) of the centred ball holding a fraction r of uniform points in the "
        "unit p-ball ---",
    ]
    for dim in cfg.side_length_dims:
        lines.append(f"  p = {dim:>2}: e_p(0.01) = {capture_radius(0.01, dim):.4f}, "
                     f"e_p({cfg.marked_fraction:g}) = {capture_radius(cfg.marked_fraction, dim):.4f}")
    lines.append("  ESL: e_10(0.01) = 0.63, e_10(0.1) = 0.80 (ESL Fig. 2.6: the same formula, for the side of a "
                 "sub-cube of the unit cube)")
    lines.append(f"  Monte Carlo ({cfg.mc_points} uniform points in the ball per cell): share within e_p(r) of the "
                 "centre")
    for cell, (dim, fraction) in enumerate(cfg.mc_side_cells):
        lines.append(f"    p = {dim:>2}, r = {fraction:<5g}: analytic {fraction:.4f}, "
                     f"Monte Carlo {mc_capture_radius(dim, fraction, cfg, cell):.4f}")

    lines += ["", "--- B: median distance to the nearest of n uniform points in the unit p-ball, "
                  "d(p, n) = (1 - 0.5^(1/n))^(1/p) (ESL 2.24) ---"]
    for n in cfg.nearest_sizes:
        values = median_nearest_distance(np.arange(1, cfg.max_dim + 1), n)
        first_half = int(np.argmax(values > 0.5)) + 1 if np.any(values > 0.5) else None
        lines.append(f"  n = {n:>6}: d(1) = {values[0]:.4f}, d(2) = {values[1]:.4f}, d(10) = {values[9]:.4f}, "
                     f"d({cfg.max_dim}) = {values[-1]:.4f}; first p with d > 0.5: {first_half}")
    lines.append(f"  ESL: d(10, 500) = 0.52 (here {float(median_nearest_distance(10, 500)):.4f})")
    lines.append(f"  Monte Carlo ({cfg.mc_replications} replications per cell): median smallest distance")
    for cell, (dim, n) in enumerate(cfg.mc_nearest_cells):
        lines.append(f"    p = {dim:>2}, n = {n:>5}: analytic {float(median_nearest_distance(dim, n)):.4f}, "
                     f"Monte Carlo {mc_nearest_distance(dim, n, cfg, cell):.4f}")

    lines += ["", "--- C: fraction of uniform points of the unit p-ball within eps of its surface, "
                  "1 - (1 - eps)^p ---"]
    for eps in cfg.boundary_eps:
        lines.append(f"  eps = {eps:<5g}: p = 1 {float(boundary_fraction(1, eps)):.4f}, "
                     f"p = 10 {float(boundary_fraction(10, eps)):.4f}, "
                     f"p = {cfg.max_dim} {float(boundary_fraction(cfg.max_dim, eps)):.4f}")
    lines.append(f"  Monte Carlo ({cfg.mc_points} uniform points in the ball per cell): share within eps of "
                 "the surface")
    for cell, (dim, eps) in enumerate(cfg.mc_boundary_cells):
        lines.append(f"    p = {dim:>2}, eps = {eps:<5g}: analytic {float(boundary_fraction(dim, eps)):.4f}, "
                     f"Monte Carlo {mc_boundary(dim, eps, cfg, cell):.4f}")
    lines += ["", "  RNG: one generator per Monte Carlo cell, rng_for(random_seed, STREAM_EXTRA = 3, "
                  "panel, cell) with panel 0/1/2 for A/B/C; uniform ball points by uniform_ball() "
                  "(Gaussian directions, then radii)",
              "  figure warnings: " + ("; ".join(canvas_warnings) if canvas_warnings else "none")]
    return lines


PLOTTERS = {"side_length": plot_side_length, "nearest_distance": plot_nearest_distance,
            "boundary": plot_boundary}


def main(cfg: Config = CONFIG) -> None:
    unknown = [name for name in cfg.figure_set if name not in FIGURES]
    if unknown:
        raise ValueError(f"unknown figure(s) {unknown}; choose from {FIGURES}.")
    apply_style()
    canvas_warnings = []
    for name in cfg.figure_set:
        canvas_warnings += PLOTTERS[name](cfg)
    log = Report()
    log("\n".join(format_report(cfg, canvas_warnings)))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / f"{REPORT_STEM}.txt")
    plt.show()


if __name__ == "__main__":
    main()
