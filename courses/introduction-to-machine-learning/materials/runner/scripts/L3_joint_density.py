"""
Lecture 3, slides 8-9, 12-13 and 15-19 (and Lecture 4, slide 3): the exact
joint density p(d, y) of race distance d and pace y, as a heatmap, with its
colour bar; the setting of the prediction problem (decision theory).

Density (exact: no simulation, no kernel smoothing):

    p(d, y) = p_d(d) * Normal(y; f*(d), sigma^2)

    f*(d)  = 60 / (k * d^(-gamma))   the distance-only power law: the
                                     regression function of this model (the
                                     weekly-volume and terrain terms of the
                                     runner_pace_multi preset are NOT included)
    p_d(d) = 1 / (d_max - d_min) on [d_min, d_max], 0 outside (uniform
                                     distance, NOT the mixture of the sampler)
The parameters (k, gamma, sigma = noise_sd, d_min, d_max) are read from the
runner_pace_multi preset of runner/src/generator.py (the same in both
presets). The script checks numerically that p_d and p(d, y) integrate to 1.

Figures (results/, PDF and a 300 dpi PNG, common.plot_style.save_pdf_png):
    L3_joint_density.pdf           L3 slides 8-9, 12-13, 15-19; L4 slide 3: the
                                   heatmap over the distance range and the
                                   pace range of f* widened by y_margin_sd sigma,
                                   Crameri lajolla, no labels, M:SS pace ticks;
                                   12 x 8 cm with the axes box of L4_runner_ols.py's
                                   2D figures (checked), so the two line up
    L3_joint_density_colorbar.pdf  the colour bar alone, its length that of the
                                   heatmap's axes box (0.40 x 6.12 cm; the
                                   slide shows it in an earlier style, 0.38 x
                                   6.58 cm)
    (L3_joint_density_regfun.pdf   option, on no slide: f*(d) drawn as a thin
                                   white line with a dark outline)
The default FIGURE_SET makes exactly the slide figures. Report
(results/L3_joint_density.txt, also printed): the normalization integrals,
the colour scale and limits, the dimension check, the colour bar size.

Run: python materials/runner/scripts/L3_joint_density.py (from any working
directory). No randomness.

Notation: d the distance, y the pace, p(d, y) the joint density (p for a
density, as on the slides); f*(d) the regression function, as on the
L3 slides. Code: density_values, true_pace.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np
import matplotlib.patheffects as pe
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter

try:
    from cmcrameri import cm as crameri_cm
except ImportError:
    # No silent fallback to another colormap: the course figures use lajolla.
    print("pip install cmcrameri")
    raise SystemExit(1)

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Single sources of truth: generative parameters from runner/src/generator.py,
# figure size / layout / styling helpers from runner/src/analysis.py and
# runner/src/ols.py (the same ones L4_runner_ols.py uses).
from common.data_io import Report  # noqa: E402
from common.plot_style import apply_style, new_figure_cm, save_pdf_png, tight_layout  # noqa: E402
from runner.src.analysis import (  # noqa: E402
    DATA_DIR, RESULTS_DIR, Y_COL, format_pace_mmss, load_data, new_figure,
)
from runner.src.generator import PRESETS, true_pace  # noqa: E402
from runner.src.ols import build_features, plot_2d  # noqa: E402

DATA_PATH = DATA_DIR / "runner_pace_multi.csv"   # training data of the reference 2D figure
OUT_DIR = RESULTS_DIR
GEN_CONFIG = PRESETS["runner_pace_multi"]
STEM = "L3_joint_density"


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # Main figure overlays (may differ per FIGURE_SET entry)
    show_regression_function: bool = False     # overlay f*(d) = pace_true(d)
    regression_color: str = "white"            # f*(d) line colour ...
    regression_lw: float = 1.0                 # ... and width (pt)
    regression_outline_color: str = "#404040"  # thin dark outline, so the line reads on light and dark cells
    regression_outline_lw: float = 0.5         # outline thickness (pt) on each side of the line

    # Run-level settings, shared by every figure of one run (main figures and
    # colorbar must agree), so they are always taken from CONFIG itself,
    # not from FIGURE_SET overrides.
    reverse_colormap: bool = False               # True: lajolla_r (light at zero density); False: lajolla
    y_margin_sd: float = 3.5                   # pace margin beyond the pace_true range, in noise sd
    n_grid_d: int = 600                        # heatmap resolution along distance (cells)
    n_grid_y: int = 400                        # heatmap resolution along pace (cells)

    # Colorbar figure
    colorbar_orientation: str = "vertical"     # "vertical" or "horizontal"
    colorbar_thickness_cm: float = 0.4         # bar thickness (cm); its length = main axes box
    colorbar_show_ticks: bool = False          # False: bare low -> high scale; True: ticks at 0 and vmax
    colorbar_label_margin_cm: float = 1.6      # extra room for tick labels (cm), only with ticks
    # Room at the bar ends for the end labels (cm), only with ticks; None = by
    # orientation (0.2 vertical: half a label height; 0.8 horizontal: half a label width).
    colorbar_end_pad_cm: float = None

    out_dir: Path = OUT_DIR


CONFIG = Config()

# Main figures produced by main(): each entry overrides CONFIG for one
# heatmap; one colour bar figure per run, in addition. Default: the slide figures.
FIGURE_SET = [
    dict(),                                    # L3_joint_density: L3 8-19, L4 3
    # dict(show_regression_function=True),     # L3_joint_density_regfun: on no slide
]


# ----------------------------------------------------------------------
# Exact density
# ----------------------------------------------------------------------
def distance_density(d: np.ndarray, cfg=GEN_CONFIG) -> np.ndarray:
    """p_d(d) = 1 / (dist_max - dist_min) on [dist_min, dist_max], 0 outside."""
    d = np.asarray(d, dtype=float)
    in_support = (d >= cfg.dist_min_km) & (d <= cfg.dist_max_km)
    return in_support / (cfg.dist_max_km - cfg.dist_min_km)


def joint_density(d: np.ndarray, y: np.ndarray, cfg=GEN_CONFIG) -> np.ndarray:
    """p(d, y) = p_d(d) * Normal(y; pace_true(d), noise_sd^2); d and y are broadcast."""
    d = np.asarray(d, dtype=float)
    y = np.asarray(y, dtype=float)
    # pace_true is only defined for d > 0; p_d is zero outside the support anyway.
    mean = true_pace(np.where(d > 0, d, 1.0), cfg)
    sd = cfg.noise_sd
    normal = np.exp(-0.5 * ((y - mean) / sd) ** 2) / (np.sqrt(2 * np.pi) * sd)
    return distance_density(d, cfg) * normal


def check_normalization(cfg=GEN_CONFIG) -> tuple[float, float]:
    """
    Assert numerically (midpoint rule) that p_d integrates to 1 over its
    support, and that the joint density integrates to ~1 on a grid covering
    its support: distance range x (pace_true range +/- 8 noise sd).
    Returns both integrals.
    """
    d_edges = np.linspace(cfg.dist_min_km, cfg.dist_max_km, 20_001)
    d_mid, d_width = 0.5 * (d_edges[:-1] + d_edges[1:]), np.diff(d_edges)
    int_p_d = float(np.sum(distance_density(d_mid, cfg) * d_width))
    assert abs(int_p_d - 1.0) < 1e-9, f"p_d integrates to {int_p_d}, not 1"

    pace_range = true_pace(np.array([cfg.dist_min_km, cfg.dist_max_km]), cfg)
    y_edges = np.linspace(pace_range.min() - 8 * cfg.noise_sd, pace_range.max() + 8 * cfg.noise_sd, 4001)
    y_mid, y_width = 0.5 * (y_edges[:-1] + y_edges[1:]), np.diff(y_edges)
    density_values = joint_density(d_mid[None, :], y_mid[:, None], cfg)
    int_joint = float(np.sum(density_values * d_width[None, :] * y_width[:, None]))
    assert abs(int_joint - 1.0) < 1e-4, f"joint density integrates to {int_joint}, not ~1"
    return int_p_d, int_joint


def population_limits(y_margin_sd: float, cfg=GEN_CONFIG) -> tuple[tuple, tuple]:
    """Axis limits from the population (not from any sample): the distance
    support, and the pace_true range widened by y_margin_sd noise sd."""
    xlim = (cfg.dist_min_km, cfg.dist_max_km)
    ylim = (float(true_pace(cfg.dist_min_km, cfg)) - y_margin_sd * cfg.noise_sd,
            float(true_pace(cfg.dist_max_km, cfg)) + y_margin_sd * cfg.noise_sd)
    return xlim, ylim


def density_grid(xlim, ylim, n_grid_d: int, n_grid_y: int, cfg=GEN_CONFIG):
    """
    Cell edges and the density at the cell centres over [xlim] x [ylim].
    Computed once per run; its maximum is the shared vmax of the heatmaps
    and the colorbar. Returns (d_edges, y_edges, density[n_y, n_d]).
    """
    d_edges = np.linspace(*xlim, n_grid_d + 1)
    y_edges = np.linspace(*ylim, n_grid_y + 1)
    d_mid = 0.5 * (d_edges[:-1] + d_edges[1:])
    y_mid = 0.5 * (y_edges[:-1] + y_edges[1:])
    return d_edges, y_edges, joint_density(d_mid[None, :], y_mid[:, None], cfg)


def get_colormap(reverse_colormap: bool):
    """Crameri lajolla; reversed (light at zero density) if reverse_colormap."""
    return crameri_cm.lajolla_r if reverse_colormap else crameri_cm.lajolla


# ----------------------------------------------------------------------
# Reference 2D figure from L4_runner_ols.py
# ----------------------------------------------------------------------
def reference_2d_figure():
    """
    Build L4_runner_ols's 2D pace-vs-distance figure (training data, raw
    distance, no overlays) exactly as L4_runner_ols.make_plot() does, without
    saving it. Only its figure size and axes box are used, as the target
    of check_dimensions() (its limits come from the sample and are not used).
    """
    train_df, _ = load_data(DATA_PATH)
    regressors = ["distance"]
    X_train = build_features(train_df, regressors, "raw")
    y_train = train_df[Y_COL].to_numpy()
    fig, ax = new_figure()
    plot_2d(ax, None, regressors, "raw", X_train, y_train, train_df, None, None, None,
            False, False, False)
    tight_layout(fig)
    return fig, ax


def check_dimensions(fig_ref, ax_ref, fig, ax, log, tol: float = 1e-6) -> None:
    """Assert the figure size and the main axes box match the L4_runner_ols reference (reported to log)."""
    size_ref, size = fig_ref.get_size_inches(), fig.get_size_inches()
    box_ref, box = ax_ref.get_position().bounds, ax.get_position().bounds
    size_ok = np.allclose(size_ref, size, atol=tol, rtol=0)
    box_ok = np.allclose(box_ref, box, atol=tol, rtol=0)
    fmt = lambda values: "(" + ", ".join(f"{v:.6f}" for v in values) + ")"
    log(f"  figure size (cm) : {fmt(size * 2.54)} vs L4_runner_ols {fmt(size_ref * 2.54)}"
        f"  -> {'OK' if size_ok else 'MISMATCH'}")
    log(f"  axes box (fig)   : {fmt(box)} vs L4_runner_ols {fmt(box_ref)}"
        f"  -> {'OK' if box_ok else 'MISMATCH'}")
    assert size_ok and box_ok, "joint-density figure does not match L4_runner_ols's 2D figure dimensions"


# ----------------------------------------------------------------------
# Filename scheme
# ----------------------------------------------------------------------
def build_basename(show_regression_function: bool) -> str:
    """Output name from the toggles: "L3_joint_density", "L3_joint_density_regfun"."""
    return STEM + ("_regfun" if show_regression_function else "")


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def make_plot(
    grid: tuple,
    vmax: float,
    cmap,
    axes_box: tuple = None,
    show_regression_function: bool = False,
    regression_color: str = "white",
    regression_lw: float = 1.0,
    regression_outline_color: str = "#404040",
    regression_outline_lw: float = 0.5,
    out_dir: Path = OUT_DIR,
):
    """
    Heatmap of the exact joint density on the precomputed grid
    (d_edges, y_edges, density), with colour scale [0, vmax].

    - axes_box: (left, bottom, width, height) in figure fractions; if given,
      the axes are pinned to it after tight_layout (pass L4_runner_ols's reference
      box so the heatmap lines up exactly with L4_runner_ols's 2D figures)
    - show_regression_function: overlay f*(d) = pace_true(d) as a thin line
      with a thin dark outline

    Saves .pdf and .png into out_dir and returns (fig, ax).
    """
    d_edges, y_edges, density = grid
    cfg = GEN_CONFIG

    # Same figure/axes constructor as L4_runner_ols (size in cm, spines trimmed).
    fig, ax = new_figure()
    ax.pcolormesh(d_edges, y_edges, density, cmap=cmap, vmin=0, vmax=vmax,
                  shading="flat", rasterized=True)

    if show_regression_function:
        d_line = np.linspace(d_edges[0], d_edges[-1], 400)
        outline = [pe.Stroke(linewidth=regression_lw + 2 * regression_outline_lw,
                             foreground=regression_outline_color), pe.Normal()]
        ax.plot(d_line, true_pace(d_line, cfg), color=regression_color, lw=regression_lw,
                path_effects=outline, zorder=4)

    # No axis labels, title or legend (as in L4_runner_ols); pace ticks as M:SS.
    ax.set_xlim(d_edges[0], d_edges[-1])
    ax.set_ylim(y_edges[0], y_edges[-1])
    ax.yaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
    tight_layout(fig)   # same layout call as L4_runner_ols's 2D figures
    # tight_layout fits the box to the tick labels, which differ from
    # L4_runner_ols's (different limits), so pin the box to the reference one.
    if axes_box is not None:
        ax.set_position(axes_box)

    save_pdf_png(fig, out_dir, build_basename(show_regression_function))
    return fig, ax


def make_colorbar_figure(
    vmax: float,
    cmap,
    length_cm: float,
    orientation: str = "vertical",
    thickness_cm: float = 0.4,
    show_ticks: bool = False,
    label_margin_cm: float = 1.6,
    end_pad_cm: float = None,
    out_dir: Path = OUT_DIR,
):
    """
    Separate figure holding only the colorbar for [0, vmax] in `cmap`.

    The bar is length_cm long (the main axes box height if vertical, width if
    horizontal) and thickness_cm thick. The figure is sized in cm tight
    around it: exactly the bar without ticks; with ticks (0 and vmax,
    numeric probability-density labels), plus label_margin_cm on the label
    side and end_pad_cm at both ends so the end labels are not clipped.
    Transparent background, no title. Returns (fig, cax, (width_cm, height_cm)).
    """
    if orientation not in ("vertical", "horizontal"):
        raise ValueError(f"orientation must be 'vertical' or 'horizontal', got {orientation!r}")
    if end_pad_cm is None:
        end_pad_cm = 0.2 if orientation == "vertical" else 0.8
    margin = label_margin_cm if show_ticks else 0.0
    pad = end_pad_cm if show_ticks else 0.0

    # Figure size and bar rectangle (left, bottom, width, height), in cm.
    if orientation == "vertical":
        fig_w, fig_h = thickness_cm + margin, length_cm + 2 * pad
        bar = (0.0, pad, thickness_cm, length_cm)          # labels to the right
    else:
        fig_w, fig_h = length_cm + 2 * pad, thickness_cm + margin
        bar = (pad, margin, length_cm, thickness_cm)       # labels below

    fig = new_figure_cm(fig_w, fig_h)
    cax = fig.add_axes((bar[0] / fig_w, bar[1] / fig_h, bar[2] / fig_w, bar[3] / fig_h))
    fig.colorbar(ScalarMappable(norm=Normalize(vmin=0, vmax=vmax), cmap=cmap), cax=cax,
                 orientation=orientation)
    if show_ticks:
        ticks = [0.0, vmax]
        labels = ["0", f"{vmax:.3g}"]
        if orientation == "vertical":
            cax.set_yticks(ticks, labels)
        else:
            cax.set_xticks(ticks, labels)
    else:
        cax.set_xticks([])
        cax.set_yticks([])

    save_pdf_png(fig, out_dir, f"{STEM}_colorbar", transparent=True)
    return fig, cax, (fig_w, fig_h)


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """
    Check the normalization, compute the density grid and vmax once, produce
    one heatmap per FIGURE_SET entry (each checked against L4_runner_ols's 2D
    figure size and axes box), then the colour bar figure and the report.
    """
    apply_style()   # course-wide font sizes (common/plot_style.py), before any figure
    log = Report()
    log(f"{STEM}: the exact joint density p(d, y) of distance and pace (Lecture 3)")
    log()
    int_p_d, int_joint = check_normalization()
    log("=== normalization ===")
    log(f"  {'int p_d(d) dd':<18}: {int_p_d:.10f}  (assert |. - 1| < 1e-9: OK)")
    log(f"  {'int p(d, y) dd dy':<18}: {int_joint:.10f}  (assert |. - 1| < 1e-4: OK)")
    log()

    # Run-level quantities, shared by all figures of this run.
    xlim, ylim = population_limits(cfg.y_margin_sd)
    grid = density_grid(xlim, ylim, cfg.n_grid_d, cfg.n_grid_y)
    vmax = float(grid[2].max())
    cmap = get_colormap(cfg.reverse_colormap)
    log("=== colour scale ===")
    log(f"  {'colormap':<18}: {'cm.lajolla_r' if cfg.reverse_colormap else 'cm.lajolla'}")
    log(f"  {'vmin, vmax':<18}: 0, {vmax:.6f}")
    log(f"  {'xlim (km)':<18}: ({xlim[0]:g}, {xlim[1]:g})")
    log(f"  {'ylim (min/km)':<18}: ({ylim[0]:.4f}, {ylim[1]:.4f})  = "
        f"({format_pace_mmss(ylim[0])}, {format_pace_mmss(ylim[1])})")
    log()

    # Target figure size / axes box: L4_runner_ols's 2D pace-vs-distance figure.
    fig_ref, ax_ref = reference_2d_figure()
    axes_box = ax_ref.get_position().bounds

    for overrides in figure_set:
        c = replace(cfg, **overrides)
        fig, ax = make_plot(
            grid, vmax, cmap,
            axes_box=axes_box,
            show_regression_function=c.show_regression_function,
            regression_color=c.regression_color,
            regression_lw=c.regression_lw,
            regression_outline_color=c.regression_outline_color,
            regression_outline_lw=c.regression_outline_lw,
            out_dir=c.out_dir,
        )
        log(f"=== dimension check: {build_basename(c.show_regression_function)} ===")
        check_dimensions(fig_ref, ax_ref, fig, ax, log)
        log()

    # Colour bar length = main axes box (identical for every heatmap, checked above).
    box = ax.get_position()
    fig_w_cm, fig_h_cm = fig.get_size_inches() * 2.54
    length_cm = box.height * fig_h_cm if cfg.colorbar_orientation == "vertical" else box.width * fig_w_cm
    _, _, cbar_size = make_colorbar_figure(
        vmax, cmap, length_cm,
        orientation=cfg.colorbar_orientation,
        thickness_cm=cfg.colorbar_thickness_cm,
        show_ticks=cfg.colorbar_show_ticks,
        label_margin_cm=cfg.colorbar_label_margin_cm,
        end_pad_cm=cfg.colorbar_end_pad_cm,
        out_dir=cfg.out_dir,
    )
    log("=== colorbar ===")
    log(f"  {'orientation':<18}: {cfg.colorbar_orientation}")
    log(f"  {'bar length (cm)':<18}: {length_cm:.4f}  (main axes box "
        f"{'height' if cfg.colorbar_orientation == 'vertical' else 'width'})")
    log(f"  {'figure size (cm)':<18}: {cbar_size[0]:.4f} x {cbar_size[1]:.4f}")
    log.write(cfg.out_dir / f"{STEM}.txt")


if __name__ == "__main__":
    main()
