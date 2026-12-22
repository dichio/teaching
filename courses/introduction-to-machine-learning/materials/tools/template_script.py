"""
Lecture 0, slide 0 (TEMPLATE): the skeleton of a materials/ figure script.
Copy it to materials/<example>/scripts/L<n>_<name>.py (n = the lecture
that first uses the figure), then replace every part marked TEMPLATE. The
canonical real script is penguins/scripts/L6_classifier_comparison.py;
the conventions are in materials/README.md.

Slide figures (the default FIGURE_SET makes exactly these; results/, PDF,
with a report each):
    L0_template_noisy-sine-f1.pdf   L0 slide 0 (TEMPLATE: list every slide
                                    figure with its lecture and slides)
Other variants are listed in FIGURE_SET, commented out (on no slide).
Once the slides use a figure, the defaults keep reproducing it: a later
change becomes a non-default setting of the Config, noted here and in the
manifest.

Data (TEMPLATE: source, or the generating model and its seed): n_points
noisy samples of a sine, y = sin(2 pi f x) + eps, eps ~ N(0, noise_sd^2),
x uniform on [0, 1], drawn from np.random.default_rng([random_seed, i]),
i the index of the FIGURE_SET entry (one generator per figure, so adding
an entry leaves the others unchanged).

Layout: a canvas of figsize_cm with the plot area at fixed margins in cm
(common/plot_style.py new_figure_margins_cm(); the Lecture 6 line-plot
layout by default), so the figures of one family overlay on the slides.
minimal = True writes <stem>_minimal.pdf without any text (same canvas).

Output: <out_dir>/<stem>.pdf and <stem>.txt (the settings, the seed and
the numbers drawn). The template writes into a temporary folder; a real
script writes into its example's results/ (figures gitignored, reports
tracked). materials/make_figures.py runs this template in check mode
(CHECK_SCRIPTS) as a smoke test of the conventions.

Run: python materials/tools/template_script.py (from any working
directory; MPLBACKEND=Agg to skip the plot window).

Notation (docs/notations.md): x the input, y the response, n = n_points.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Make materials/ importable (for common/), whatever the working directory
# the script is run from. In <example>/scripts/ this is parents[2].
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.data_io import Report  # noqa: E402
from common.plot_style import (  # noqa: E402
    L6_FIGSIZE_CM, L6_MARGINS_CM, PALETTE, apply_style, new_figure_margins_cm, save_pdf,
)

# TEMPLATE: a real script uses its example's results/ folder, e.g.
# RESULTS_DIR = Path(__file__).resolve().parents[1] / "results".
RESULTS_DIR = Path(tempfile.gettempdir()) / "materials_template"


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    frequency: float = 1.0               # f, cycles over [0, 1]
    n_points: int = 40                   # n
    noise_sd: float = 0.2                # sigma of eps
    random_seed: int = 15112026          # every random draw derives from it
    figsize_cm: tuple = L6_FIGSIZE_CM    # canvas (width, height), cm
    minimal: bool = False                # True: no text at all; <stem>_minimal.pdf
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry, each overriding CONFIG. Default: exactly the slide figures.
FIGURE_SET = [
    dict(frequency=1.0),                 # L0_template_noisy-sine-f1: L0 slide 0 (TEMPLATE)
    # Not on the slides:
    # dict(frequency=2.0),               # L0_template_noisy-sine-f2
]


def build_stem(cfg: Config) -> str:
    """Output name: the lecture prefix, then the settings that differ between figures."""
    return f"L0_template_noisy-sine-f{cfg.frequency:g}"


def draw_data(cfg: Config, index: int) -> tuple:
    """(x, y): n_points noisy sine samples from default_rng([random_seed, index]); x first, then eps."""
    rng = np.random.default_rng([cfg.random_seed, index])
    x = np.sort(rng.uniform(0.0, 1.0, cfg.n_points))
    y = np.sin(2 * np.pi * cfg.frequency * x) + rng.normal(0.0, cfg.noise_sd, cfg.n_points)
    return x, y


def make_figure(x: np.ndarray, y: np.ndarray, cfg: Config):
    """The figure on the fixed-margin canvas: the samples and the true curve."""
    fig, ax = new_figure_margins_cm(*cfg.figsize_cm, L6_MARGINS_CM)
    grid = np.linspace(0.0, 1.0, 400)
    ax.plot(grid, np.sin(2 * np.pi * cfg.frequency * grid), color="black", ls=":", lw=1.6, label="true curve")
    ax.scatter(x, y, s=30, color=PALETTE["teal"], edgecolor="white", linewidth=0.6, zorder=3, label="samples")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-1.8, 1.8)
    ax.set_yticks([-1, 0, 1])           # short tick numbers: the label stays inside the fixed left margin
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.legend(loc="upper right", frameon=False)
    return fig


def format_report(stem: str, x: np.ndarray, y: np.ndarray, cfg: Config, index: int, warnings: list) -> str:
    return "\n".join([
        f"=== L0 template: {stem} ===",
        f"  model          : y = sin(2 pi {cfg.frequency:g} x) + N(0, {cfg.noise_sd:g}^2), x ~ U[0, 1]",
        f"  n_points       : {cfg.n_points}; random_seed {cfg.random_seed} (generator [seed, {index}])",
        f"  y range        : {y.min():.4f} to {y.max():.4f}; mean {y.mean():.4f}",
        f"  figure         : PDF, {cfg.figsize_cm[0]:g} x {cfg.figsize_cm[1]:g} cm, margins {L6_MARGINS_CM}"
        + (", minimal" if cfg.minimal else ""),
        "  figure warnings: " + ("; ".join(warnings) if warnings else "none"),
    ])


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    for index, overrides in enumerate(figure_set):
        c = replace(cfg, **overrides)
        stem = build_stem(c)
        x, y = draw_data(c, index)
        fig = make_figure(x, y, c)
        warnings = save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
        log = Report()
        log(format_report(stem, x, y, c, index, warnings))
        log.write(c.out_dir / f"{stem}.txt")
    plt.show()


if __name__ == "__main__":
    main()
