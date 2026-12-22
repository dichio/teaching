"""
Lecture 3, slide 11: the squared loss L(y, y_hat) = (y - y_hat)^2 as a
function of the error e = y - y_hat, a parabola with its vertex at e = 0.

Figure (results/L3_squared_loss.pdf, and a PNG at png_dpi): 12 x 8 cm (the
size of the Lecture 2-4 runner figures, so it sits on the slide next to
them), the curve in dark red (#8C2F3A, the colour of the irreducible error
in the Lecture 7-8 figures) over e in [-e_max, e_max], the axes crossing at
zero, tick marks without numbers, no labels (the slide carries them).

Run: python materials/slide_graphics/scripts/L3_squared_loss.py (from any
working directory). No data, no randomness.

Notation: y the observed pace, y_hat the prediction, as on the slide.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Make materials/ importable (for common/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.plot_style import apply_style, new_figure, save_pdf_png, tight_layout  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"   # scripts/ -> sibling results/
STEM = "L3_squared_loss"


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    e_max: float = 1.5              # error range [-e_max, e_max], in min/km
    n_points: int = 400             # points along the curve
    line_width: float = 2.5         # pt
    color: str = "#8C2F3A"
    figsize_cm: tuple = (12.0, 8.0)
    png_dpi: int = 300
    out_dir: Path = RESULTS_DIR


CONFIG = Config()


def main(cfg: Config = CONFIG) -> None:
    apply_style()
    # Error e = y - y_hat (min/km) and squared loss e^2.
    e = np.linspace(-cfg.e_max, cfg.e_max, cfg.n_points)
    fig, ax = new_figure(*cfg.figsize_cm)
    ax.plot(e, e ** 2, color=cfg.color, lw=cfg.line_width)

    # Axes centred at zero: the vertical axis passes through e = 0 (the
    # vertex), the horizontal axis sits at loss = 0.
    ax.set_xlim(-cfg.e_max, cfg.e_max)
    ax.set_ylim(0, cfg.e_max ** 2)
    ax.spines["left"].set_position("zero")
    ax.spines["bottom"].set_position("zero")
    ax.set_xticklabels([])          # tick marks stay, numbers go
    ax.set_yticklabels([])
    tight_layout(fig)

    save_pdf_png(fig, cfg.out_dir, STEM, png_dpi=cfg.png_dpi)
    plt.show()


if __name__ == "__main__":
    main()
