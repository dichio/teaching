"""
Plotting constants and helpers shared by the ai_detector figure scripts:
class names, the detector-output axis (log-odds scale, tick labels as
probabilities or log-odds) and the margins of the two figures drawn on it,
the threshold lines, outcome-region shading, the
save_outputs() (PDF +
text report in results/).

The class colours are set in L6_detector_distributions.py, the only
script that colours the classes. Errors (FP, FN) are hatched as well as
tinted, so the regions never rely on pale tints alone. Teal is never
paired with mid grey (indistinguishable under protanopia and
deuteranopia). Ordered values (several specificities) take Crameri's oslo
colour map (cmcrameri) in the script that needs it.

Hatching: the tint and the hatch lines are drawn as two separate fills
(the hatch fill with no face). A single fill with a semi-transparent face
and a hatch loses its hatch lines in the PDF when shown by macOS (Quartz,
e.g. Preview) or poppler (checked with matplotlib 3.11.1).

Canvas: every figure has a plot area of fixed size, with fixed margins in
cm around it (no tight_layout). The full version has margins for the axis
labels and the legend; the minimal version (no axis labels, no legend, no
text; tick marks and tick numbers stay, as in the penguins and
slide_graphics scripts) has the same plot area with smaller margins, so
the two overlay exactly. canvas_warnings() lists anything drawn beyond
the canvas, for the reports.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from pathlib import Path

import numpy as np
from matplotlib.patches import Patch

from common.data_io import Report
from common.plot_style import save_figure

from .model import logit

# Class names (0 = human-written, 1 = AI-written).
CLASS_NAMES = {0: "human-written", 1: "AI-written"}

# The detector-output axis of L6_detector_distributions.py and
# L6_detector_threshold_sweep.py: the output drawn on its log-odds scale
# (it leaves out the few most extreme essays, |log-odds| > 13). Tick labels
# (Config.x_tick_labels): "probability", ticks at logit(p) labelled p, or
# "logodds". Each entry: (tick positions on the log-odds, tick labels,
# axis label). The axis label is in words, with no symbol for the output.
DETECTOR_X_LIMITS = (-13.0, 13.0)
TICK_PROBABILITIES = (0.01, 0.1, 0.5, 0.9, 0.99)
DETECTOR_X_AXES = {
    "probability": (logit(np.array(TICK_PROBABILITIES)), [f"{p:g}" for p in TICK_PROBABILITIES],
                    "detector output (probability scale stretched as log-odds)"),
    "logodds": ([-10, -5, 0, 5, 10], ["-10", "-5", "0", "5", "10"], "detector output (log-odds)"),
}

# Margins (cm) around the plot area of the two figures on that axis, the
# same for both so that they line up on a slide. Full: the y label and
# tick numbers on the left, the x label below, the legend on the right.
# Minimal: tick numbers only, plus a small pad.
DETECTOR_MARGINS_FULL_CM = {"left": 2.6, "right": 6.7, "bottom": 1.7, "top": 0.4}
DETECTOR_MARGINS_MINIMAL_CM = {"left": 1.5, "right": 0.8, "bottom": 0.9, "top": 0.4}

# The operating threshold: a black vertical line; the minimum-error
# threshold of the essays (src/metrics.min_error_threshold()): black, dotted.
THRESHOLD_KWARGS = dict(color="black", lw=1.8, zorder=6)
MIN_ERROR_THRESHOLD_KWARGS = dict(color="black", lw=2.0, ls=":", zorder=6)

# Region shading: correct decisions (TP, TN) as a tint, errors (FP, FN)
# as a lighter tint with hatch lines in the full colour.
CORRECT_ALPHA = 0.35
ERROR_ALPHA = 0.15
ERROR_HATCH = "////"

# Legends without frame, compact.
LEGEND_KWARGS = dict(frameon=False, borderaxespad=0.3, handlelength=1.6, handletextpad=0.5,
                     labelspacing=0.3)


def set_detector_x_axis(ax, x_tick_labels: str, minimal: bool) -> None:
    """Limits, ticks and (unless minimal) label of the detector-output axis."""
    if x_tick_labels not in DETECTOR_X_AXES:
        raise ValueError(f"x_tick_labels must be one of {list(DETECTOR_X_AXES)}, got {x_tick_labels!r}.")
    ticks, tick_labels, label = DETECTOR_X_AXES[x_tick_labels]
    ax.set_xlim(DETECTOR_X_LIMITS)
    ax.set_xticks(ticks, tick_labels)
    if not minimal:
        ax.set_xlabel(label)


def describe_x_tick_labels(x_tick_labels: str) -> str:
    """Report line on the tick labels of the detector-output axis."""
    what = ("probability p at log-odds logit(p), p = " + ", ".join(f"{p:g}" for p in TICK_PROBABILITIES)
            if x_tick_labels == "probability" else "log-odds")
    return f"  x tick labels       : {what}"


# ----------------------------------------------------------------------
# Region shading
# ----------------------------------------------------------------------
def fill_region(ax, x, y, where, color, error: bool, zorder: float = 1) -> None:
    """
    Shade under y where `where` holds: a tint (CORRECT_ALPHA, or ERROR_ALPHA
    for an error region), plus hatch lines for an error region, drawn as a
    second fill with no face (see the module docstring).
    """
    ax.fill_between(x, 0, y, where=where, color=color, alpha=ERROR_ALPHA if error else CORRECT_ALPHA,
                    lw=0, zorder=zorder)
    if error:
        ax.fill_between(x, 0, y, where=where, facecolor="none", edgecolor=color, hatch=ERROR_HATCH,
                        lw=0, zorder=zorder)


def region_handle(color, error: bool):
    """Legend handle of a region: a tinted patch, with a hatched patch on top for an error."""
    tint = Patch(facecolor=color, alpha=ERROR_ALPHA if error else CORRECT_ALPHA, lw=0)
    if not error:
        return tint
    return (tint, Patch(facecolor="none", edgecolor=color, hatch=ERROR_HATCH, lw=0))


# ----------------------------------------------------------------------
# Canvas: fixed plot area, full or minimal margins
# ----------------------------------------------------------------------
def describe_canvas(fig, ax) -> str:
    """'PDF, W x H cm canvas, plot area w x h cm' for the reports."""
    width_in, height_in = fig.get_size_inches()
    box = ax.get_position()
    return (f"PDF, {width_in * 2.54:.4g} x {height_in * 2.54:.4g} cm canvas, plot area "
            f"{box.width * width_in * 2.54:.4g} x {box.height * height_in * 2.54:.4g} cm")


def canvas_warnings(fig) -> list:
    """Warnings (strings) if any drawn element reaches beyond the canvas, i.e. would be clipped."""
    fig.canvas.draw()
    box = fig.get_tightbbox(fig.canvas.get_renderer())       # inches
    width, height = fig.get_size_inches()
    slack = 0.005                                              # inches
    if box.x0 < -slack or box.y0 < -slack or box.x1 > width + slack or box.y1 > height + slack:
        return [f"content reaches beyond the {width * 2.54:.2f} x {height * 2.54:.2f} cm canvas "
                f"(drawn extent {box.x0 * 2.54:.2f}..{box.x1 * 2.54:.2f} x "
                f"{box.y0 * 2.54:.2f}..{box.y1 * 2.54:.2f} cm): it will be clipped"]
    return []


# ----------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------
def minimal_line(minimal: bool) -> str:
    """Report line on the minimal setting."""
    return f"  minimal             : {'on (no axis labels, no legend, no text)' if minimal else 'off'}"


def save_outputs(fig, ax, report_lines: list, out_dir: Path, stem: str) -> None:
    """
    Save out_dir/<stem>.pdf (byte-stable, common.plot_style.save_figure())
    and out_dir/<stem>.txt: the report lines, then the canvas and plot-area
    size and any canvas warning (also printed; common.data_io.Report).
    """
    warnings = canvas_warnings(fig)
    log = Report()
    log("\n".join([*report_lines,
                    f"  figure              : {describe_canvas(fig, ax)}",
                    "  figure warnings     : " + ("; ".join(warnings) if warnings else "none")]))
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / f"{stem}.pdf"
    save_figure(fig, pdf_path)
    print(f"Saved figure to {pdf_path}")
    log.write(out_dir / f"{stem}.txt")
