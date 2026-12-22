"""
Lecture 6, slides 20-21 (and Lecture 7, slide 4): the AI-text detector.
Slide figures (the default FIGURE_SET makes exactly these; threshold 0.5 on
the detector output, minimal; results/, PDF, with a report each):
    L6_detector_distributions_thr0.5_noshading_logodds_minimal   L6 slide 20
    L6_detector_distributions_thr0.5_logodds_minimal             L6 slide 21, L7 slide 4
The confusion counts drawn on L6 slides 21-26 (TP 47, FN 3, FP 86, TN 864)
are in these reports. Run: python materials/ai_detector/scripts/L6_detector_distributions.py.

AI-text detector (ILLUSTRATIVE, not a real detector): the
distributions of the detector output for human-written and AI-written
essays, the operating threshold, and the four outcome regions TP / FP /
FN / TN, all counted on data/essays.csv (written by make_essays.py).

Axis: the detector output drawn on its log-odds scale (CSV column
detector_logodds), where the two classes are well separated humps. The
output itself, in (0, 1), is the probability of AI-written under EQUAL
priors, NOT the probability that an essay is AI-written at the 5% base
rate (see src/model.py). Tick labels (Config.x_tick_labels):
    "probability"  ticks at logit(p) for p in 0.01, 0.1, 0.5, 0.9, 0.99,
                   labelled with p (the probability scale stretched as
                   log-odds);
    "logodds"      ticks at log-odds -10, -5, 0, 5, 10, labelled with the
                   log-odds.

Figure (Config):
    histograms              one per class (outline), bins of 0.5 aligned on
                            the operating threshold so that it falls on a
                            bin edge; y_axis = "count" (number of essays
                            per bin, so the AI-written class is small, as
                            it is in the data) or "density" (each class
                            integrates to 1);
    show_shading            the regions under the histograms, cut at the
                            operating threshold: TN (human, below) and TP
                            (AI, above) as a tint, FP (human, above) and FN
                            (AI, below) lighter and hatched;
    threshold               where essays are flagged, given on the detector
                            output in (0, 1); None (default) = the
                            operating threshold. It moves the threshold
                            line, the regions, the bin edges and the
                            counts in the report;
    show_threshold          the threshold line (operating: log-odds 1.1783,
                            output 0.7646; black line);
    show_min_error_threshold  the threshold with the lowest total error
                            rate on the essays (src/metrics.
                            min_error_threshold(); black, dotted);
    minimal                 no axis labels, no legend, no text: only the
                            spines, the tick marks and their numbers.

Colours: human-written #298C8C (dark teal), AI-written #8C2F3A (dark
red), set in CLASS_COLORS below.

Layout: fixed plot area (the full figure, fig_width_cm x fig_height_cm,
minus the margins: the y label on the left, the x label below, the legend
on the right); the minimal version has the same plot area with smaller
margins, so the two overlay exactly (common.plot_style.new_canvas()). Axis and
margins are shared with L6_detector_threshold_sweep.py (src/plotting.py),
so the two figures line up.
The top of the y axis is 5% above the highest bar: it depends only on the
data and y_axis, so the variants of one y_axis overlay.

Output: results/<stem>.pdf and results/<stem>.txt (settings, thresholds,
the share of each class flagged, counts, figure size). The stem is
L6_detector_distributions, plus "_thr<value>" (threshold), "_noshading", "_nothreshold", "_minerror",
"_density" (y_axis), "_logodds" (x_tick_labels) for settings that differ
from the defaults of the plotting style (shading, threshold, counts,
probability ticks), and "_minimal".

Notation: the axis labels are in words (no symbol for the detector
output); the y axis says "count" or "density" in words (p(.) for densities is not fixed in
docs/notations.md), and the classes are named in words (the label symbol
is not fixed either).

No randomness (the dataset is read from disk), so no random_seed.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# Make materials/ importable (for common/ and ai_detector/src/), whatever
# the working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.plot_style import apply_style, new_canvas  # noqa: E402
from ai_detector.src.metrics import confusion_counts, format_min_error, min_error_threshold  # noqa: E402
from ai_detector.src.model import (  # noqa: E402
    LOGODDS_COL, RESULTS_DIR, SCORE_NOTE, chosen_threshold, format_threshold, load_essays,
    threshold_token,
)
from ai_detector.src.plotting import (  # noqa: E402
    CLASS_NAMES, DETECTOR_MARGINS_FULL_CM, DETECTOR_MARGINS_MINIMAL_CM, DETECTOR_X_LIMITS,
    LEGEND_KWARGS, MIN_ERROR_THRESHOLD_KWARGS, THRESHOLD_KWARGS, describe_x_tick_labels, fill_region,
    minimal_line, region_handle, save_outputs, set_detector_x_axis,
)


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and rerun the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    threshold: float = None #0.5                   # on the detector output, in (0, 1); None = operating threshold
    show_shading: bool = True
    show_threshold: bool = True             # operating threshold
    show_min_error_threshold: bool = False    # lowest total error rate on the essays
    y_axis: str = "count"                     # "count" (essays per bin) or "density" (each class integrates to 1)
    x_tick_labels: str = "logodds"        # "probability" (p at logit(p)) or "logodds"
    minimal: bool = True                     # no axis labels, no legend, no text (ticks and numbers stay)
    # Size of the full figure in cm; the minimal one keeps the same plot area.
    fig_width_cm: float = 23.3
    fig_height_cm: float = 9.0
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The figures made by main(): each entry overrides CONFIG for one figure.
# Default: exactly the slide figures (see the docstring).
FIGURE_SET = [
    dict(threshold=0.5, show_shading=False),   # L6 s20
    dict(threshold=0.5),                       # L6 s21, L7 s4
]

# Bins on the log-odds axis (src/plotting.DETECTOR_X_LIMITS).
BIN_WIDTH = 0.5
Y_AXES = ("count", "density")
# The top of the y axis is 5% above the highest bar; at most 5 ticks
# (whole numbers for counts), from the limits only.
Y_HEADROOM = 1.05

# Class colours of this figure (0 = human-written, 1 = AI-written): dark
# teal and dark red (not from common/plot_style.py);
# CIELAB lightness 53 and 34, so they stay apart under colour-vision
# deficiencies, and the error regions are hatched as well.
CLASS_COLORS = {0: "#298C8C", 1: "#8B5E3C"}
HISTOGRAM_LW = 1.5


def build_stem(cfg: Config) -> str:
    """e.g. L6_detector_distributions_minerror_density_minimal."""
    parts = ["L6_detector_distributions", *threshold_token(cfg.threshold)]
    for on, token in [(not cfg.show_shading, "noshading"), (not cfg.show_threshold, "nothreshold"),
                      (cfg.show_min_error_threshold, "minerror"), (cfg.y_axis == "density", "density"),
                      (cfg.x_tick_labels == "logodds", "logodds"), (cfg.minimal, "minimal")]:
        if on:
            parts.append(token)
    return "_".join(parts)


def bin_edges(threshold: float) -> np.ndarray:
    """Bins of BIN_WIDTH covering DETECTOR_X_LIMITS, with the threshold on an edge."""
    k_low = np.floor((DETECTOR_X_LIMITS[0] - threshold) / BIN_WIDTH)
    k_high = np.ceil((DETECTOR_X_LIMITS[1] - threshold) / BIN_WIDTH)
    return threshold + BIN_WIDTH * np.arange(k_low, k_high + 1)


def plot_figure(ax, df, cfg: Config) -> float:
    """Draw everything; returns the highest histogram bar (for the cut-off check)."""
    threshold, _ = chosen_threshold(cfg.threshold)
    edges = bin_edges(threshold)
    handles, labels, highest = [], [], 0.0
    for label in (0, 1):
        values = df.loc[df["ai_written"] == label, LOGODDS_COL].to_numpy()
        counts, _ = np.histogram(values, bins=edges)
        # Essays per bin, or a density that integrates to 1 over the class.
        heights = counts if cfg.y_axis == "count" else counts / (len(values) * BIN_WIDTH)
        highest = max(highest, heights.max())
        color = CLASS_COLORS[label]
        ax.stairs(heights, edges, color=color, lw=HISTOGRAM_LW, zorder=3)
        if cfg.show_shading:
            # The histogram as a step outline (x doubled at every edge).
            x = np.repeat(edges, 2)[1:-1]
            y = np.repeat(heights, 2)
            below, above = x <= threshold, x >= threshold
            correct, error = (above, below) if label == 1 else (below, above)
            fill_region(ax, x, y, correct, color, error=False)
            fill_region(ax, x, y, error, color, error=True)
        handles.append(Line2D([], [], color=color, lw=HISTOGRAM_LW))
        labels.append(CLASS_NAMES[label])

    if cfg.show_threshold:
        ax.axvline(threshold, **THRESHOLD_KWARGS)
        handles.append(Line2D([], [], **THRESHOLD_KWARGS))
        labels.append("threshold")
    if cfg.show_min_error_threshold:
        ax.axvline(min_error_threshold(df["ai_written"], df[LOGODDS_COL]), **MIN_ERROR_THRESHOLD_KWARGS)
        handles.append(Line2D([], [], **MIN_ERROR_THRESHOLD_KWARGS))
        labels.append("min-error threshold")
    if cfg.show_shading:
        # Region keys: AI-written colour for TP / FN, human-written for TN / FP.
        ai_color, human_color = CLASS_COLORS[1], CLASS_COLORS[0]
        handles += [region_handle(ai_color, error=False), region_handle(ai_color, error=True),
                    region_handle(human_color, error=False), region_handle(human_color, error=True)]
        labels += ["TP", "FN", "TN", "FP"]

    set_detector_x_axis(ax, cfg.x_tick_labels, cfg.minimal)
    ax.set_ylim(0, Y_HEADROOM * highest)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=cfg.y_axis == "count"))
    if not cfg.minimal:
        ax.set_ylabel(cfg.y_axis)
        ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5),
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, **LEGEND_KWARGS)
    return highest


def report_lines(cfg: Config, df, highest: float) -> list:
    threshold, name = chosen_threshold(cfg.threshold)
    counts = confusion_counts(df["ai_written"], df[LOGODDS_COL], threshold)
    low, high = DETECTOR_X_LIMITS
    outside = int(((df[LOGODDS_COL] < low) | (df[LOGODDS_COL] > high)).sum())
    return [
        "=== L6 AI-text detector: score distributions (ILLUSTRATIVE, not a real detector) ===",
        f"  dataset             : data/essays.csv (n = {counts.n}, {counts.n_positive} AI-written, "
        f"{counts.n_negative} human-written)",
        f"  axis                : log-odds, {low:g} to {high:g}, bins of {BIN_WIDTH:g} "
        f"(an edge at the {name}); essays outside the axis: {outside}",
        describe_x_tick_labels(cfg.x_tick_labels),
        "  y axis              : " + ("count (essays per bin)" if cfg.y_axis == "count"
                                      else "density (each class integrates to 1)"),
        "  drawn               : " + ", ".join(name for name, on in [
            (f"histograms ({cfg.y_axis})", True), ("TP/FP/FN/TN shading", cfg.show_shading),
            (name, cfg.show_threshold),
            ("min-error threshold", cfg.show_min_error_threshold)] if on),
        f"  highest bar         : {highest:.4g} (top of the y axis {Y_HEADROOM * highest:.4g})",
        minimal_line(cfg.minimal),
        format_threshold(name, threshold),
        *format_min_error(df["ai_written"], df[LOGODDS_COL], threshold, name),
        SCORE_NOTE,
        f"  --- at the {name} (flag if detector output >= threshold) ---",
        f"    AI-written    : {counts.tp:>5} of {counts.n_positive:>5} flagged = "
        f"{counts.tp / counts.n_positive:.4f}  (TP share = sensitivity)",
        f"    human-written : {counts.fp:>5} of {counts.n_negative:>5} flagged = "
        f"{counts.fp / counts.n_negative:.4f}  (FP share = false positive rate)",
        f"    TP = {counts.tp}, FN = {counts.fn}, FP = {counts.fp}, TN = {counts.tn}",
    ]


def make_figure(cfg: Config) -> None:
    """One figure and its report, for the settings in cfg."""
    if cfg.y_axis not in Y_AXES:
        raise ValueError(f"y_axis must be one of {Y_AXES}, got {cfg.y_axis!r}.")
    df = load_essays()
    fig, ax = new_canvas(cfg.fig_width_cm, cfg.fig_height_cm, DETECTOR_MARGINS_FULL_CM,
                         DETECTOR_MARGINS_MINIMAL_CM if cfg.minimal else None)
    highest = plot_figure(ax, df, cfg)
    save_outputs(fig, ax, report_lines(cfg, df, highest), cfg.out_dir, build_stem(cfg))


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """One figure per FIGURE_SET entry (CONFIG with the entry's fields overridden)."""
    apply_style()
    for overrides in figure_set:
        make_figure(replace(cfg, **overrides))
    plt.show()


if __name__ == "__main__":
    main()
