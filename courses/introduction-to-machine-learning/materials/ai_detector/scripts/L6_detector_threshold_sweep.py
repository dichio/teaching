"""
Lecture 6, slides 24-25: the AI-text detector.
Slide figure (the default FIGURE_SET makes exactly this; minimal; results/,
PDF, with a report):
    L6_detector_threshold_sweep_nothreshold_logodds_minimal   L6 slides 24-25
Run: python materials/ai_detector/scripts/L6_detector_threshold_sweep.py.

AI-text detector (ILLUSTRATIVE, not a real detector): the
threshold trade-off. Sensitivity, specificity and precision of the rule
"flag if detector output >= threshold", against the threshold, counted on
data/essays.csv (written by make_essays.py).

The detector output is the probability of AI-written under EQUAL priors
(balanced training data), not the probability that a flagged essay is
AI-written at the base rate of 5% (see src/model.py). The threshold axis
is the output drawn on its log-odds scale, the same axis (limits, ticks,
margins; src/plotting.py) as L6_detector_distributions.py, so the two
figures line up. Tick labels (Config.x_tick_labels): "probability", ticks
at logit(p) for p in 0.01, 0.1, 0.5, 0.9, 0.99 labelled with p, or
"logodds". The rates compare the log-odds column with the threshold.

Figure, each element optional (Config):
    the three rates         counted on the essays (always drawn);
    threshold               the threshold marked, given on the detector
                            output in (0, 1); None (default) = the
                            operating threshold, output 0.7646 (log-odds
                            1.1783);
    show_threshold          that threshold as a black line;
    show_min_error_threshold  the threshold with the lowest total error
                            rate on the essays (src/metrics.
                            min_error_threshold(); black, dotted);
    minimal                 no axis labels, no legend, no text: only the
                            spines, the tick marks and their numbers.
Precision is noisy for high thresholds, where few essays are flagged.
The metrics are qualitative (three different quantities), so they take
distinct colours, not a sequential colour map: sensitivity brown and
precision orange (course palette), specificity #298C8C (the
human-written class colour of L6_detector_distributions.py).

Layout: fixed plot area, full and minimal margins (src/plotting.
DETECTOR_MARGINS_FULL_CM and DETECTOR_MARGINS_MINIMAL_CM, shared with
L6_detector_distributions.py; common.plot_style.new_canvas()), so the full and
minimal versions overlay, and line up with the distributions figure.

Output: results/<stem>.pdf and .txt; the stem is
L6_detector_threshold_sweep, plus "_thr<value>" (threshold), "_nothreshold", "_minerror", "_logodds"
(x_tick_labels) for settings off their default, and "_minimal".

Report (results/<stem>.txt): sensitivity, specificity, precision and the
total error rate at the marked and minimum-error thresholds and at
the thresholds of Config.report_thresholds.

No randomness (the dataset is read from disk), so no random_seed.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Make materials/ importable (for common/ and ai_detector/src/), whatever
# the working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.plot_style import PALETTE, apply_style, new_canvas  # noqa: E402
from ai_detector.src.metrics import (  # noqa: E402
    confusion_counts, error_rate, format_min_error, min_error_threshold, precision,
    rates_by_threshold, sensitivity, specificity,
)
from ai_detector.src.model import (  # noqa: E402
    LOGODDS_COL, RESULTS_DIR, SCORE_NOTE, chosen_threshold, format_threshold, load_essays, logistic, logit,
    threshold_token,
)
from ai_detector.src.plotting import (  # noqa: E402
    DETECTOR_MARGINS_FULL_CM, DETECTOR_MARGINS_MINIMAL_CM, DETECTOR_X_LIMITS, LEGEND_KWARGS,
    MIN_ERROR_THRESHOLD_KWARGS, THRESHOLD_KWARGS, describe_x_tick_labels, minimal_line, save_outputs, set_detector_x_axis,
)


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and rerun the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    threshold: float = None                  # on the detector output, in (0, 1); None = operating threshold
    show_threshold: bool = True
    show_min_error_threshold: bool = False   # lowest total error rate on the essays
    x_tick_labels: str = "logodds"           # "probability" (p at logit(p)) or "logodds"
    minimal: bool = True                    # no axis labels, no legend, no text (ticks and numbers stay)
    report_thresholds: list = field(default_factory=lambda: [0.1, 0.25, 0.5, 0.9, 0.99])   # on the output
    # Size of the full figure in cm; the minimal one keeps the same plot area.
    fig_width_cm: float = 23.3
    fig_height_cm: float = 9.0
    n_grid: int = 1041                       # thresholds of the sweep, evenly spaced on the log-odds axis
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The figures made by main(): each entry overrides CONFIG for one figure.
# Default: exactly the slide figures (see the docstring).
FIGURE_SET = [
    dict(show_threshold=False),                # L6 s24-25
]

# Metrics: sensitivity brown, specificity (about human-written essays)
# #298C8C, the human-written class colour of L6_detector_distributions.py,
# precision orange.
METRIC_COLORS = {"sensitivity": PALETTE["brown"], "specificity": "#298C8C",
                 "precision": PALETTE["orange"]}
CURVE_LW = 2.5
RATE_TICKS = [0, 0.25, 0.5, 0.75, 1]


def build_stem(cfg: Config) -> str:
    """e.g. L6_detector_threshold_sweep, + "_nothreshold", "_minerror", "_logodds", "_minimal"."""
    parts = ["L6_detector_threshold_sweep", *threshold_token(cfg.threshold)]
    for on, token in [(not cfg.show_threshold, "nothreshold"), (cfg.show_min_error_threshold, "minerror"),
                      (cfg.x_tick_labels == "logodds", "logodds"), (cfg.minimal, "minimal")]:
        if on:
            parts.append(token)
    return "_".join(parts)


def plot_figure(ax, df, cfg: Config) -> None:
    thresholds = np.linspace(*DETECTOR_X_LIMITS, cfg.n_grid)          # on the log-odds
    rates = rates_by_threshold(df["ai_written"], df[LOGODDS_COL], thresholds)
    handles, labels = [], []
    for metric, color in METRIC_COLORS.items():
        ax.plot(thresholds, rates[metric], color=color, lw=CURVE_LW, zorder=3)
        handles.append(Line2D([], [], color=color, lw=CURVE_LW))
        labels.append(metric)
    if cfg.show_threshold:
        threshold, name = chosen_threshold(cfg.threshold)
        ax.axvline(threshold, **THRESHOLD_KWARGS)
        handles.append(Line2D([], [], **THRESHOLD_KWARGS))
        labels.append(name)
    if cfg.show_min_error_threshold:
        ax.axvline(min_error_threshold(df["ai_written"], df[LOGODDS_COL]), **MIN_ERROR_THRESHOLD_KWARGS)
        handles.append(Line2D([], [], **MIN_ERROR_THRESHOLD_KWARGS))
        labels.append("min-error threshold")
    # The same axis label as the distributions figure (a longer "threshold on
    # the ..." would not fit); the threshold lines show what is swept.
    set_detector_x_axis(ax, cfg.x_tick_labels, cfg.minimal)
    ax.set_ylim(0, 1.02)
    ax.set_yticks(RATE_TICKS)
    if cfg.minimal:
        return
    ax.set_ylabel("rate")
    ax.legend(handles, labels, loc="center left", bbox_to_anchor=(1.01, 0.5), **LEGEND_KWARGS)


def format_row(df, logodds_threshold: float, mark: str) -> str:
    """One table row: the four rates at a threshold given on the log-odds."""
    counts = confusion_counts(df["ai_written"], df[LOGODDS_COL], logodds_threshold)
    cells = "".join(f"{f(counts):>13.4f}" for f in (sensitivity, specificity, precision, error_rate))
    return f"    {float(logistic(logodds_threshold)):>9.4f} {mark:<1}{cells}"


def report_lines(cfg: Config, df) -> list:
    header = "    threshold x    sensitivity  specificity    precision   error rate"
    min_error = min_error_threshold(df["ai_written"], df[LOGODDS_COL])
    threshold, name = chosen_threshold(cfg.threshold)
    return [
        "=== L6 AI-text detector: threshold sweep (ILLUSTRATIVE, not a real detector) ===",
        f"  dataset             : data/essays.csv (n = {len(df)}, {int(df['ai_written'].sum())} AI-written)",
        f"  sweep               : threshold on the log-odds, {DETECTOR_X_LIMITS[0]:g} to "
        f"{DETECTOR_X_LIMITS[1]:g}, {cfg.n_grid} thresholds",
        describe_x_tick_labels(cfg.x_tick_labels),
        "  drawn               : " + ", ".join(name for name, on in [
            ("sensitivity, specificity, precision", True), (name, cfg.show_threshold),
            ("min-error threshold", cfg.show_min_error_threshold)] if on),
        minimal_line(cfg.minimal),
        format_threshold(name, threshold),
        *format_min_error(df["ai_written"], df[LOGODDS_COL], threshold, name),
        SCORE_NOTE,
        "  --- rates at the marked thresholds (flag if detector output >= threshold) ---",
        header,
        format_row(df, threshold, "*"),
        format_row(df, min_error, "M"),
        f"    (* {name}, M min-error threshold)",
        "  --- at other thresholds ---",
        header,
        *[format_row(df, float(logit(t)), "") for t in sorted(cfg.report_thresholds)],
        "  note: raising the threshold trades sensitivity for specificity; precision rises with it, "
        "since fewer human-written essays are flagged.",
    ]


def make_figure(cfg: Config) -> None:
    """One figure and its report, for the settings in cfg."""
    df = load_essays()
    fig, ax = new_canvas(cfg.fig_width_cm, cfg.fig_height_cm, DETECTOR_MARGINS_FULL_CM,
                         DETECTOR_MARGINS_MINIMAL_CM if cfg.minimal else None)
    plot_figure(ax, df, cfg)
    save_outputs(fig, ax, report_lines(cfg, df), cfg.out_dir, build_stem(cfg))


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """One figure per FIGURE_SET entry (CONFIG with the entry's fields overridden)."""
    apply_style()
    for overrides in figure_set:
        make_figure(replace(cfg, **overrides))
    plt.show()


if __name__ == "__main__":
    main()
