"""
Lecture 6, slide 26: the AI-text detector.
Slide figure (the default FIGURE_SET makes exactly this; minimal; results/,
PDF, with a report):
    L6_detector_roc_minimal   L6 slide 26
Run: python materials/ai_detector/scripts/L6_detector_roc.py.

AI-text detector (ILLUSTRATIVE, not a real detector): the ROC
curve. Each threshold gives one point (false positive rate = 1 -
specificity, true positive rate = sensitivity); sweeping it traces the
curve.

Data: data/essays.csv (make_essays.py). The ROC depends only on the
order of the scores, so it is the same for the detector score x and for
its log-odds; ranks and thresholds use the log-odds column (no ties from
rounding near 0 and 1).

Figure: the empirical ROC of the essays (one step per distinct score),
the chance diagonal (dotted), and one dot per marked threshold
(Config.marked_thresholds: (label, threshold on the detector score x in
(0, 1)) pairs; default tau = 1/2 and the operating threshold, 0.7646,
taken from src/model.py). Each dot is the (FPR, TPR) of the rule "flag
if x > threshold", with FPR = FP / (FP + TN) and TPR = TP / (TP + FN),
counted on the essays; the dots take the course palette (not the purple
of the curve). The shared counting function (src/metrics.py) flags at
x >= threshold; the script checks that no essay sits exactly on a marked
threshold, so the two rules flag the same essays. A single entry, the
operating threshold, gives the earlier one-point figure (with a coloured
dot instead of a black one). The legend gives the label of each dot and
the empirical AUC (Mann-Whitney: the share of AI-written / human-written
pairs in which the AI-written essay scores higher).

With minimal = True: no axis labels, no legend, no text (tick marks and
numbers stay), same square plot area as the full version (fixed margins,
common.plot_style.new_canvas()), so the two overlay exactly.

Report (results/<stem>.txt): AUC, and for each marked threshold its
value, (FPR, TPR) and the TP, FN, FP, TN counts.

No randomness (the dataset is read from disk), so no random_seed.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Make materials/ importable (for common/ and ai_detector/src/), whatever
# the working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.plot_style import PALETTE, apply_style, new_canvas  # noqa: E402
from ai_detector.src.metrics import (  # noqa: E402
    confusion_counts, empirical_auc, false_positive_rate, roc_points, sensitivity,
)
from ai_detector.src.model import (  # noqa: E402
    LOGODDS_COL, MODEL, RESULTS_DIR, format_threshold, load_essays, logit,
)
from ai_detector.src.plotting import LEGEND_KWARGS, minimal_line, save_outputs  # noqa: E402


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and rerun the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    show_marked_points: bool = True
    # (label, threshold on the detector score x, in (0, 1)), one dot each.
    # The operating threshold (0.7646) is derived from the model parameters
    # (src/model.py); [("operating threshold", MODEL.score_threshold)]
    # alone gives the earlier one-point figure.
    marked_thresholds: list = field(default_factory=lambda: [
        ("τ = 1/2", 0.5),
        ("operating threshold", MODEL.score_threshold),
    ])
    minimal: bool = True             # no axis labels, no legend, no text (ticks and numbers stay)
    # Size of the full figure in cm (square plot area of 9.6 cm with the margins below).
    fig_width_cm: float = 12.0
    fig_height_cm: float = 11.7
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The figures made by main(): each entry overrides CONFIG for one figure.
# Default: exactly the slide figures (see the docstring).
FIGURE_SET = [
    dict(),                                    # L6 s26
]

# Margins around the plot area (cm). Full: y label and tick numbers on the
# left, x label below. Minimal: tick numbers only.
MARGINS_FULL_CM = {"left": 1.9, "right": 0.5, "bottom": 1.7, "top": 0.4}
MARGINS_MINIMAL_CM = {"left": 1.1, "right": 0.5, "bottom": 0.9, "top": 0.4}

ROC_KWARGS = dict(color=PALETTE["purple"], lw=2.5, zorder=3)
DIAGONAL_KWARGS = dict(color="black", lw=1.0, ls=":", zorder=1)
# Marked thresholds: one colour each, in order, from the course palette
# (purple is the curve, so it is left out).
POINT_COLORS = [PALETTE["orange"], PALETTE["teal"], PALETTE["brown"]]
POINT_KWARGS = dict(marker="o", ls="none", markeredgecolor="white", markersize=15, zorder=5)


def build_stem(cfg: Config) -> str:
    parts = ["L6_detector_roc"]
    for on, token in [(not cfg.show_marked_points or not cfg.marked_thresholds, "nopoint"),
                      (cfg.minimal, "minimal")]:
        if on:
            parts.append(token)
    return "_".join(parts)


def marked_point(df, threshold: float):
    """
    Counts of the rule "flag if x > threshold" for a threshold on the
    detector score x in (0, 1), compared on the log-odds. Raises if an essay
    sits exactly on the threshold, where > and >= (src/metrics.py) differ.
    """
    if not 0 < threshold < 1:
        raise ValueError(f"marked thresholds must be in (0, 1), got {threshold}.")
    logodds_threshold = float(logit(threshold))
    n_on_threshold = int(np.sum(df[LOGODDS_COL] == logodds_threshold))
    if n_on_threshold:
        raise ValueError(f"{n_on_threshold} essay(s) score exactly {threshold}: "
                         "'flag if x > threshold' and 'x >= threshold' differ there.")
    return logodds_threshold, confusion_counts(df["ai_written"], df[LOGODDS_COL], logodds_threshold)


def make_figure(cfg: Config) -> None:
    """One figure and its report, for the settings in cfg."""
    df = load_essays()
    fpr, tpr = roc_points(df["ai_written"], df[LOGODDS_COL])
    auc = empirical_auc(df["ai_written"], df[LOGODDS_COL])
    points = [(label, *marked_point(df, threshold)) for label, threshold in cfg.marked_thresholds]

    fig, ax = new_canvas(cfg.fig_width_cm, cfg.fig_height_cm, MARGINS_FULL_CM,
                         MARGINS_MINIMAL_CM if cfg.minimal else None)
    ax.plot([0, 1], [0, 1], **DIAGONAL_KWARGS)
    ax.step(fpr, tpr, where="post", label=f"AUC {auc:.3f}", **ROC_KWARGS)
    if cfg.show_marked_points:
        for i, (label, _, counts) in enumerate(points):
            ax.plot(false_positive_rate(counts), sensitivity(counts), color=POINT_COLORS[i % len(POINT_COLORS)],
                    label=label, **POINT_KWARGS)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    if not cfg.minimal:
        ax.set_xlabel("false positive rate (1 $-$ specificity)")
        ax.set_ylabel("true positive rate (sensitivity)")
        ax.legend(loc="lower right", **LEGEND_KWARGS)

    n_ai = int(df["ai_written"].sum())
    lines = [
        "=== L6 AI-text detector: ROC curve (ILLUSTRATIVE, not a real detector) ===",
        f"  dataset             : data/essays.csv (n = {len(df)}, {n_ai} AI-written)",
        minimal_line(cfg.minimal),
        f"  AUC                 : {auc:.4f} (Mann-Whitney, on the essays)",
        "  --- marked thresholds (flag if x > threshold; no essay on a threshold) ---"
        + ("" if cfg.show_marked_points else " (not drawn)"),
    ]
    for label, logodds_threshold, counts in points:
        lines += [
            format_threshold(label, logodds_threshold),
            f"    (FPR, TPR)        : ({false_positive_rate(counts):.4f}, {sensitivity(counts):.4f})",
            f"    counts            : TP {counts.tp}, FN {counts.fn}, FP {counts.fp}, TN {counts.tn}",
        ]
    lines.append(f"  empirical curve     : {len(fpr)} points")
    save_outputs(fig, ax, lines, cfg.out_dir, build_stem(cfg))


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """One figure per FIGURE_SET entry (CONFIG with the entry's fields overridden)."""
    apply_style()
    for overrides in figure_set:
        make_figure(replace(cfg, **overrides))
    plt.show()


if __name__ == "__main__":
    main()
