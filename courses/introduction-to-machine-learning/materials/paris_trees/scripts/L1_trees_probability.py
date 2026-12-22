"""
Lecture 1, slides 20-36 (also recapped in Lecture 2, slides 4-5): the rules
of probability on real data, the City of Paris tree inventory ("Les
Arbres").

Two variables, as on the slides:
    X = trunk circumference (cm), continuous, binned into 60 cm brackets
        (0-60, 60-120, ...); the slides write P(X = x) for a bracket;
    Y = tree location, categorical: street (Alignement) or park (Jardin);
        the slides write P(Y = y).
Every probability is a relative frequency over the n trees kept after
cleaning, P(X = x_i, Y = y_j) = n_ij / n (the frequentist view of slide 20).

Figures (results/, PDF; slides of Lecture 1):
    L1_trees_marginal_location.pdf       slides 20-23: P(Y), one bar per
                                         location, the value on each bar
    L1_trees_marginal_circumference.pdf  slides 22-23, 32-36: P(X)
    L1_trees_joint_and_marginals.pdf     slides 24-30: the joint P(X, Y)
                                         (heatmap) with P(X) above and P(Y)
                                         to the right, each the sum of the
                                         joint over the other variable (sum
                                         rule)
    L1_trees_conditionals.pdf            slides 28-29: P(X | Y = street),
                                         P(X | Y = park) and P(X) side by
                                         side per bracket (product rule,
                                         independence)
The slides show these figures cropped, with their own axis text and in an
earlier style (fonts, colours); same data and numbers.
Report (results/L1_trees_probability.txt, also printed): exploration and
cleaning counts, the joint and both marginals, the conditional means, the
Bayes' theorem worked example (the bracket with the largest
prior-to-posterior shift for park trees) and the independence check
max |P(X, Y) - P(X) P(Y)|.

Data: data/les-arbres.json (not in git, about 109 MB; how to download it
and the sha256 of the version used for the slides: ../README.md). The
report checks the sha256. Cleaning: rows with a missing circumference or
location are dropped, circumferences outside [1, 600] cm (unmeasured
trees and data-entry errors), and every location other than street and
park (cemeteries, schools, sports grounds, ...).

Run: python materials/paris_trees/scripts/L1_trees_probability.py (from
any working directory). No randomness: the outputs depend only on the data
file and the Config.

Notation: X, Y, P(.) as on the slides (capital P for the probability of a
discrete event; the figure labels say "Probability" in words). Code:
circumference (cm), location.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cmcrameri.cm as cmc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Make materials/ importable (for common.plot_style, the course-wide figure
# style), whatever the working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report, file_sha256  # noqa: E402
from common.plot_style import (  # noqa: E402
    TICK_FONTSIZE, apply_style, hide_top_right_spines, new_figure, new_figure_cm, save_pdf, tight_layout,
)

EXAMPLE_DIR = Path(__file__).resolve().parents[1]      # materials/paris_trees/
STEM = "L1_trees"
REPORT_NAME = "L1_trees_probability.txt"


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    data_path: Path = EXAMPLE_DIR / "data" / "les-arbres.json"
    # sha256 of the data version used for the slides (see ../README.md);
    # the report says whether the file read has it.
    data_sha256: str = "3fc83cb77d463dfe3b1b1024efc1a2e2614f4587e0c61c59641ee5c4350e79e1"
    # Binning of the circumference X:
    #   "fixed_width" brackets of exactly bin_width_cm cm from 0 (0-60, 60-120,
    #                 ...), their number derived from the data range (slides);
    #   "quantile"    pd.qcut into n_bins brackets of roughly equal counts;
    #   "equal_width" n_bins brackets of equal width over the data range (the
    #                 upper ones nearly empty: circumference is right-skewed).
    bin_strategy: str = "fixed_width"
    bin_width_cm: float = 60
    n_bins: int = 10
    # Cleaning: circumferences outside [circ_min_cm, circ_max_cm] are dropped
    # (0 = unmeasured or newly planted; extreme values = data-entry errors).
    circ_min_cm: float = 1
    circ_max_cm: float = 600
    # Bayes' worked example: the location conditioned on, and the smallest
    # share of the trees a bracket needs to be eligible (a "largest shift"
    # among nearly empty brackets would be statistically fragile).
    bayes_category: str = "Jardin"
    min_bracket_share: float = 0.02
    # Figures: sizes (width, height) in cm; dpi at creation and when saving
    # (constrained / tight layout round at this resolution, so changing it
    # shifts the figures slightly; it also sets the heatmap's raster).
    joint_figsize_cm: tuple = (20, 10)
    marginal_figsize_cm: tuple = (12, 6)
    conditional_figsize_cm: tuple = (12, 6)
    figure_dpi: int = 150
    # Marginal P(Y): the value on each bar (on the slides), and an optional
    # title (None: no title, as on the slides).
    location_value_labels: bool = True
    location_title: str = None
    out_dir: Path = EXAMPLE_DIR / "results"


CONFIG = Config()

CIRC_COL = "circonferenceencm"
Y_COL = "domanialite"
# The two dominant locations (street vs. park trees); every other category
# is excluded from this binary comparison. Chosen over the genus ("genre")
# since it splits cleanly into two large, natural categories.
Y_CATEGORIES = ["Alignement", "Jardin"]
Y_LABELS = {"Alignement": "street (Alignement)", "Jardin": "park (Jardin)"}
# Qualitative colours and a sequential map (Crameri lajolla). The marginal
# colour is Paul Tol's teal, not Okabe-Ito bluish green (#009E73), which
# deuteranopes cannot tell from the park brown in the conditionals figure.
STREET_COLOR = "#2066A8"   # blue
PARK_COLOR = "#8B5E3C"     # brown
MARGINAL_COLOR = "#44AA99" # teal: circumference marginal (and the pooled bars)
SEQUENTIAL_CMAP = cmc.lajolla


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_and_explore(cfg: Config, log: Report) -> pd.DataFrame:
    """Load the JSON inventory and report its structure."""
    with open(cfg.data_path) as f:
        df = pd.DataFrame(json.load(f))

    log.rule("STEP 0 -- DATA EXPLORATION")
    sha = file_sha256(cfg.data_path)
    log(f"Data file: {cfg.data_path.name}, sha256 {sha} "
        f"({'the version used for the slides' if sha == cfg.data_sha256 else 'NOT the version used for the slides'})")
    log(f"Number of records: {len(df)}")
    log(f"Columns: {list(df.columns)}")
    log()
    log(f"'{CIRC_COL}' (trunk circumference, cm) summary:")
    log(df[CIRC_COL].describe().to_string())
    log()
    log(f"'{Y_COL}' value counts:")
    log(df[Y_COL].value_counts(dropna=False).to_string())
    log()
    log(f"Missing values:\n{df[[CIRC_COL, Y_COL]].isna().sum().to_string()}")
    log()

    # Sanity check: a top-2 split suspiciously close to 50/50 can be an
    # artefact of how a dataset was built rather than a population fact, so
    # it is worth ruling out before treating a marginal as informative.
    log.rule("SANITY CHECK -- artificial-balance screen for candidate Y variables", "-")
    for col in [Y_COL, "genre"]:
        top2 = df[col].value_counts(dropna=True).head(2)
        frac = top2.iloc[0] / top2.sum()
        flag = " <-- SUSPICIOUSLY ROUND, POSSIBLE DESIGNED SPLIT" if abs(frac - 0.5) < 0.02 else " (looks naturally occurring)"
        log(f"  {col}: top-2 categories {list(top2.index)}, split {frac:.3f} / {1 - frac:.3f}{flag}")
    log()
    return df


def clean_data(df: pd.DataFrame, cfg: Config, log: Report) -> pd.DataFrame:
    """Keep valid circumferences and the two dominant locations."""
    n0 = len(df)
    df = df.dropna(subset=[CIRC_COL, Y_COL]).copy()
    log(f"Dropped {n0 - len(df)} rows with missing {CIRC_COL} or {Y_COL}")

    invalid_circ = ~df[CIRC_COL].between(cfg.circ_min_cm, cfg.circ_max_cm)
    df = df.loc[~invalid_circ]
    log(f"Dropped {invalid_circ.sum()} rows with {CIRC_COL} outside [{cfg.circ_min_cm}, {cfg.circ_max_cm}] cm "
        f"(zeros/unmeasured trees and extreme outliers)")

    outside_top2 = ~df[Y_COL].isin(Y_CATEGORIES)
    df = df.loc[~outside_top2].reset_index(drop=True)
    log(f"Dropped {outside_top2.sum()} rows outside the top-2 '{Y_COL}' categories {Y_CATEGORIES} "
        f"(cemeteries, schools, sports facilities, etc.)")
    log(f"Remaining: n = {len(df)} rows ({len(df) / n0:.1%} of original)")
    log()
    return df


def compute_circ_bins(df: pd.DataFrame, cfg: Config) -> tuple:
    """(df with a circ_bracket column, bracket labels, bracket edges) for cfg.bin_strategy."""
    if cfg.bin_strategy == "quantile":
        binned, bin_edges = pd.qcut(df[CIRC_COL], q=cfg.n_bins, retbins=True, duplicates="drop")
    elif cfg.bin_strategy == "fixed_width":
        # Edges from 0 (not the data minimum), so the brackets are round
        # multiples of the width (0-60, 60-120, ...) rather than 1-61, 61-121.
        data_max = df[CIRC_COL].max()
        n_edges = int(np.ceil(data_max / cfg.bin_width_cm)) + 1
        bin_edges = np.arange(n_edges) * cfg.bin_width_cm
        if bin_edges[-1] < data_max:
            bin_edges = np.append(bin_edges, bin_edges[-1] + cfg.bin_width_cm)
        binned = pd.cut(df[CIRC_COL], bins=bin_edges, include_lowest=True)
    elif cfg.bin_strategy == "equal_width":
        bin_edges = np.linspace(df[CIRC_COL].min(), df[CIRC_COL].max(), cfg.n_bins + 1)
        binned = pd.cut(df[CIRC_COL], bins=bin_edges, include_lowest=True)
    else:
        raise ValueError(f"bin_strategy must be 'fixed_width', 'quantile' or 'equal_width', not {cfg.bin_strategy!r}.")

    labels = [f"{bin_edges[i]:.0f}-{bin_edges[i+1]:.0f}" for i in range(len(bin_edges) - 1)]
    df = df.copy()
    df["circ_bracket"] = pd.Categorical(binned.cat.rename_categories(labels), categories=labels, ordered=True)
    return df, labels, bin_edges


# ----------------------------------------------------------------------
# Figures (presentation only: they take computed probabilities)
# ----------------------------------------------------------------------
def plot_joint_and_marginals(joint_probs: np.ndarray, circ_bin_labels: list, y_labels: list, cfg: Config):
    """
    The joint P(X, Y) as a heatmap (X horizontal, Y vertical), with P(X) as
    bars above (one per column) and P(Y) as bars to the right (one per row),
    each the sum of the joint over the other variable: the sum rule next to
    the distribution it comes from. joint_probs: (n_brackets, n_locations),
    summing to 1. Returns the figure.
    """
    p_y = joint_probs.sum(axis=0)          # sum over circumference brackets
    p_circ = joint_probs.sum(axis=1)       # sum over location
    n_circ, n_y = joint_probs.shape

    # Constrained layout fits the panels and their labels inside the fixed
    # page (no bbox_inches="tight", so the saved size is exact).
    fig = new_figure_cm(*cfg.joint_figsize_cm, dpi=cfg.figure_dpi, layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[4, 1.2, 0.25], height_ratios=[1, 4], wspace=0.08, hspace=0.08)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_main = fig.add_subplot(gs[1, 0])
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_main)
    ax_cbar = fig.add_subplot(gs[1, 2])
    for ax in (ax_top, ax_main, ax_right):   # the colour bar draws its own outline
        hide_top_right_spines(ax)

    im = ax_main.imshow(joint_probs.T, cmap=SEQUENTIAL_CMAP, aspect="auto")   # rows: location, columns: X
    ax_main.set_xticks(range(n_circ))
    ax_main.set_xticklabels(circ_bin_labels, rotation=45, ha="right")
    ax_main.set_yticks(range(n_y))
    ax_main.set_yticklabels(y_labels)
    fig.colorbar(im, cax=ax_cbar)

    ax_top.bar(range(n_circ), p_circ, color=MARGINAL_COLOR, edgecolor="black")
    ax_top.set_xlim(ax_main.get_xlim())
    ax_top.set_ylim(0, p_circ.max() * 1.2)
    ax_top.set_xticks([])

    ax_right.barh(range(n_y), p_y, color=[STREET_COLOR, PARK_COLOR][:n_y], edgecolor="black")
    ax_right.set_xlim(0, p_y.max() * 1.1)
    ax_right.tick_params(labelleft=False)
    return fig


def plot_marginal_bar(probs, labels, color, xlabel: str, cfg: Config, title: str = None,
                      value_labels: bool = False):
    """
    One marginal (already summed from the joint) as a bar chart, optionally
    with the value on each bar (3 decimals) and a title. Returns the figure.
    """
    fig, ax = new_figure(*cfg.marginal_figsize_cm, dpi=cfg.figure_dpi)
    rotate = len(labels) > 3
    bars = ax.bar(range(len(labels)), probs, color=color, edgecolor="black")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45 if rotate else 0, ha="right" if rotate else "center")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Probability")
    ax.set_title(title or "")
    ax.set_ylim(0, max(probs) * 1.2)
    if value_labels:
        ax.bar_label(bars, fmt="%.3f", fontsize=TICK_FONTSIZE)
    tight_layout(fig)
    return fig


def plot_conditional_distributions(circ_by_category: dict, bin_edges, circ_bin_labels: list, cfg: Config):
    """
    P(X | Y = street), P(X | Y = park) and the pooled P(X), three bars side
    by side per circumference bracket (overlaid transparent bars were hard to
    tell apart), on the brackets of the joint figure, so the two compare cell
    by cell. Bars are probability mass per bracket (counts / total, each
    series summing to 1), not a density. Returns the figure.
    """
    fig, ax = new_figure(*cfg.conditional_figsize_cm, dpi=cfg.figure_dpi)
    bin_edges = np.asarray(bin_edges)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    group_width = np.diff(bin_edges) * 0.85  # leaves gaps between bracket groups
    colors = {"Alignement": STREET_COLOR, "Jardin": PARK_COLOR}

    all_circ = np.concatenate(list(circ_by_category.values()))
    series = list(circ_by_category.items()) + [("marginal", all_circ)]
    bar_width = group_width / len(series)
    for i, (category, values) in enumerate(series):
        # Mass per bracket, counts / total: density=True would also divide by
        # the 60 cm bracket width, giving bars that do not sum to 1.
        counts, _ = np.histogram(values, bins=bin_edges)
        offset = (i - (len(series) - 1) / 2) * bar_width
        ax.bar(bin_centers + offset, counts / counts.sum(), width=bar_width,
               color=colors.get(category, MARGINAL_COLOR), edgecolor="w")
    ax.set_xticks(bin_centers)
    ax.set_xticklabels(circ_bin_labels, rotation=45, ha="right")
    tight_layout(fig)
    return fig


# ----------------------------------------------------------------------
# Probability rules
# ----------------------------------------------------------------------
def bayes_worked_example(joint_probs, p_y, p_circ, circ_bin_labels: list, cfg: Config, log: Report) -> None:
    """
    Bayes' theorem P(Y | X) = P(X | Y) P(Y) / P(X) for Y = cfg.bayes_category,
    conditioned on the bracket (among those with at least min_bracket_share
    of the trees) whose posterior moves furthest from the prior.
    """
    cat_idx = Y_CATEGORIES.index(cfg.bayes_category)
    cat_label = Y_LABELS[cfg.bayes_category]
    prior = p_y[cat_idx]
    candidates = []
    for idx, bracket in enumerate(circ_bin_labels):
        likelihood = joint_probs[idx, cat_idx] / prior            # P(X = x | Y = y)
        posterior = likelihood * prior / p_circ[idx]              # P(Y = y | X = x)
        candidates.append((idx, bracket, likelihood, p_circ[idx], posterior))
    eligible = [c for c in candidates if c[3] >= cfg.min_bracket_share]
    excluded = [c for c in candidates if c[3] < cfg.min_bracket_share]
    if not eligible:
        raise ValueError(f"No circumference bracket has at least min_bracket_share = {cfg.min_bracket_share:.2%} "
                         "of the data; lower min_bracket_share or use fewer brackets.")
    chosen_idx, bracket, likelihood, evidence, posterior = max(eligible, key=lambda c: abs(c[4] - prior))

    log.rule("STEP 3 -- BAYES' THEOREM WORKED EXAMPLE")
    log(f"Chosen category: {cat_label}; among the brackets with at least {cfg.min_bracket_share:.2%} of the "
        f"trees, the one giving the largest |posterior - prior| shift is conditioned on.")
    if excluded:
        log("  Excluded (too little mass for a meaningful worked example):")
        for _, br, _, share, _ in excluded:
            log(f"    bracket {br:>10} cm: share = {share:.4%}")
    log("  Eligible:")
    for idx, br, _, share, post in eligible:
        marker = " <-- chosen" if idx == chosen_idx else ""
        log(f"    bracket {br:>10} cm: share = {share:.4%}, posterior = {post:.4f}, shift = {post - prior:+.4f}{marker}")
    log()
    log.rule("BAYES' THEOREM -- WORKED EXAMPLE", "-")
    log(f"  Prior      P({cat_label})                   = {prior:.4f}")
    log(f"  Likelihood P({bracket} cm | {cat_label})     = {likelihood:.4f}")
    log(f"  Evidence   P({bracket} cm)                   = {evidence:.4f}")
    log("-" * 70)
    log(f"  Posterior  P({cat_label} | {bracket} cm)     = {posterior:.4f}")
    log()
    log("  P(Y|X) = P(X|Y) * P(Y) / P(X)")
    log(f"  {posterior:.4f} = {likelihood:.4f} * {prior:.4f} / {evidence:.4f}")
    log()


def main(cfg: Config = CONFIG) -> None:
    # The data file is not in git (too large): stop with instructions
    # instead of a raw FileNotFoundError traceback. The last line is the one
    # make_figures.py shows, so it says what to do.
    if not cfg.data_path.exists():
        sys.exit(f"Data file not found: {cfg.data_path}\n"
                 f"Expected sha256 (version used in the slides): {cfg.data_sha256}\n"
                 "The Paris tree inventory (about 109 MB) is not in the repository: download it to "
                 "materials/paris_trees/data/les-arbres.json, as described in materials/paris_trees/README.md.")
    apply_style()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log = Report()
    log(f"{STEM}_probability: the rules of probability on the Paris tree inventory (Lecture 1)")
    log()
    df = load_and_explore(cfg, log)

    log.rule("STEP 0b -- CLEANING")
    df = clean_data(df, cfg, log)
    df, circ_bin_labels, circ_bin_edges = compute_circ_bins(df, cfg)
    y_labels = [Y_LABELS[c] for c in Y_CATEGORIES]
    log.rule(f"STEP 1 -- CIRCUMFERENCE DISCRETIZED INTO {len(circ_bin_labels)} BRACKETS ({cfg.bin_strategy})")
    log(f"Bracket boundaries (cm): {circ_bin_labels}")
    log()

    # 1. The joint P(X, Y) = n_ij / n and its two marginals (sum rule).
    joint_counts = pd.crosstab(df["circ_bracket"], df[Y_COL])[Y_CATEGORIES]   # fixed column order
    joint_probs = (joint_counts / joint_counts.values.sum()).values
    log("Joint distribution P(X = circumference bracket, Y = location):")
    log(pd.DataFrame(joint_probs, index=circ_bin_labels, columns=y_labels).round(4).to_string())
    log()
    p_y = joint_probs.sum(axis=0)          # sum over circumference brackets
    p_circ = joint_probs.sum(axis=1)       # sum over location
    log("Marginal P(Y = location), via the sum rule over circumference brackets:")
    for label, p in zip(y_labels, p_y):
        log(f"  P({label}) = {p:.4f}")
    log()
    log("Marginal P(X = circumference bracket), via the sum rule over location:")
    for label, p in zip(circ_bin_labels, p_circ):
        log(f"  P({label}) = {p:.4f}")
    log()

    warnings = []
    figures = {
        "joint_and_marginals": plot_joint_and_marginals(joint_probs, circ_bin_labels, y_labels, cfg),
        "marginal_location": plot_marginal_bar(p_y, y_labels, [STREET_COLOR, PARK_COLOR], "Tree location", cfg,
                                               title=cfg.location_title, value_labels=cfg.location_value_labels),
        "marginal_circumference": plot_marginal_bar(p_circ, circ_bin_labels, MARGINAL_COLOR,
                                                    "Circumference bracket (cm)", cfg),
    }

    # 2. The conditionals P(X | Y), per location, on the same brackets.
    circ_by_category = {cat: df.loc[df[Y_COL] == cat, CIRC_COL].to_numpy() for cat in Y_CATEGORIES}
    figures["conditionals"] = plot_conditional_distributions(circ_by_category, circ_bin_edges, circ_bin_labels, cfg)
    for cat in Y_CATEGORIES:
        log(f"Conditional circumference stats -- {Y_LABELS[cat]}: "
            f"mean={circ_by_category[cat].mean():.1f} cm, median={np.median(circ_by_category[cat]):.1f} cm")
    log()
    for name, fig in figures.items():
        warnings += save_pdf(fig, cfg.out_dir, f"{STEM}_{name}")
        plt.close(fig)

    # 3. Bayes' theorem.
    bayes_worked_example(joint_probs, p_y, p_circ, circ_bin_labels, cfg, log)

    # 4. Independence: P(X, Y) = P(X) P(Y) in every cell if X and Y were independent.
    log.rule("STEP 4 -- INDEPENDENCE CHECK")
    max_abs_diff = np.abs(joint_probs - np.outer(p_circ, p_y)).max()
    log(f"Max |P(X,Y) - P(X)P(Y)| across cells: {max_abs_diff:.4f}")
    log("(large deviations indicate circumference and location are not independent)")
    log()

    log.rule("SUMMARY")
    log(f"Figures written to results/ ({cfg.figure_dpi} dpi raster parts): "
        + ", ".join(f"{STEM}_{name}.pdf" for name in figures))
    log(f"Figure warnings: {'; '.join(warnings) if warnings else 'none'}")
    log.write(cfg.out_dir / REPORT_NAME)


if __name__ == "__main__":
    main()
