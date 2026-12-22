"""
Lecture 8, slide 12 (assessment): what holding out data costs.

Slide figure (the default figure_set makes exactly this; the full version,
minimal = False; results/, PDF, with the report and table
L8_split_fraction.{txt,csv}):
    L8_split_fraction-median-band-splits-reference.pdf   L8 slide 12

For assessment we hold out a test part D_test and fit on the rest, D.
On OUR data only (no oracle, no true f, no noise floor), the figure shows
how the test error (the MSE on D_test) behaves as the held-out fraction
changes, the random split being repeated many times. It carries the two
costs of a test set: a small D_test gives a noisy number, a small D gives
a fit that is really worse.

Data: the distance-only runner model (runner/src/selection.py: pace =
4 d^0.1 + eps, eps ~ N(0, sigma^2), sigma = 0.2 min/km), generated in
memory. ONE pool of n_pool = 200 observations: draw_dataset() with
n_dev = 100 and n_test = 100 from np.random.default_rng([random_seed,
dataset_index, 0]) (selection.rngs_for; the same 200 runners, in the same
order, as the L8 showcase dataset), its development and test parts
concatenated in that order. The pool is drawn once and never redrawn.
Nothing is written to runner/data/.

Splits: for each held-out fraction holdout_fraction[j] (0.1, ..., 0.9),
n_test = round(holdout_fraction * n_pool), n_train = n_pool - n_test;
split s (s = 0 ... n_splits - 1) is one permutation of range(n_pool) from
np.random.default_rng([random_seed, j, s]): its first n_test indices are
D_test, the rest D. The order of the draws is part of the definition.
NOTE: with dataset_index = 0 the seed of split (j, s) = (0, 0) equals the
pool's own seed [random_seed, 0, 0]; the report quantifies this.

Method: k-NN regression on distance, k = 5 (uniform weights, Euclidean;
common.fitting.knn_regress_all_k, checked against knn_regress). For each
split: the test error (MSE on D_test), its per-split standard error
s / sqrt(n_test) (s the sd, ddof = 1, of the n_test squared errors) and
the training error (MSE on D, each point counted as its own neighbour,
as in the other L7 and L8 runner scripts).

Figures (12 x 8 cm, fixed margins in cm, common.plot_style L6 layout; all
share their axes, so they overlay): L8_split_fraction-<layers>.pdf, one per
entry of Config.figure_set, against the held-out fraction in percent.
Layers (drawn in this order, bottom to top): show_splits (every split, a
faint dot, spread slightly in x by a fixed offset per split index: no
random jitter; on by default), show_band (10th to 90th percentile band),
show_reference (thin dotted line at the median test error of the 50%
fraction; its legend entry is the only text, gone in minimal mode),
show_train (median training error, thin line; off), show_median (median
over splits, line with dots). y axis from Config.y_min to y_max (default
0.03 to 0.10; None = automatic); split dots outside it are not drawn and
the report counts them. minimal = True writes the same figures without
any text (<name>_minimal.pdf).

Output (results/): the PDFs, L8_split_fraction.csv (per fraction: n_train,
n_test, mean, median, sd, 10th and 90th percentiles of the test error,
mean training error, mean per-split SE, ratio sd / mean SE) and
L8_split_fraction.txt (settings, seeds, the table, what the figure shows,
the checks).

Notation: D the data used to fit, D_test the held-out part; "test error"
the estimate computed on D_test; n_pool, n_train, n_test observations;
k neighbours. Y the random pace and y a realisation (code:
pace_min_per_km).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.fitting import knn_regress, knn_regress_all_k  # noqa: E402
from common.plot_style import (  # noqa: E402
    ERROR_COLORS, L6_FIGSIZE_CM, L6_LEGEND_KWARGS, L6_MARGINS_CM, METHOD_COLORS, apply_style, new_figure_margins_cm,
    save_pdf,
)
from runner.src.analysis import RESULTS_DIR  # noqa: E402
from runner.src.selection import SelectionSetup, draw_dataset, rngs_for  # noqa: E402


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    noise_sd: float = 0.2
    n_dev: int = 100                     # the pool is draw_dataset(n_dev, n_test), both parts concatenated
    n_test_pool: int = 100
    dataset_index: int = 0               # which dataset of the seed (the L8 showcase uses the same)
    k: int = 5                           # k-NN, fixed (not tuned)
    holdout_fraction: list = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    n_splits: int = 200                  # random splits per held-out fraction
    random_seed: int = 29102026          # the lecture date
    # One figure per entry; missing keys take the defaults of LAYER_DEFAULTS.
    figure_set: list = field(default_factory=lambda: [dict()])
    # y axis (MSE), the same whatever is shown, so the PDFs overlay. None: automatic (y_min 0, y_max just above
    # the highest split). Split dots outside the range are not drawn; the report counts them.
    y_min: float = 0.03
    y_max: float = 0.10
    minimal: bool = False               # True: no text at all; same layout; <name>_minimal.pdf (False: the slide)
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

STEM = "L8_split_fraction"
LAYER_DEFAULTS = dict(show_median=True, show_band=True, show_splits=True, show_train=False, show_reference=True)
REFERENCE_FRACTION = 0.5             # show_reference: the median test error at this held-out fraction
TEST_COLOR = METHOD_COLORS["knn_large"]     # k-NN teal, as in the other L7 and L8 figures
TRAIN_COLOR = ERROR_COLORS["train"]         # orange, the L7/L8 training error
BAND_ALPHA = 0.25
QUANTILES = (0.10, 0.90)
# Draw order (zorder): split dots, then the band, then the reference and training lines, then the median.
SPLIT_KWARGS = dict(color=TEST_COLOR, s=3, alpha=0.3, linewidths=0, zorder=1)
BAND_ZORDER = 2
REFERENCE_KWARGS = dict(color="black", ls=":", lw=1.0, zorder=3)
TRAIN_KWARGS = dict(color=TRAIN_COLOR, lw=1.2, zorder=3)
MEDIAN_KWARGS = dict(color=TEST_COLOR, lw=2.0, marker="o", ms=4.5, zorder=4)
SPLIT_SPREAD = 5.0                   # x width (percentage points) over which the split dots are spread
LEGEND_KWARGS = {**L6_LEGEND_KWARGS, "fontsize": 12}


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------
def draw_pool(cfg: Config) -> tuple:
    """(distance, pace) of the pool: draw_dataset's development then test part, concatenated."""
    setup = SelectionSetup(noise_sd=cfg.noise_sd, n_dev=cfg.n_dev, n_test=cfg.n_test_pool)
    data = draw_dataset(setup, rngs_for(cfg.random_seed, cfg.dataset_index)[0])
    return (np.concatenate([data.distance_dev, data.distance_test]),
            np.concatenate([data.pace_dev, data.pace_test]))


def split_sizes(fraction: float, n_pool: int, k: int) -> tuple:
    """(n_train, n_test) for a held-out fraction; raises if k-NN cannot be fitted on n_train points."""
    n_test = int(round(fraction * n_pool))
    n_train = n_pool - n_test
    if not 1 <= n_test < n_pool:
        raise ValueError(f"held-out fraction {fraction} gives n_test = {n_test} with n_pool = {n_pool}.")
    if k > n_train:
        raise ValueError(f"k = {k} exceeds n_train = {n_train} (held-out fraction {fraction}): lower k or the fraction.")
    return n_train, n_test


def split_indices(n_pool: int, n_test: int, random_seed: int, j: int, s: int) -> tuple:
    """(D indices, D_test indices) of split s of fraction index j: one permutation from default_rng([seed, j, s])."""
    order = np.random.default_rng([random_seed, j, s]).permutation(n_pool)
    return order[n_test:], order[:n_test]


def errors_on_split(distance, pace, train, test, k: int) -> dict:
    """
    k-NN fitted on D = (distance, pace)[train]: test error (MSE on D_test
    only), its per-split SE (sd of the squared errors, ddof = 1, over
    sqrt(n_test)) and the training error (MSE on D, each point its own
    neighbour).
    """
    d_train, y_train = distance[train], pace[train]
    squared = (knn_regress_all_k(d_train, y_train, distance[test], [k])[0] - pace[test]) ** 2
    on_train = knn_regress_all_k(d_train, y_train, d_train, [k])[0]
    return dict(test=squared.mean(), se=squared.std(ddof=1) / np.sqrt(len(test)),
                train=np.mean((on_train - y_train) ** 2))


def simulate(distance, pace, cfg: Config) -> dict:
    """Arrays (n_fractions, n_splits) of the test error, its per-split SE and the training error."""
    n_pool = len(pace)
    out = {key: np.empty((len(cfg.holdout_fraction), cfg.n_splits)) for key in ("test", "se", "train")}
    for j, fraction in enumerate(cfg.holdout_fraction):
        _, n_test = split_sizes(fraction, n_pool, cfg.k)
        for s in range(cfg.n_splits):
            train, test = split_indices(n_pool, n_test, cfg.random_seed, j, s)
            for key, value in errors_on_split(distance, pace, train, test, cfg.k).items():
                out[key][j, s] = value
    return out


def summary_table(errors: dict, n_pool: int, cfg: Config) -> pd.DataFrame:
    rows = []
    for j, fraction in enumerate(cfg.holdout_fraction):
        n_train, n_test = split_sizes(fraction, n_pool, cfg.k)
        test = errors["test"][j]
        sd, mean_se = test.std(ddof=1), errors["se"][j].mean()
        rows.append(dict(holdout_fraction=fraction, n_train=n_train, n_test=n_test, test_mean=test.mean(),
                         test_median=np.median(test), test_sd=sd, test_p10=np.quantile(test, QUANTILES[0]),
                         test_p90=np.quantile(test, QUANTILES[1]), train_mean=errors["train"][j].mean(),
                         mean_split_se=mean_se, sd_over_mean_se=sd / mean_se))
    table = pd.DataFrame(rows)
    table.attrs["k"] = cfg.k
    return table


# ----------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------
def run_checks(distance, pace, errors: dict, cfg: Config) -> list:
    """(name, passed, detail) of each check of the report."""
    n_pool = len(pace)
    checks = []
    partition_ok, sizes_ok, leak_ok, helpers_diff = True, True, True, 0.0
    for j, fraction in enumerate(cfg.holdout_fraction):
        n_train, n_test = split_sizes(fraction, n_pool, cfg.k)
        for s in range(cfg.n_splits):
            train, test = split_indices(n_pool, n_test, cfg.random_seed, j, s)
            partition_ok &= (len(np.intersect1d(train, test)) == 0
                             and np.array_equal(np.sort(np.concatenate([train, test])), np.arange(n_pool)))
            sizes_ok &= len(train) == n_train and len(test) == n_test
            # The other helper (one KNeighborsRegressor per k) on D_test and on D.
            for points in (test, train):
                helpers_diff = max(helpers_diff, float(np.max(np.abs(
                    knn_regress(distance[train], pace[train], distance[points], cfg.k)
                    - knn_regress_all_k(distance[train], pace[train], distance[points], [cfg.k])[0]))))
            # D_test only: scrambling the responses of D_test leaves the fit, and so the predictions, unchanged,
            # and the test error equals the mean of n_test squared errors on D_test.
            if s < 5:
                scrambled = pace.copy()
                scrambled[test] = 1000.0 + np.arange(n_test)
                prediction = knn_regress_all_k(distance[train], scrambled[train], distance[test], [cfg.k])[0]
                expected = np.mean((prediction - pace[test]) ** 2)
                leak_ok &= bool(np.isclose(expected, errors["test"][j, s], rtol=0, atol=1e-15))
    checks.append(("D and D_test disjoint, together the whole pool (every split)", partition_ok, ""))
    checks.append(("sizes n_train and n_test (every split)", sizes_ok, ""))
    checks.append(("test error uses D_test only (responses of D_test scrambled before fitting: same "
                   "test error; first 5 splits of each fraction)", leak_ok, ""))
    checks.append(("knn_regress_all_k(ks=[k]) equals knn_regress (every split, on D_test and on D)",
                   helpers_diff < 1e-12, f"max |difference| = {helpers_diff:.1e}"))
    again = simulate(distance, pace, cfg)
    same = all(np.array_equal(errors[key], again[key]) for key in errors)
    pool_again = draw_pool(cfg)
    same &= np.array_equal(pool_again[0], distance) and np.array_equal(pool_again[1], pace)
    checks.append(("two runs with the same seed give identical numbers (pool and every split)", same, ""))
    return checks


def seed_collision_lines(errors: dict, cfg: Config) -> list:
    """The split seeds [seed, j, s] that coincide with the pool's seed [seed, dataset_index, 0]."""
    hits = [(j, 0) for j in range(len(cfg.holdout_fraction)) if j == cfg.dataset_index and cfg.n_splits > 0]
    if not hits:
        return ["  seed overlap: none (no split seed [seed, j, s] equals the pool's [seed, dataset_index, 0])"]
    j, s = hits[0]
    test = errors["test"][j]
    rank = float(np.mean(test < test[s]))
    return [f"  seed overlap: split (j, s) = ({j}, {s}) (held-out fraction {cfg.holdout_fraction[j]:g}) uses "
            f"default_rng([{cfg.random_seed}, {j}, {s}]), the pool's own generator, so its permutation is built from "
            f"the same random stream as the pool's distances. One split of {cfg.n_splits * len(cfg.holdout_fraction)}; "
            f"its test error {test[s]:.4f} sits at the {rank:.0%} quantile of its fraction's {cfg.n_splits} splits. "
            "A seed with an extra word (e.g. [seed, 5, j, s]) would avoid the overlap; the seeds of the slide figure are kept."]


# ----------------------------------------------------------------------
# Figure
# ----------------------------------------------------------------------
def figure_name(layers: dict) -> str:
    shown = [name for name, key in (("median", "show_median"), ("band", "show_band"), ("splits", "show_splits"),
                                    ("train", "show_train"), ("reference", "show_reference")) if layers[key]]
    return "-".join([STEM] + shown)


def reference_level(table: pd.DataFrame):
    """Median test error at REFERENCE_FRACTION held out, or None if that fraction is not in the config."""
    row = table[np.isclose(table["holdout_fraction"], REFERENCE_FRACTION)]
    return float(row["test_median"].iloc[0]) if len(row) else None


def y_limits(errors: dict, cfg: Config) -> tuple:
    """(y_min, y_max) of every figure: the config values, None replaced by 0 and just above the highest split."""
    return (0.0 if cfg.y_min is None else cfg.y_min,
            1.05 * float(errors["test"].max()) if cfg.y_max is None else cfg.y_max)


def plot(table: pd.DataFrame, errors: dict, layers: dict, y_lim: tuple, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    percent = 100 * table["holdout_fraction"].to_numpy()
    handles, labels = [], []
    if layers["show_splits"]:
        # A fixed offset per split index (the split order is random, so this looks like jitter).
        offsets = SPLIT_SPREAD * (np.arange(cfg.n_splits) / max(cfg.n_splits - 1, 1) - 0.5)
        for j, x in enumerate(percent):
            ax.scatter(x + offsets, errors["test"][j], **SPLIT_KWARGS)
        handles.append(Line2D([], [], marker="o", ls="", color=TEST_COLOR, alpha=0.5, ms=3))
        labels.append("one split")
    if layers["show_band"]:
        ax.fill_between(percent, table["test_p10"], table["test_p90"], color=TEST_COLOR, alpha=BAND_ALPHA, lw=0,
                        zorder=BAND_ZORDER)
        handles.append(Patch(color=TEST_COLOR, alpha=BAND_ALPHA))
        labels.append("10th-90th percentile")
    if layers["show_median"]:
        ax.plot(percent, table["test_median"], **MEDIAN_KWARGS)
        handles.append(Line2D([], [], **MEDIAN_KWARGS))
        labels.append("median over splits")
    if layers["show_train"]:
        ax.plot(percent, np.median(errors["train"], axis=1), **TRAIN_KWARGS)
        handles.append(Line2D([], [], **TRAIN_KWARGS))
        labels.append("training error (median)")
    ax.set_xlim(5, 95)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    reference = reference_level(table)
    if layers["show_reference"] and reference is not None:
        ax.axhline(reference, **REFERENCE_KWARGS)
        handles.append(Line2D([], [], **REFERENCE_KWARGS))
        labels.append(f"median at {100 * REFERENCE_FRACTION:.0f}%")
    ax.set_ylim(*y_lim)
    ax.set_xlabel(r"held-out fraction (%)")
    ax.set_ylabel("test error (MSE)")
    if handles:
        ax.legend(handles, labels, loc="upper left", **LEGEND_KWARGS)
    return save_pdf(fig, cfg.out_dir, figure_name(layers), minimal=cfg.minimal)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def shape_lines(table: pd.DataFrame) -> list:
    """What the figure shows, read off the table (not tuned)."""
    pct = (100 * table["holdout_fraction"]).round().astype(int).to_numpy()
    median = table["test_median"].to_numpy()
    width = (table["test_p90"] - table["test_p10"]).to_numpy()
    low = int(np.argmin(median))
    steps = np.diff(median)
    rising_from = next((i for i in range(len(steps)) if np.all(steps[i:] > 0)), None)
    lines = ["", "--- what the figure shows ---",
             f"  median test error: lowest at {pct[low]}% held out ({median[low]:.4f}); "
             f"{median[0]:.4f} at {pct[0]}%, {median[-1]:.4f} at {pct[-1]}% "
             f"({median[-1] / median[low]:.2f} x the lowest)"]
    if rising_from is None:
        lines.append("  the median does not rise steadily at the right end (unexpected: see the table)")
    else:
        lines.append(f"  the median rises at every step from {pct[rising_from]}% to {pct[-1]}% held out "
                     f"(steps: " + ", ".join(f"{d:+.4f}" for d in steps[rising_from:]) + ")")
        flat = median[:rising_from + 1]
        lines.append(f"  before that ({pct[0]}% to {pct[rising_from]}%) the median stays within {flat.min():.4f} to "
                     f"{flat.max():.4f}: a range of {flat.max() - flat.min():.4f}, against a mean per-split SE of "
                     f"{table['mean_split_se'].iloc[:rising_from + 1].min():.4f} or more there, i.e. flat within the "
                     f"noise. With k = {table.attrs['k']} the fit barely worsens until D is small.")
    narrow = int(np.argmin(width))
    lines.append(f"  band (10th-90th percentile) widest at {pct[int(np.argmax(width))]}% ({width.max():.4f}), "
                 f"narrowest at {pct[narrow]}% ({width[narrow]:.4f}); widths: "
                 + ", ".join(f"{p}% {w:.4f}" for p, w in zip(pct, width)))
    return lines


def range_lines(table: pd.DataFrame, errors: dict, y_lim: tuple, cfg: Config) -> list:
    """The y range of the figures, the reference level, and the split dots (and curves) falling outside the range."""
    y_min, y_max = y_lim
    test = errors["test"]
    below, above = (test < y_min).sum(axis=1), (test > y_max).sum(axis=1)
    reference = reference_level(table)
    lines = ["", "--- figure y range ---",
             f"  y axis {y_min:g} to {y_max:g} (config y_min = {cfg.y_min}, y_max = {cfg.y_max}; None = automatic)",
             f"  reference line (show_reference): " + (f"median test error at {100 * REFERENCE_FRACTION:.0f}% held "
                                                       f"out = {reference:.4f}" if reference is not None else
                                                       f"not drawn: {REFERENCE_FRACTION} is not a held-out fraction"),
             f"  split dots outside the range (not drawn): {int(below.sum() + above.sum())} of {test.size} "
             f"({int(below.sum())} below, {int(above.sum())} above)"]
    for j, fraction in enumerate(cfg.holdout_fraction):
        if below[j] or above[j]:
            lines.append(f"    {100 * fraction:>3.0f}%: {below[j]} below, {above[j]} above (range of the splits "
                         f"{test[j].min():.4f} to {test[j].max():.4f})")
    for column, name in [("test_median", "median"), ("test_p10", "10th percentile"), ("test_p90", "90th percentile")]:
        out = table[(table[column] < y_min) | (table[column] > y_max)]
        if len(out):
            lines.append(f"  the {name} leaves the range at " + ", ".join(f"{100 * f:.0f}%" for f in
                                                                          out["holdout_fraction"]))
    return lines


def format_report(table: pd.DataFrame, n_pool: int, checks: list, collision: list, figure_range: list, cfg: Config,
                  canvas_warnings: list) -> list:
    lines = [
        "=== L8 what holding out data costs: test error against the held-out fraction (slide 12) ===",
        f"  data           : distance-only runner model, pace = 4 d^0.1 + N(0, {cfg.noise_sd:g}^2) min/km, generated "
        "in memory (runner/src/selection.py); nothing written to runner/data/",
        f"  pool           : n_pool = {n_pool}: draw_dataset(n_dev = {cfg.n_dev}, n_test = {cfg.n_test_pool}) from "
        f"default_rng([{cfg.random_seed}, {cfg.dataset_index}, 0]) (the same 200 runners, in the same order, as the "
        "L8 showcase dataset), development then "
        "test part concatenated; drawn once",
        f"  splits         : {cfg.n_splits} per held-out fraction; split s of fraction index j: one permutation of "
        f"range({n_pool}) from default_rng([{cfg.random_seed}, j, s]), first n_test indices D_test, the rest D",
        f"  method         : k-NN on distance, k = {cfg.k} (fixed, not tuned), uniform weights, Euclidean "
        "(common.fitting.knn_regress_all_k)",
        "  test error     : MSE on D_test of the fit on D; per-split SE = sd of the n_test squared errors (ddof = 1) "
        "/ sqrt(n_test)",
        "  training error : MSE on D, each point counted as its own neighbour",
        f"  random_seed    : {cfg.random_seed}",
        f"  figure         : PDF, {L6_FIGSIZE_CM[0]:g} x {L6_FIGSIZE_CM[1]:g} cm canvas, fixed margins {L6_MARGINS_CM}",
        "",
        "--- test error over splits, per held-out fraction ---",
        f"  {'held out':>8}{'n_train':>8}{'n_test':>7}{'mean':>8}{'median':>8}{'sd':>8}{'p10':>8}{'p90':>8}"
        f"{'train':>8}{'mean SE':>9}{'sd/SE':>7}{'fpc':>6}",
    ]
    for _, r in table.iterrows():
        fpc = np.sqrt(1 - r.n_test / n_pool)
        lines.append(f"  {100 * r.holdout_fraction:>7.0f}%{r.n_train:>8.0f}{r.n_test:>7.0f}{r.test_mean:>8.4f}"
                     f"{r.test_median:>8.4f}{r.test_sd:>8.4f}{r.test_p10:>8.4f}{r.test_p90:>8.4f}{r.train_mean:>8.4f}"
                     f"{r.mean_split_se:>9.4f}{r.sd_over_mean_se:>7.2f}{fpc:>6.2f}")
    below = table.loc[table["sd_over_mean_se"] < 1, "holdout_fraction"]
    lines += [
        "  train = mean training error; mean SE = mean over splits of s / sqrt(n_test); sd/SE = sd of the test error",
        "  across splits over the mean per-split SE; fpc = sqrt(1 - n_test / n_pool), the finite-pool factor.",
        "  The per-split SE counts the test noise as if D_test were drawn from an infinite population; a ratio",
        "  above 1 is extra spread from D changing from split to split.",
    ]
    if len(below):
        lines.append(f"  NOTE (perhaps unexpected): the ratio is BELOW 1 at "
                     + ", ".join(f"{100 * f:.0f}%" for f in below) + " held out. Here the spread across splits "
                     "is smaller than the test noise alone would give, because every D_test is drawn without "
                     f"replacement from the same {n_pool} points (sd shrinks by about fpc), and this outweighs the "
                     "extra spread from D. So in this setting the ratio does not isolate the contribution of D. "
                     "Ratio above 1.5 (D clearly dominates): "
                     + (", ".join(f"{100 * r.holdout_fraction:.0f}% (n_train = {r.n_train:.0f})"
                                  for _, r in table[table["sd_over_mean_se"] > 1.5].iterrows()) or "none") + ".")
    lines += shape_lines(table)
    lines += [
        "",
        "--- one finite pool ---",
        f"  All splits come from ONE pool of {n_pool} observations: the splits overlap, and D_test is drawn without "
        f"replacement from those {n_pool} points. At large held-out fractions D_test covers most of the pool, so "
        "the test sets of different splits share most of their points and the spread across splits understates "
        "the spread one would see across independent datasets.",
        "",
        "--- checks ---",
    ]
    for name, passed, detail in checks:
        lines.append(f"  [{'PASS' if passed else 'FAIL'}] {name}" + (f" ({detail})" if detail else ""))
    lines += collision
    lines += figure_range
    lines += ["", "  figure warnings: " + ("; ".join(canvas_warnings) if canvas_warnings else "none")]
    return lines


def main(cfg: Config = CONFIG) -> None:
    apply_style()
    distance, pace = draw_pool(cfg)
    n_pool = len(pace)
    errors = simulate(distance, pace, cfg)
    table = summary_table(errors, n_pool, cfg)
    checks = run_checks(distance, pace, errors, cfg)
    # The same y axis whatever the layers (so the PDFs overlay): from every split's test error.
    y_lim = y_limits(errors, cfg)
    canvas_warnings = []
    for figure_layers in cfg.figure_set:
        canvas_warnings += plot(table, errors, {**LAYER_DEFAULTS, **figure_layers}, y_lim, cfg)
    table.to_csv(cfg.out_dir / f"{STEM}.csv", index=False, float_format="%.6g")
    print(f"Saved table to {cfg.out_dir / STEM}.csv")
    log = Report()
    log("\n".join(format_report(table, n_pool, checks, seed_collision_lines(errors, cfg),
                                range_lines(table, errors, y_lim, cfg), cfg, canvas_warnings)))
    log.write(cfg.out_dir / f"{STEM}.txt")
    if not all(passed for _, passed, _ in checks):
        sys.exit("A check failed: see the report.")
    plt.show()


if __name__ == "__main__":
    main()
