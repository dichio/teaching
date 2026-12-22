"""
Lecture 7, slides 22-23 (and Lecture 8, slide 7): the bias-variance
decomposition of the expected test error against flexibility, next to the
closed forms of ESL 7.3.

Slide figure (the default figure_set and curve_layers make exactly this;
minimal; results/, PDF, with the report and table L7_bv_knn.{txt,csv}):
    L7_bv_curves-bias2-variance-reducible-total_minimal.pdf
                                  L7 slides 22-23, L8 slide 7
The other figures below (the OLS build-up step, closed form, pointwise,
OLS variance) are on no slide: add them to figure_set or
curve_layers. The report and table always hold all the numbers.

For a fit f_hat_D from a random training set D, at an input x,
    E_D,Y (Y - f_hat_D(x))^2 = sigma^2 + bias(x)^2 + variance(x),
    bias(x) = E_D f_hat_D(x) - f(x),   variance(x) = var_D f_hat_D(x),
and the expected test error is its average over x from the input
distribution. Here E_D is the average over R training sets and var_D
uses ddof = 0, so mean (f_hat - f)^2 = bias^2 + variance holds exactly
(checked in the report); the noise sigma^2 is taken in expectation.

ESL eq. 7.10 (k-NN at x0, with the training inputs FIXED and only the
noise random): bias = f(x0) - (1/k) sum f(x_l) over the k neighbours,
variance = sigma^2 / k. Here the inputs are random too (a new set of
distances in every training set), so the neighbour set changes from one
training set to another and the variance is sigma^2/k plus the variance
of the neighbour average of f, (1/k) sum f(x_l): the "design part". The
report splits the simulated variance into these two parts (the noise
part is sigma^2/k in expectation; the cross term vanishes in
expectation).

Data: the distance-only runner model (runner/src/selection.py: pace =
4 d^0.1 + eps, eps ~ N(0, sigma^2), sigma = 0.2 min/km), generated in
memory: R = Config.n_replications training sets of n_train = 50, set r
from np.random.default_rng([random_seed, r, 0]) (the training sets of
L7_bias_variance_fits.py with the same seed). Evaluation: the oracle sample of
n_oracle = 2000 distances drawn from the model's own distance
distribution (default_rng([random_seed, 999999])), so the average over x
respects the sampling density; plus the points x0 in Config.x0_values.
Nothing is written to runner/data/.

Methods: k-NN on distance (uniform weights) for k in Config.k_values;
OLS on distance and on log distance (horizontal lines for the total).

Figures (12 x 8 cm, fixed margins in cm, common.plot_style L6 layout;
the figures of one kind share their axes, so they overlay):
    L7_bv_curves-<layers>         against flexibility 1/k (log axis):
                                  squared bias (brown), variance
                                  (blue), reducible error = bias^2 +
                                  variance (teal), "total" = sigma^2 +
                                  bias^2 + variance (black), noise floor sigma^2
                                  (dark red dashed), OLS totals
                                  (orange solid on distance, purple
                                  dashed on log distance; colours from
                                  plot_style.BIAS_VARIANCE_COLORS); one
                                  figure per
                                  Config.curve_layers entry ("curves") (bias^2, then
                                  + variance, then + total, then + OLS:
                                  "ols" both lines, "ols_distance" or
                                  "ols_log_distance" one of them);
    L7_bv_closed_form             ("closed_form") simulated k-NN variance against 1/k
                                  (log-log), with sigma^2/k (black
                                  dashed) and sigma^2/k + the design part
                                  (dotted);
    L7_bv_pointwise-x0_<x0>km     ("pointwise") the decomposition at a single x0 (5 and
                                  35 km), same axes for both;
    L7_bv_ols_variance            ("ols_variance", with show_ols_variance)
                                  variance of OLS on
                                  distance and on log distance, averaged
                                  over x, against n_train (log-log), with
                                  the theory sigma^2 (number of features
                                  + 1) / n (ESL eq. 2.28 with the
                                  intercept counted).
minimal = True writes the same figures without any text
(<name>_minimal.pdf).

Output (results/): the PDFs, L7_bv_knn.csv (per method, k and point:
bias^2, variance, total, noise and design parts; the OLS variance
against n) and L7_bv_knn.txt (settings, seeds, tables, checks, the k
minimising the total, the comparison with sigma^2/k).

Notation: Y the random pace and y a realisation (code:
pace_min_per_km); D a training set; f the true regression function
(the oracle's view: unknown in practice); k neighbours; n_train observations.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MultipleLocator, NullLocator, ScalarFormatter

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.fitting import knn_regress_all_k  # noqa: E402
from common.plot_style import (  # noqa: E402
    BIAS_VARIANCE_COLORS, L6_FIGSIZE_CM, L6_LEGEND_KWARGS, L6_MARGINS_CM, REFERENCE_LINE_KWARGS, apply_style,
    new_figure_margins_cm, save_pdf, set_inv_k_axis,
)
from runner.src.analysis import RESULTS_DIR  # noqa: E402
from runner.src.generator import true_pace  # noqa: E402
from runner.src.selection import (  # noqa: E402
    FAMILY_LABELS, FAMILY_STYLES, SelectionSetup, candidates_predict_all, draw_oracle, draw_sample, oracle_rng,
    rngs_for,
)


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    noise_sd: float = 0.2
    n_train: int = 50
    n_replications: int = 500
    # The k grid; 25 is included for the comparison with sigma^2/k at k = 1, 7, 25.
    k_values: list = field(default_factory=lambda: [1, 2, 3, 5, 7, 10, 15, 20, 25, 30, 50])
    n_oracle: int = 2000
    x0_values: list = field(default_factory=lambda: [5.0, 35.0])
    # Build-up of L7_bv_curves: one figure per entry, the layers it shows. Layers: "bias2",
    # "variance", "reducible" (bias^2 + variance), "total", and the OLS levels: "ols" (both), "ols_distance" or "ols_log_distance".
    curve_layers: list = field(default_factory=lambda: [
        ["bias2", "variance", "reducible", "total"],                    # L7 s24-25, L8 s7
        # Not on the slides:
        # ["bias2", "variance", "reducible", "total", "ols_distance"],
    ])
    # Figures made: "curves" (one per curve_layers entry), "closed_form", "pointwise" (one per x0),
    # "ols_variance" (needs show_ols_variance). Default: the slide figure only.
    figure_set: list = field(default_factory=lambda: ["curves"])
    # Top of the y axis of the curves and pointwise figures (MSE). k close to n_train has a huge
    # squared bias (0.22 at k = 50): by default the curves leave the plot there. None: everything.
    y_max: float = 0.15
    show_ols_variance: bool = True       # OLS variance against n_train: report and table (and its figure)
    ols_n_values: list = field(default_factory=lambda: [10, 20, 50, 100, 200, 500, 1000])
    ols_n_replications: int = 500
    random_seed: int = 29102026          # the lecture date
    minimal: bool = True                # no text at all; same layout; <name>_minimal.pdf
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

STEM = "L7_bv_knn"
# The identity mean (f_hat - f)^2 = bias^2 + variance holds exactly up to round-off, whose size depends on the
# BLAS/LAPACK under numpy: the report gives PASS / FAIL against this tolerance (as L7_bias_variance_fits.py).
IDENTITY_TOL = 1e-12
LINE_KWARGS = dict(lw=2.2, marker="o", ms=4.0, zorder=4)
OLS_LW = 2.0
THEORY_KWARGS = dict(color="black", ls="--", lw=1.4, zorder=3)
DESIGN_KWARGS = dict(color="black", ls=":", lw=1.4, zorder=3)
# Reference levels and OLS families in the colours of the decomposition figures.
NOISE_LINE_KWARGS = {**REFERENCE_LINE_KWARGS, "color": BIAS_VARIANCE_COLORS["noise"]}
OLS_STYLES = {family: {**FAMILY_STYLES[family], "color": BIAS_VARIANCE_COLORS[family]}
              for family in ["ols_distance", "ols_log_distance"]}
LAYER_LABELS = {"bias2": "bias$^2$", "variance": "variance", "reducible": "bias$^2$ + var.",
                "total": "total"}   # total = sigma^2 + bias^2 + variance
LEGEND_KWARGS = {**L6_LEGEND_KWARGS, "handlelength": 1.4, "frameon": True, "framealpha": 1.0,
                 "edgecolor": "none", "facecolor": "white"}


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------
def decomposition(predictions: np.ndarray, truth: np.ndarray) -> dict:
    """
    Over the training sets (axis 0) and then the points (last axis), for
    predictions (R, ..., n_points): squared bias, variance (ddof = 0) and
    the mean squared error mean (f_hat - f)^2, each averaged over the points.
    """
    mean_fit = predictions.mean(axis=0)
    return dict(bias2=np.mean((mean_fit - truth) ** 2, axis=-1),
                variance=np.mean(predictions.var(axis=0), axis=-1),
                mse=np.mean((predictions - truth) ** 2, axis=(0, -1)))


def simulate(cfg: Config) -> dict:
    """
    Predictions of every candidate (OLS d, OLS log d, k-NN per k) on every
    training set at the oracle points and the x0, and the noise-free
    k-NN fit (neighbour average of f) at the same points.
    """
    setup = SelectionSetup(noise_sd=cfg.noise_sd, n_oracle=cfg.n_oracle)
    oracle_distance, oracle_true = draw_oracle(setup, oracle_rng(cfg.random_seed))
    x0 = np.asarray(cfg.x0_values, dtype=float)
    points = np.concatenate([oracle_distance, x0])
    predictions, neighbour_f = [], []
    for r in range(cfg.n_replications):
        distance, pace, true_train = draw_sample(cfg.n_train, setup, rngs_for(cfg.random_seed, r)[0])
        predictions.append(candidates_predict_all(distance, pace, points, cfg.k_values))
        neighbour_f.append(knn_regress_all_k(distance, true_train, points, cfg.k_values))
    truth = np.concatenate([oracle_true, true_pace(x0, setup.runner_config())])
    return dict(predictions=np.array(predictions), neighbour_f=np.array(neighbour_f), truth=truth,
                n_oracle=len(oracle_distance))


def summary_rows(sim: dict, cfg: Config) -> list:
    """Decomposition per method and k, averaged over the oracle points ("all") and at each x0."""
    n_oracle = sim["n_oracle"]
    columns = {"all": slice(0, n_oracle), **{f"{x:g}": [n_oracle + j] for j, x in enumerate(cfg.x0_values)}}
    methods = [("ols_distance", None), ("ols_log_distance", None)] + [("knn", k) for k in cfg.k_values]
    rows = []
    for where, cols in columns.items():
        dec = decomposition(sim["predictions"][:, :, cols], sim["truth"][cols])
        design = decomposition(sim["neighbour_f"][:, :, cols], sim["truth"][cols])["variance"]
        noise_part = np.mean((sim["predictions"][:, 2:, cols] - sim["neighbour_f"][:, :, cols]).var(axis=0), axis=-1)
        for j, (method, k) in enumerate(methods):
            row = dict(table="decomposition", method=method, k=k, x0_km=where, bias2=dec["bias2"][j],
                       variance=dec["variance"][j], mse=dec["mse"][j],
                       total=cfg.noise_sd ** 2 + dec["bias2"][j] + dec["variance"][j])
            if k is not None:
                row.update(sigma2_over_k=cfg.noise_sd ** 2 / k, noise_part=noise_part[j - 2],
                           design_part=design[j - 2])
            rows.append(row)
    return rows


def ols_variance_rows(cfg: Config) -> list:
    """Variance of OLS (on d and on log d) averaged over the oracle points, against n_train."""
    setup = SelectionSetup(noise_sd=cfg.noise_sd, n_oracle=cfg.n_oracle)
    oracle_distance, _ = draw_oracle(setup, oracle_rng(cfg.random_seed))
    rows = []
    for n in cfg.ols_n_values:
        preds = []
        for r in range(cfg.ols_n_replications):
            distance, pace, _ = draw_sample(n, setup, rngs_for(cfg.random_seed, n, r)[0])
            preds.append(candidates_predict_all(distance, pace, oracle_distance, [])[:2])
        variance = np.mean(np.array(preds).var(axis=0), axis=-1)
        for j, method in enumerate(["ols_distance", "ols_log_distance"]):
            rows.append(dict(table="ols_variance", method=method, n_train=n, variance=variance[j],
                             theory=cfg.noise_sd ** 2 * 2 / n))
    return rows


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def plot_decomposition(sub: pd.DataFrame, layers: list, stem: str, cfg: Config) -> list:
    """bias^2, variance, bias^2 + variance, total against 1/k; OLS totals; noise floor."""
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    knn = sub[sub.method == "knn"].sort_values("k")
    knn = knn.assign(reducible=knn.bias2 + knn.variance)     # the reducible error
    inv_k = 1.0 / knn.k.to_numpy(dtype=float)
    handles, labels = [], []
    for layer in ["bias2", "variance", "reducible", "total"]:
        if layer in layers:
            style = dict(color=BIAS_VARIANCE_COLORS[layer], **LINE_KWARGS)
            ax.plot(inv_k, knn[layer], **style)
            handles.append(Line2D([], [], **style))
            labels.append(LAYER_LABELS[layer])
    for family in ["ols_distance", "ols_log_distance"]:
        if "ols" in layers or family in layers:
            style = dict(lw=OLS_LW, **OLS_STYLES[family])
            ax.axhline(float(sub[sub.method == family].total.iloc[0]), zorder=3, **style)
            handles.append(Line2D([], [], **style))
            labels.append(FAMILY_LABELS[family])
    ax.axhline(cfg.noise_sd ** 2, **NOISE_LINE_KWARGS)
    ax.text(0.01, cfg.noise_sd ** 2 + 0.002, r"$\sigma^2$", transform=ax.get_yaxis_transform(), ha="left",
            va="bottom", fontsize=12, color=BIAS_VARIANCE_COLORS["noise"])
    set_inv_k_axis(ax, cfg.k_values)
    y_top = cfg.y_max or 1.4 * float(knn[["bias2", "variance", "total"]].to_numpy().max())
    ax.set_ylim(0, y_top)
    ax.yaxis.set_major_locator(MultipleLocator(0.05 if y_top > 0.1 else 0.02))   # 4-character tick numbers
    ax.set_ylabel("MSE")
    ax.legend(handles, labels, loc="upper right", ncol=1 if len(handles) <= 2 else 2,
              **{**LEGEND_KWARGS, "columnspacing": 0.8})
    return save_pdf(fig, cfg.out_dir, stem, minimal=cfg.minimal)


def plot_closed_form(sub: pd.DataFrame, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    knn = sub[sub.method == "knn"].sort_values("k")
    k = knn.k.to_numpy(dtype=float)
    k_line = np.geomspace(k.min(), k.max(), 200)
    ax.plot(1 / k_line, cfg.noise_sd ** 2 / k_line, **THEORY_KWARGS)
    ax.plot(1 / k, knn.sigma2_over_k + knn.design_part, **DESIGN_KWARGS)
    style = dict(color=BIAS_VARIANCE_COLORS["variance"], ls="", marker="o", ms=6, zorder=5)
    ax.plot(1 / k, knn.variance, **style)
    set_inv_k_axis(ax, cfg.k_values)
    ax.set_yscale("log")
    ax.set_ylabel("variance", labelpad=1)                  # 10^-3 tick labels: keep the label on the canvas
    # Headroom above the points of the large k, for the legend in the upper left.
    ax.set_ylim(0.6 * cfg.noise_sd ** 2 / max(cfg.k_values), 4 * cfg.noise_sd ** 2)
    ax.legend([Line2D([], [], **style), Line2D([], [], **THEORY_KWARGS), Line2D([], [], **DESIGN_KWARGS)],
              ["simulated", r"$\sigma^2/k$ (fixed inputs)", r"$\sigma^2/k$ + design part"],
              loc="upper left", **LEGEND_KWARGS)
    return save_pdf(fig, cfg.out_dir, "L7_bv_closed_form", minimal=cfg.minimal)


def plot_ols_variance(table: pd.DataFrame, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels = [], []
    for family in ["ols_distance", "ols_log_distance"]:
        sub = table[table.method == family]
        style = dict(color=OLS_STYLES[family]["color"], ls="", marker="o" if family == "ols_distance" else "s",
                     ms=6, mfc="white" if family == "ols_log_distance" else None, mew=1.5, zorder=5)
        ax.plot(sub.n_train, sub.variance, **style)
        handles.append(Line2D([], [], **style))
        labels.append(FAMILY_LABELS[family])
    sub = table[table.method == "ols_distance"]
    ax.plot(sub.n_train, sub.theory, **THEORY_KWARGS)
    handles.append(Line2D([], [], **THEORY_KWARGS))
    labels.append(r"$\sigma^2\,(p+1)/n$, $p$ = 1")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.8 * min(cfg.ols_n_values), 1.25 * max(cfg.ols_n_values))
    ax.xaxis.set_major_locator(FixedLocator([v for v in (10, 30, 100, 300, 1000, 3000)
                                             if min(cfg.ols_n_values) <= v <= max(cfg.ols_n_values)]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("training-set size $n$")
    ax.set_ylabel("variance", labelpad=1)                  # 10^-3 tick labels: keep the label on the canvas
    ax.legend(handles, labels, loc="upper right", **LEGEND_KWARGS)   # large n, large variance: empty
    return save_pdf(fig, cfg.out_dir, "L7_bv_ols_variance", minimal=cfg.minimal)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def format_report(table: pd.DataFrame, cfg: Config, canvas_warnings: list) -> list:
    dec = table[table.table == "decomposition"]
    worst = float((dec.mse - dec.bias2 - dec.variance).abs().max())
    lines = [
        "=== L7 bias-variance decomposition of k-NN against flexibility (L7 slides 22-23; ESL 7.3) ===",
        f"  data           : distance-only runner model, pace = 4 d^0.1 + N(0, {cfg.noise_sd:g}^2) min/km, "
        "generated in memory (runner/src/selection.py); nothing written to runner/data/",
        f"  training sets  : R = {cfg.n_replications} of n_train = {cfg.n_train}; set r from "
        f"default_rng([{cfg.random_seed}, r, 0])",
        f"  evaluation     : oracle sample, n_oracle = {cfg.n_oracle} distances from the model's distance "
        f"distribution, default_rng([{cfg.random_seed}, 999999]); and x0 = "
        + ", ".join(f"{x:g}" for x in cfg.x0_values) + " km",
        "  decomposition  : over the R training sets (ddof = 0), then averaged over the points: total = "
        "sigma^2 + bias^2 + variance (noise in expectation)",
        "  variance parts : noise part = variance of (f_hat - neighbour average of f), sigma^2/k in expectation; "
        "design part = variance of the neighbour average of f (random inputs)",
        f"  random_seed    : {cfg.random_seed}",
        f"  figure         : PDF, {L6_FIGSIZE_CM[0]:g} x {L6_FIGSIZE_CM[1]:g} cm canvas, fixed margins "
        f"{L6_MARGINS_CM}; y axis of the curves up to {cfg.y_max}",
        "",
        f"  check: mean (f_hat - f)^2 = bias^2 + variance in every row (|difference| < {IDENTITY_TOL:g}): "
        f"{'PASS' if worst < IDENTITY_TOL else f'FAIL, max |difference| {worst:.1e}'}",
    ]
    for where in dec.x0_km.unique():
        sub = dec[dec.x0_km == where]
        title = "averaged over the oracle points" if where == "all" else f"at x0 = {where} km"
        knn = sub[sub.method == "knn"]
        best = knn.loc[knn.total.idxmin()]
        lines += ["", f"--- {title} ---",
                  f"  {'method':<18}{'k':>4}{'bias^2':>10}{'variance':>10}{'total':>9}{'sigma^2/k':>11}"
                  f"{'noise part':>12}{'design part':>13}{'var/(s^2/k)':>13}"]
        for row in sub.itertuples():
            if row.method == "knn":
                extra = (f"{row.sigma2_over_k:>11.5f}{row.noise_part:>12.5f}{row.design_part:>13.5f}"
                         f"{row.variance / row.sigma2_over_k:>13.2f}")
                k_text = f"{int(row.k)}"
            else:
                extra, k_text = "", ""
            lines.append(f"  {row.method:<18}{k_text:>4}{row.bias2:>10.5f}{row.variance:>10.5f}{row.total:>9.4f}"
                         + extra)
        lines.append(f"  k minimising the total: k = {int(best.k)} (total {best.total:.4f}); OLS on distance "
                     f"{float(sub[sub.method == 'ols_distance'].total.iloc[0]):.4f}, OLS on log distance "
                     f"{float(sub[sub.method == 'ols_log_distance'].total.iloc[0]):.4f}")
    overall = dec[(dec.x0_km == "all") & (dec.method == "knn")].set_index("k")
    lines += ["", "--- simulated variance vs. sigma^2/k (ESL eq. 7.10), averaged over the oracle points ---"]
    for k in [k for k in (1, 7, 25) if k in overall.index] or list(overall.index[:3]):
        row = overall.loc[k]
        lines.append(f"  k = {int(k):>2}: simulated {row.variance:.5f}, sigma^2/k {row.sigma2_over_k:.5f} "
                     f"(ratio {row.variance / row.sigma2_over_k:.2f}); noise part {row.noise_part:.5f}, "
                     f"design part {row.design_part:.5f}")
    missing = [k for k in (1, 7, 25) if k not in overall.index]
    if missing:
        lines.append(f"  (k = {', '.join(map(str, missing))} not in k_values)")
    lines += [
        "  Why the simulated variance is larger than sigma^2/k: ESL eq. 7.10 holds the training inputs fixed, so "
        "only the noise of the k neighbours varies, and the variance of their average is sigma^2/k. Here every "
        "training set has new distances, so the set of neighbours of a point changes too, and with it the "
        "average of f over them: the design part. Its share grows with k, because the neighbours of a large k "
        "spread over a range where f changes (at k = n_train they are the whole training set and the design "
        "part is var f(X) / n_train).",
    ]
    if cfg.show_ols_variance:
        ols = table[table.table == "ols_variance"]
        lines += ["", f"--- OLS variance against n_train (R = {cfg.ols_n_replications} per n; set r from "
                  f"default_rng([{cfg.random_seed}, n_train, r, 0])), averaged over the oracle points ---",
                  f"  {'n_train':>8}{'theory':>10}{'OLS d':>10}{'ratio':>8}{'OLS log d':>11}{'ratio':>8}"]
        for n in cfg.ols_n_values:
            a = ols[(ols.n_train == n) & (ols.method == "ols_distance")].iloc[0]
            b = ols[(ols.n_train == n) & (ols.method == "ols_log_distance")].iloc[0]
            lines.append(f"  {n:>8}{a.theory:>10.5f}{a.variance:>10.5f}{a.variance / a.theory:>8.2f}"
                         f"{b.variance:>11.5f}{b.variance / b.theory:>8.2f}")
        lines.append("  theory = sigma^2 (number of features + 1) / n with 1 feature, ESL eq. 2.28 with the intercept "
                     "counted: exact on average for the fitted values at the training inputs (the trace of the hat "
                     "matrix), a large-n approximation at new inputs. OLS on distance is biased (the truth is not a "
                     "line in d), and the part of f a line cannot follow acts on the fit like extra noise, so its "
                     "variance is above the theory; on log distance the model is almost right and the ratio is "
                     "closer to 1. Both ratios are above 1 at small n (finite-n excess).")
    lines += ["", "  figure warnings: " + ("; ".join(canvas_warnings) if canvas_warnings else "none")]
    return lines


FIGURES = ("curves", "closed_form", "pointwise", "ols_variance")


def main(cfg: Config = CONFIG) -> None:
    unknown = [name for name in cfg.figure_set if name not in FIGURES]
    if unknown:
        raise ValueError(f"unknown figure(s) {unknown}; choose from {FIGURES}.")
    apply_style()
    sim = simulate(cfg)
    rows = summary_rows(sim, cfg)
    if cfg.show_ols_variance:
        rows += ols_variance_rows(cfg)
    table = pd.DataFrame(rows)
    dec = table[table.table == "decomposition"]
    canvas_warnings = []
    overall = dec[dec.x0_km == "all"]
    if "curves" in cfg.figure_set:
        for layers in cfg.curve_layers:
            canvas_warnings += plot_decomposition(overall, layers, "L7_bv_curves-" + "-".join(layers), cfg)
    if "closed_form" in cfg.figure_set:
        canvas_warnings += plot_closed_form(overall, cfg)
    if "pointwise" in cfg.figure_set:
        for x in cfg.x0_values:
            canvas_warnings += plot_decomposition(dec[dec.x0_km == f"{x:g}"],
                                                  ["bias2", "variance", "reducible", "total"],
                                                  f"L7_bv_pointwise-x0_{x:g}km", cfg)
    if "ols_variance" in cfg.figure_set and cfg.show_ols_variance:
        canvas_warnings += plot_ols_variance(table[table.table == "ols_variance"], cfg)
    table.to_csv(cfg.out_dir / f"{STEM}.csv", index=False, float_format="%.6g")
    print(f"Saved table to {cfg.out_dir / STEM}.csv")
    log = Report()
    log("\n".join(format_report(table, cfg, canvas_warnings)))
    log.write(cfg.out_dir / f"{STEM}.txt")
    plt.show()


if __name__ == "__main__":
    main()
