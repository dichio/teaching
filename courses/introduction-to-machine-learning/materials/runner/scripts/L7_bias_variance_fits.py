"""
Lecture 7, slides 19-21: what bias and variance look like on fitted
curves (ESL 7.3).

Slide figures (the default models make exactly these; minimal; results/,
PDF, with the report and table L7_bv_fits.{txt,csv}):
    L7_bv_fits-knn1-fits-mean-true_minimal.pdf         L7 slides 19-21
    L7_bv_fits-knn25-fits-mean-true_minimal.pdf        L7 slides 19-20
    L7_bv_fits-olsdistance-fits-mean-true_minimal.pdf  L7 slide 21

For each model, R fits on independent training sets, the true regression
function f, and the average fit. At a distance x0 the R predictions
f_hat_D(x0) scatter around their mean (variance) and the mean misses
f(x0) (bias):
    E_D (f_hat_D(x0) - f(x0))^2 = bias(x0)^2 + variance(x0),
    bias(x0) = mean_D f_hat_D(x0) - f(x0),  variance(x0) = var_D f_hat_D(x0)
(averages over the R training sets, ddof = 0, so the identity holds
exactly; checked in the report).

Data: the distance-only runner model (runner/src/selection.py: pace =
4 d^0.1 + eps, eps ~ N(0, sigma^2), sigma = 0.2 min/km), generated in
memory: R = Config.n_replications training sets of n_train = 50, set r
from np.random.default_rng([random_seed, r, 0]) (selection.rngs_for; the
same training sets as L7_bias_variance_knn.py with the same seed). Nothing is written to runner/data/.

Models (Config.models, one figure each): k-NN on distance with any k
("knn_<k>", uniform weights; default k = 1 and 25), OLS on distance
("ols_distance", default), and OLS on log distance ("ols_log_distance").

Figures (12 x 8 cm, fixed margins in cm, common.plot_style L6 layout; the
same canvas and axes for every model, so they overlay): the R fits, light;
their mean, bold (teal for k-NN; OLS on distance orange #F1A226, the
Lecture 2 linear-fit colour; OLS on log distance brown dashed);
the true f, black dotted (as in L7_three_datasets.py); at each x0 in
Config.x0_values (default 5 km, in the dense 1-10 km region, and 35 km,
where runners are sparse) a thin dashed vertical marker, the R
predictions at x0 as dots, the mean prediction (filled circle) and f(x0)
(black dot), and (show_bias_variance) the bias as a purple bracket
between them (left of x0) and the spread as an orange bar of +- one sd
(right of x0). Pace axis Config.y_limits, by default the Lecture 2 range
of L7_three_datasets.py (3:51 to 5:44; fits and f above it leave the
plot), ticks in M:SS. Layers: show_fits, show_mean_fit, show_true_f,
show_x0, show_bias_variance (only with show_x0); minimal = True writes
the same figures without any text (<name>_minimal.pdf).

Output (results/): L7_bv_fits-<model>-<layers>[_minimal].pdf (layers:
fits, mean, true, then x0 with bias and spread, or x0marks without) and
L7_bv_fits.txt (per model and x0: mean prediction, f(x0), bias, variance,
the identity check; the same with R_check = 500 training sets, to back
the note on the sparse region), L7_bv_fits.csv (those numbers).

Notation: Y the random pace and y a realisation (code:
pace_min_per_km); d the distance; D a training set; f the true
regression function (the oracle's view: unknown in practice); k neighbours.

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
from matplotlib.ticker import FuncFormatter

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.fitting import knn_regress_all_k, ols_fit_predict  # noqa: E402
from common.plot_style import (  # noqa: E402
    ERROR_COLORS, L6_FIGSIZE_CM, L6_LEGEND_KWARGS, L6_MARGINS_CM, apply_style, new_figure_margins_cm, save_pdf,
)
from runner.src.analysis import FIT_COLOR_CYCLE, RESULTS_DIR, format_pace_mmss  # noqa: E402
from runner.src.generator import true_pace  # noqa: E402
from runner.src.selection import FAMILY_STYLES, SelectionSetup, draw_sample, rngs_for  # noqa: E402


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    noise_sd: float = 0.2
    n_train: int = 50
    n_replications: int = 30             # fits drawn, and the report's main table
    n_replications_check: int = 500     # the same numbers over more training sets (report only)
    # One figure per model; default: the slide figures. Also e.g. "knn_7", "ols_log_distance".
    models: list = field(default_factory=lambda: ["knn_1", "knn_25", "ols_distance"])
    x0_values: list = field(default_factory=lambda: [5.0, 35.0])
    random_seed: int = 29102026          # the lecture date
    # Layers (all on: the complete figure; switch some off to build a slide up).
    show_fits: bool = True
    show_mean_fit: bool = True
    show_true_f: bool = True
    show_x0: bool = False
    show_bias_variance: bool = False      # bias bracket and spread bar at each x0 (with show_x0 only)
    minimal: bool = True                # no text at all; same layout; <name>_minimal.pdf
    # Pace axis (min/km): the Lecture 2 range, as in L7_three_datasets.py (autoscale
    # of the training points of runner_pace.csv: 3:51 to 5:44).
    y_limits: tuple = (3.8, 6.5)
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

STEM = "L7_bv_fits"
# The identity MSE = bias^2 + variance holds exactly up to round-off, whose size depends on the BLAS/LAPACK
# under numpy: the report gives PASS / FAIL against this tolerance, not the round-off itself.
IDENTITY_TOL = 1e-12
N_GRID = 800
X_LIMITS = (0.0, 43.0)
# Family styles of selection.FAMILY_STYLES, except OLS on distance: orange #F1A226, the
# Lecture 2 linear-fit colour (as in L7_three_datasets.py).
MODEL_STYLES = {**FAMILY_STYLES, "ols_distance": dict(color=FIT_COLOR_CYCLE[0], ls="-")}
FIT_KWARGS = dict(lw=0.7, alpha=0.1, zorder=2)
MEAN_LW = 2.6
TRUE_KWARGS = dict(color="black", ls=":", lw=1.6, zorder=5)          # as in L7_three_datasets.py
X0_LINE_KWARGS = dict(color="black", ls=(0, (4, 3)), lw=0.8, zorder=1)  # dashed: f is the dotted line
X0_DOT_KWARGS = dict(s=9, zorder=6, linewidths=0, alpha=0.6)
BAR_OFFSET_KM = 0.9                      # bias bracket left of x0, spread bar right of it
BIAS_KWARGS = dict(color=ERROR_COLORS["bias2"], lw=2.5, zorder=7, solid_capstyle="butt")
SPREAD_KWARGS = dict(color=ERROR_COLORS["variance"], lw=4.0, zorder=7, solid_capstyle="butt")
CAP_KM = 0.35
# The x0 marker lines pass behind the legend: an opaque white box, no edge.
LEGEND_KWARGS = {**L6_LEGEND_KWARGS, "fontsize": 12, "frameon": True, "framealpha": 1.0, "edgecolor": "none",
                 "facecolor": "white"}


def model_family(model: str) -> str:
    return "knn" if model.startswith("knn_") else model


def model_k(model: str) -> int:
    return int(model.split("_")[1])


def model_label(model: str) -> str:
    return {"ols_distance": "OLS, $d$", "ols_log_distance": r"OLS, $\log d$"}.get(
        model, f"$k$-NN, $k$ = {model_k(model) if model.startswith('knn_') else ''}")


# ----------------------------------------------------------------------
# Simulation
# ----------------------------------------------------------------------
def fit_predict(model: str, distance, pace, distance_eval) -> np.ndarray:
    """Predictions of one model fitted on (distance, pace), at distance_eval."""
    if model == "ols_distance":
        return ols_fit_predict(distance[:, None], pace, distance_eval[:, None])
    if model == "ols_log_distance":
        return ols_fit_predict(np.log(distance)[:, None], pace, np.log(distance_eval)[:, None])
    return knn_regress_all_k(distance, pace, distance_eval, [model_k(model)])[0]


def simulate(n_replications: int, distance_eval: np.ndarray, cfg: Config) -> dict:
    """{model: (R, n_eval) predictions at distance_eval}, training set r from rngs_for(seed, r)."""
    setup = SelectionSetup(noise_sd=cfg.noise_sd)
    out = {model: [] for model in cfg.models}
    for r in range(n_replications):
        distance, pace, _ = draw_sample(cfg.n_train, setup, rngs_for(cfg.random_seed, r)[0])
        for model in cfg.models:
            out[model].append(fit_predict(model, distance, pace, distance_eval))
    return {model: np.array(rows) for model, rows in out.items()}


def pointwise_table(predictions: dict, f_x0: np.ndarray, cfg: Config, n_replications: int) -> pd.DataFrame:
    """Mean prediction, bias, variance (ddof = 0) and MSE at each x0, per model (last len(x0) columns)."""
    rows = []
    n_x0 = len(cfg.x0_values)
    for model in cfg.models:
        at_x0 = predictions[model][:, -n_x0:]
        for j, x0 in enumerate(cfg.x0_values):
            mean_pred = at_x0[:, j].mean()
            rows.append(dict(replications=n_replications, model=model, x0_km=x0, f_x0=f_x0[j],
                             mean_prediction=mean_pred, bias=mean_pred - f_x0[j],
                             variance=at_x0[:, j].var(), mse=np.mean((at_x0[:, j] - f_x0[j]) ** 2)))
    table = pd.DataFrame(rows)
    table["bias2_plus_variance"] = table.bias ** 2 + table.variance
    return table


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def figure_name(model: str, cfg: Config) -> str:
    layers = [name for name, on in (("fits", cfg.show_fits), ("mean", cfg.show_mean_fit),
                                    ("true", cfg.show_true_f)) if on]
    if cfg.show_x0:
        layers.append("x0" if cfg.show_bias_variance else "x0marks")
    return "-".join([STEM, model.replace("_", "")] + layers)


def plot_model(model: str, grid: np.ndarray, predictions: np.ndarray, f_grid: np.ndarray, f_x0: np.ndarray,
               cfg: Config) -> list:
    n_x0 = len(cfg.x0_values)
    curves, at_x0 = predictions[:, :-n_x0], predictions[:, -n_x0:]
    style = MODEL_STYLES[model_family(model)]
    is_knn = model.startswith("knn_")
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    handles, labels = [], []
    draw = dict(drawstyle="steps-mid") if is_knn else {}
    if cfg.show_fits:
        for curve in curves:
            ax.plot(grid, curve, color=style["color"], ls=style["ls"], **draw, **FIT_KWARGS)
        handles.append(Line2D([], [], color=style["color"], ls=style["ls"], lw=1.0))
        labels.append(f"{model_label(model)}, {cfg.n_replications} fits")
    if cfg.show_mean_fit:
        ax.plot(grid, curves.mean(axis=0), color=style["color"], ls=style["ls"], lw=MEAN_LW, zorder=4, **draw)
        handles.append(Line2D([], [], color=style["color"], ls=style["ls"], lw=MEAN_LW))
        labels.append("mean fit" if cfg.show_fits else f"{model_label(model)}, mean fit")
    if cfg.show_true_f:
        ax.plot(grid, f_grid, **TRUE_KWARGS)
        handles.append(Line2D([], [], **TRUE_KWARGS))
        labels.append("true $f$")
    if cfg.show_x0:
        for j, x0 in enumerate(cfg.x0_values):
            mean_pred, sd = at_x0[:, j].mean(), at_x0[:, j].std()
            ax.axvline(x0, **X0_LINE_KWARGS)
            ax.scatter(np.full(len(at_x0), x0), at_x0[:, j], color=style["color"], **X0_DOT_KWARGS)
            ax.scatter([x0], [mean_pred], s=40, color=style["color"], edgecolors="black", linewidths=0.8, zorder=8)
            ax.scatter([x0], [f_x0[j]], s=22, color="black", zorder=8)
            if not cfg.show_bias_variance:
                continue
            # Bias: bracket from f(x0) to the mean prediction, left of x0.
            xb = x0 - BAR_OFFSET_KM
            ax.plot([xb, xb], [f_x0[j], mean_pred], **BIAS_KWARGS)
            for y in (f_x0[j], mean_pred):
                ax.plot([xb - CAP_KM, xb + CAP_KM], [y, y], **{**BIAS_KWARGS, "lw": 1.5})
            # Spread: bar of +- one sd around the mean prediction, right of x0.
            xs = x0 + BAR_OFFSET_KM
            ax.plot([xs, xs], [mean_pred - sd, mean_pred + sd], **SPREAD_KWARGS)
        if cfg.show_bias_variance:
            handles += [Line2D([], [], **BIAS_KWARGS), Line2D([], [], **SPREAD_KWARGS)]
            labels += ["bias", r"spread ($\pm$1 sd)"]
    ax.set_xlim(X_LIMITS)
    ax.set_ylim(cfg.y_limits)
    ax.yaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
    ax.set_xlabel("distance (km)")
    ax.set_ylabel("pace (min/km)")
    # Lower right: fast paces at long distances do not occur.
    ax.legend(handles, labels, loc="lower right", ncol=1, **LEGEND_KWARGS)
    return save_pdf(fig, cfg.out_dir, figure_name(model, cfg), minimal=cfg.minimal)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def table_lines(table: pd.DataFrame) -> list:
    lines = [f"  {'model':<18}{'x0 (km)':>8}{'f(x0)':>9}{'mean pred':>11}{'bias':>9}{'bias^2':>9}"
             f"{'variance':>10}{'MSE at x0':>11}{'MSE = b^2 + v':>15}"]
    for row in table.itertuples():
        lines.append(f"  {row.model:<18}{row.x0_km:>8g}{row.f_x0:>9.4f}{row.mean_prediction:>11.4f}"
                     f"{row.bias:>9.4f}{row.bias ** 2:>9.5f}{row.variance:>10.5f}{row.mse:>11.5f}"
                     f"{'PASS' if abs(row.mse - row.bias2_plus_variance) < IDENTITY_TOL else 'FAIL':>15}")
    return lines


def sparse_note(table: pd.DataFrame, cfg: Config) -> list:
    """Is the k-NN bias and variance larger at the sparse x0 than at the dense one? From the R_check table."""
    if len(cfg.x0_values) < 2:
        return []
    dense, sparse = cfg.x0_values[0], cfg.x0_values[-1]
    lines = [f"  k-NN, x0 = {sparse:g} km (sparse) vs. {dense:g} km (dense), over R = {cfg.n_replications_check}:"]
    for model in [m for m in cfg.models if m.startswith("knn_")]:
        a = table[(table.model == model) & (table.x0_km == dense)].iloc[0]
        b = table[(table.model == model) & (table.x0_km == sparse)].iloc[0]
        lines.append(f"    {model:<8}: |bias| {abs(a.bias):.4f} -> {abs(b.bias):.4f} "
                     f"({'larger' if abs(b.bias) > abs(a.bias) else 'NOT larger'}), variance {a.variance:.5f} -> "
                     f"{b.variance:.5f} ({'larger' if b.variance > a.variance else 'NOT larger'})")
    return lines


def format_report(shown: pd.DataFrame, check: pd.DataFrame, cfg: Config, canvas_warnings: list) -> list:
    worst = max(abs(shown.mse - shown.bias2_plus_variance).max(), abs(check.mse - check.bias2_plus_variance).max())
    runner_cfg = SelectionSetup(noise_sd=cfg.noise_sd).runner_config()

    def density(in_dense: bool) -> float:
        """Expected runners per km of distance: n times the density of the mixture of uniforms."""
        spread = runner_cfg.dense_weight / (runner_cfg.dense_max_km - runner_cfg.dense_min_km)
        full = (1 - runner_cfg.dense_weight) / (runner_cfg.dist_max_km - runner_cfg.dist_min_km)
        return cfg.n_train * (full + (spread if in_dense else 0.0))

    def slope(x0: float) -> float:
        """Slope of f at x0 (central difference of the generator's true_pace, min/km per km)."""
        return float((true_pace(x0 + 1e-4, runner_cfg) - true_pace(x0 - 1e-4, runner_cfg)) / 2e-4)
    lines = [
        "=== L7 bias and variance on fitted curves (L7 slides 19-21) ===",
        f"  data           : distance-only runner model, pace = 4 d^0.1 + N(0, {cfg.noise_sd:g}^2) min/km, "
        "generated in memory (runner/src/selection.py); nothing written to runner/data/",
        f"  training sets  : n_train = {cfg.n_train}; set r from default_rng([{cfg.random_seed}, r, 0]); "
        f"R = {cfg.n_replications} drawn (main table), R_check = {cfg.n_replications_check} (same seeds, "
        "the first R are the drawn ones)",
        "  models         : " + ", ".join(cfg.models) + " (k-NN on distance, uniform weights)",
        "  x0             : " + ", ".join(f"{x:g} km" for x in cfg.x0_values),
        "  bias, variance : over the training sets at x0, ddof = 0: bias = mean f_hat(x0) - f(x0), "
        "variance = var f_hat(x0); MSE at x0 = mean (f_hat(x0) - f(x0))^2 (the noise sigma^2 not included)",
        f"  random_seed    : {cfg.random_seed}",
        f"  figure         : PDF, {L6_FIGSIZE_CM[0]:g} x {L6_FIGSIZE_CM[1]:g} cm canvas, fixed margins "
        f"{L6_MARGINS_CM}; pace axis {cfg.y_limits[0]:g}-{cfg.y_limits[1]:g} min/km; spread bar = +- one sd "
        "(ddof = 0) of the drawn fits at x0",
        "",
        f"--- R = {cfg.n_replications} training sets (the fits drawn) ---",
        *table_lines(shown),
        "",
        f"--- R_check = {cfg.n_replications_check} training sets ---",
        *table_lines(check),
        "",
        f"  check: MSE at x0 = bias^2 + variance in every row (|difference| < {IDENTITY_TOL:g}): "
        f"{'PASS' if worst < IDENTITY_TOL else f'FAIL, max |difference| {worst:.1e}'}",
        "",
        "--- note for the slide discussion ---",
        f"  In the sparse region (beyond {runner_cfg.dense_max_km:g} km: on average "
        f"{density(False):.1f} runners per km at n_train = {cfg.n_train}, against {density(True):.1f} per km "
        f"between {runner_cfg.dense_min_km:g} and {runner_cfg.dense_max_km:g} km) the k nearest neighbours of x0 "
        "lie farther away, so the k-NN fit averages f over a wider window. What that does depends on k:",
        *sparse_note(check, cfg),
        "  Reading of the default settings (k = "
        + ", ".join(str(model_k(m)) for m in cfg.models if m.startswith("knn_"))
        + ", x0 = 5 and 35 km; recheck the lines above if they change). Large k (25): the window at 35 km reaches far back towards the dense region, where f is much lower, "
        "so the bias is large; the window's extent also changes from one training set to another, so the "
        "variance grows too.",
        "  Small k (1, 7): the bias is larger at 35 km but tiny at both points, and the variance is NOT larger: "
        "it stays close to sigma^2/k at both, because f is much flatter at 35 km (slope "
        + ", ".join(f"{slope(x):.3f} min/km per km at {x:g} km" for x in cfg.x0_values)
        + "), which offsets the wider window. So 'bias and variance are larger where the data are sparse' "
        "holds for the bias, and for the variance only when k is large.",
        "",
        "  figure warnings: " + ("; ".join(canvas_warnings) if canvas_warnings else "none"),
    ]
    return lines


def main(cfg: Config = CONFIG) -> None:
    apply_style()
    runner_cfg = SelectionSetup(noise_sd=cfg.noise_sd).runner_config()
    grid = np.linspace(runner_cfg.dist_min_km, runner_cfg.dist_max_km, N_GRID)
    x0 = np.asarray(cfg.x0_values, dtype=float)
    distance_eval = np.concatenate([grid, x0])           # the x0 columns last
    f_grid, f_x0 = true_pace(grid, runner_cfg), true_pace(x0, runner_cfg)
    shown_predictions = simulate(cfg.n_replications, distance_eval, cfg)
    check_predictions = simulate(cfg.n_replications_check, x0, cfg)
    shown = pointwise_table(shown_predictions, f_x0, cfg, cfg.n_replications)
    check = pointwise_table(check_predictions, f_x0, cfg, cfg.n_replications_check)
    canvas_warnings = []
    for model in cfg.models:
        canvas_warnings += plot_model(model, grid, shown_predictions[model], f_grid, f_x0, cfg)
    pd.concat([shown, check]).to_csv(cfg.out_dir / f"{STEM}.csv", index=False, float_format="%.6g")
    print(f"Saved table to {cfg.out_dir / STEM}.csv")
    log = Report()
    log("\n".join(format_report(shown, check, cfg, canvas_warnings)))
    log.write(cfg.out_dir / f"{STEM}.txt")
    plt.show()


if __name__ == "__main__":
    main()
