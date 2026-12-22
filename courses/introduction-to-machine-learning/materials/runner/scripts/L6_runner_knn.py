"""
Lecture 6, slide 32 (and Lecture 7, slide 6): k-nearest-neighbour
regression on the Lecture 2 runner data, drawn so that the figures overlay
the Lecture 2 ones exactly.

Slide figure (the default FIGURE_SET makes it; results/, PDF, with a report):
    L6_runner_knn-k1-5.pdf   k-NN step fits for k = 1 and k = 5
The figure is 16 x 10 cm, as on the slides (figsize_cm); None gives
12 x 8 cm, the size of the other runner figures, same content.

Data: data/runner_pace.csv (12 training + 88 test runners, pace in min/km
against race distance; read only, never written), via
runner/src/analysis.py load_data().

Model: k-NN regression on distance (common/fitting.py knn_regress():
Euclidean, uniform weights), the prediction at a distance d being the mean
pace of the k training runners closest in distance,
    f_hat(d) = (1/k) sum_{i in N_k(d)} y_i,
a step function of d. With one feature, standardising would not change
the neighbours, so distance is used as it is. k takes the FIXED values of
each FIGURE_SET entry (default 1 and 5): k is NOT tuned (choosing k is
Lecture 7). Optional, as in Lecture 2: the least-squares line
(show_linear), the test runners (show_test) and the true curve
(show_true_curve, the oracle's view: the true f, unknown in practice).

Layout: exactly that of the Lecture 2 figures of L2_runner_fits.py, so
that the two overlay on the slides: the 12 x 8 cm figure of
Config.figsize_cm (16 x 10 cm; None: runner/src/analysis.py new_figure(),
12 x 8 cm), the training points drawn first with
the same style (analysis.TRAIN_SCATTER_KWARGS) and the axis limits frozen
from them, pace ticks as M:SS, tight_layout(), no axis labels, no title,
no legend (the report carries the details, as in Lecture 2). This is the
one L6 figure without fixed margins in cm: it follows the Lecture 2
layout instead. Colours: the Lecture 2 cycle analysis.FIT_COLOR_CYCLE, the
least-squares line first (orange), then one colour per k (blue, brown, sky
blue), so the line has the colour it had in Lecture 2.

Output (results/): L6_runner_knn-k<k1>-<k2>...[_test][_linear][_true].pdf
and .txt with the same basename (k values, train and test MSE, RMSE and
R^2 for each k and for the line; k is not tuned). No randomness (k-NN and
least squares are deterministic; ties in distance do not occur in these
data).

Notation: d (distance, in km) and pace y as in Lecture 2 and 3 (the target
symbol is not fixed in docs/notations.md: code says pace_min_per_km);
k = number of neighbours.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.fitting import knn_regress, ols_fit, ols_predict  # noqa: E402
from common.data_io import Report  # noqa: E402
from common.plot_style import apply_style, save_pdf, tight_layout  # noqa: E402
from runner.src.analysis import (  # noqa: E402
    DATA_DIR, FIGSIZE_CM, FIT_COLOR_CYCLE, RESULTS_DIR, TEST_SCATTER_KWARGS, TRAIN_SCATTER_KWARGS, TRUE_CURVE_KWARGS,
    TRUE_Y_COL, Y_COL, format_pace_mmss, load_data, new_figure, regression_metrics,
)

X_COL = "distance_km"


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    knn_k: list = field(default_factory=lambda: [1, 3, 5])   # fixed k values, NOT tuned
    show_test: bool = False
    # Canvas (width, height) in cm: (16, 10), the slide figure; None: runner/src/analysis.py
    # FIGSIZE_CM, 12 x 8 cm.
    figsize_cm: tuple = (16, 10)
    show_linear: bool = False
    show_true_curve: bool = False          # the oracle's view: the true f, unknown in practice
    n_grid: int = 2000                     # distances at which the step fits are drawn
    data_path: Path = DATA_DIR / "runner_pace.csv"
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry, each overriding CONFIG; the comment gives the basename.
# Default: the slide figure.
FIGURE_SET = [
    dict(knn_k=[1, 5]),                                # L6_runner_knn-k1-5: L6 s32, L7 s6
    # Not on the slides:
    #dict(knn_k=[1]),                                   # L6_runner_knn-k1
    #dict(knn_k=[5]),                                   # L6_runner_knn-k5
    #dict(knn_k=[1, 3, 5]),                             # L6_runner_knn-k1-3-5
    #dict(knn_k=[1, 5], show_test=True),                # L6_runner_knn-k1-5_test
    #dict(knn_k=[5], show_linear=True),                 # L6_runner_knn-k5_linear
]

KNN_LW = 2.0


def build_basename(cfg: Config) -> str:
    parts = ["L6_runner_knn-k" + "-".join(str(k) for k in cfg.knn_k)]
    if cfg.show_test:
        parts.append("test")
    if cfg.show_linear:
        parts.append("linear")
    if cfg.show_true_curve:
        parts.append("true")
    return "_".join(parts)


def make_plot(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config) -> list:
    """One figure in the Lecture 2 layout; returns the fit reports (dicts)."""
    if len(cfg.knn_k) > len(FIT_COLOR_CYCLE) - 1:
        raise ValueError(f"at most {len(FIT_COLOR_CYCLE) - 1} values of k per figure.")
    x_train, y_train = train_df[X_COL].to_numpy(), train_df[Y_COL].to_numpy()
    x_test, y_test = test_df[X_COL].to_numpy(), test_df[Y_COL].to_numpy()

    fig, ax = new_figure(cfg.figsize_cm)
    # As in L2_runner_fits.make_plot(): training points first, limits frozen from them.
    ax.scatter(x_train, y_train, **TRAIN_SCATTER_KWARGS)
    data_xlim, data_ylim = ax.get_xlim(), ax.get_ylim()
    if cfg.show_true_curve:
        all_df = pd.concat([train_df, test_df]).sort_values(X_COL)
        ax.plot(all_df[X_COL], all_df[TRUE_Y_COL], **TRUE_CURVE_KWARGS)
    if cfg.show_test:
        ax.scatter(x_test, y_test, **TEST_SCATTER_KWARGS)

    x_all = np.concatenate([x_train, x_test])
    x_grid = np.linspace(x_all.min(), x_all.max(), cfg.n_grid)
    fits = []
    if cfg.show_linear:
        beta = ols_fit(x_train[:, None], y_train)
        ax.plot(x_grid, ols_predict(beta, x_grid[:, None]), color=FIT_COLOR_CYCLE[0], lw=2, zorder=4)
        fits.append(dict(label="least-squares line", train=regression_metrics(y_train, ols_predict(beta, x_train[:, None])),
                         test=regression_metrics(y_test, ols_predict(beta, x_test[:, None]))))
    for i, k in enumerate(cfg.knn_k):
        ax.plot(x_grid, knn_regress(x_train, y_train, x_grid, k), color=FIT_COLOR_CYCLE[i + 1], lw=KNN_LW, zorder=4)
        fits.append(dict(label=f"k-NN, k = {k}", train=regression_metrics(y_train, knn_regress(x_train, y_train, x_train, k)),
                         test=regression_metrics(y_test, knn_regress(x_train, y_train, x_test, k))))

    ax.yaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
    ax.set_xlim(data_xlim)
    ax.set_ylim(data_ylim)
    tight_layout(fig)
    save_pdf(fig, cfg.out_dir, build_basename(cfg))
    return fits


def format_report(cfg: Config, fits: list, n_train: int, n_test: int) -> str:
    lines = [f"=== {build_basename(cfg)} ===",
             f"  data           : {cfg.data_path.name} ({n_train} train, {n_test} test), pace (min/km) vs. distance (km)",
             "  model          : k-NN regression on distance (Euclidean, uniform weights); distance not "
             "standardised (one feature: the neighbours would not change)",
             "  k              : " + ", ".join(map(str, cfg.knn_k)) + ", fixed values, NOT tuned (choosing k is Lecture 7)",
             "  drawn          : training points" + (", test points" if cfg.show_test else "")
             + (", true curve" if cfg.show_true_curve else "") + (", least-squares line" if cfg.show_linear else "")
             + ", " + ", ".join(f"k-NN k = {k}" for k in cfg.knn_k),
             "  layout         : the Lecture 2 figure of L2_runner_fits.py "
             f"({' x '.join(f'{v:g}' for v in (cfg.figsize_cm or FIGSIZE_CM))} cm, tight_layout, limits from "
             "the training points), no labels"]
    for fit in fits:
        tr, te = fit["train"], fit["test"]
        lines.append(f"  {fit['label']:<19}: train MSE {tr['mse']:.4f} (RMSE {tr['rmse']:.4f}, R^2 {tr['r2']:.4f}); "
                     f"test MSE {te['mse']:.4f} (RMSE {te['rmse']:.4f}, R^2 {te['r2']:.4f})")
    if 1 in cfg.knn_k:
        lines.append("  note           : with k = 1 each training runner is its own nearest neighbour, so the "
                     "training MSE is 0")
    return "\n".join(lines)


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    train_df, test_df = load_data(cfg.data_path)
    for overrides in figure_set:
        c = replace(cfg, **overrides)
        fits = make_plot(train_df, test_df, c)
        log = Report()
        log(format_report(c, fits, len(train_df), len(test_df)))
        log.write(c.out_dir / f"{build_basename(c)}.txt")
    plt.show()


if __name__ == "__main__":
    main()
