"""
Lecture 7, slides 10-15 (and Lecture 8, slides 4-5): the fitted function
f_hat_D is random, because the training data D are.

Slide figures (the default figure_set makes exactly these; minimal;
results/, PDF, with the report and table L7_three_datasets.{txt,csv}):
    L7_three_datasets_D_minimal.pdf        L7 slides 10-12, L8 slide 4
    L7_three_datasets_Dprime_minimal.pdf   L7 slides 12-15, L8 slides 4-5
    L7_three_datasets_Dsecond_minimal.pdf  L7 slide 12, L8 slide 4
The three-panel figure L7_three_datasets[_minimal].pdf ("three" in
figure_set) is on no slide.

Three datasets of the same size n drawn from the same model, each with its
own least-squares line on distance: another D gives another f_hat_D. A
preview only: no mean fit, no spread, no bias or variance (those are in
L7_bias_variance_fits.py). Optionally, one new pair (X_star, Y_star),
independent of the three datasets, in one panel: the same new point is
predicted differently by each f_hat_D (numbers in the report).

Data: the distance-only runner model (runner/src/selection.py: pace =
f(d) + eps, f(d) = 4 d^0.1, eps ~ N(0, sigma^2), sigma = 0.2 min/km),
n = Config.n_points = 12 rows per dataset, as in the Lecture 2-6 runner
example.
    D    the training split of data/runner_pace.csv (preset runner_pace,
         seed 24092026), the dataset of every runner regression example
         of Lectures 2-6; read only. The script stops if it does not have
         n_points rows (no subsampling).
    D'   generated in memory, np.random.default_rng([random_seed, 1]);
    D''  generated in memory, np.random.default_rng([random_seed, 2]);
         both with selection.draw_sample() (the generator's distance, then
         noise draws; the same generator settings as the preset).
    (X_star, Y_star)  one row of the same model,
         np.random.default_rng([random_seed, NEW_POINT_INDEX]).
Nothing is written to runner/data/. The r of D' and D'' are fixed in the
config (dataset_indices); they were not searched. The report checks that
the three lines differ visibly and, if they do not, lists the slopes for
the next candidate r so that the choice is made openly.

Method: least squares of pace on distance, f_hat_D(d) = b0 + b1 d
(common/fitting.py ols_fit and ols_predict).

Figures (results/; PDF, fixed margins in cm, the L6 layout of
common.plot_style), chosen by Config.figure_set: "three",
L7_three_datasets.pdf, three panels side by side (D, D', D''), each with
the plot area of the single-panel figures (9.5 x 6 cm) and the same axes;
"D", "Dprime", "Dsecond", L7_three_datasets_{D, Dprime, Dsecond}.pdf, one
12 x 8 cm panel each, for slide builds. Axis limits as in the Lecture 2 runner
scatter (L2_runner_fits.py): matplotlib's autoscale of the training
points of D, frozen, the same for every panel (or explicit limits,
Config.axis_limits); points outside them are listed in the report.
f is drawn for d > 0 within the generator's distance range. Data points
black (the Lecture 2 style), the true f dotted black, the line orange
(#F1A226, the colour of the linear fit in Lecture 2,
analysis.FIT_COLOR_CYCLE[0]), the new pair dark teal (#298C8C, the colour
of y_star on the Lecture 3 slides). Layers: show_truth, show_fit,
show_new_point (in the panel new_point_panel), show_titles (D, D', D''
in the upper left of each panel); minimal = True writes the same figures
without any text (<name>_minimal.pdf, same canvas).

Report (results/L7_three_datasets.txt) and table (.csv): settings, seeds
and the source file of D; per dataset the intercept, the slope (min/km
per km and s/km^2) and the training MSE; the new pair and its squared
error under each line; the oracle error sigma^2 + mean (f_hat_D - f)^2 of
each line on a uniform grid over the distance range (the oracle's view:
it uses the true f, which is unknown in practice);
checks.

Notation: D (calligraphic) a training set, D' and D'' two more; f_hat_D
the least-squares line fitted on D; (X_star, Y_star) a new pair, star as
subscript; f the regression function (no asterisk, unlike Lecture 3); d
the distance. Code: distance_km, pace_min_per_km, n_points.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report, file_sha256  # noqa: E402
from common.fitting import ols_fit, ols_predict  # noqa: E402
from common.plot_style import (  # noqa: E402
    L6_FIGSIZE_CM, L6_MARGINS_CM, apply_style, figsize_cm, hide_top_right_spines,
    new_figure_margins_cm, save_pdf,
)
from runner.src.analysis import (  # noqa: E402
    DATA_DIR, FIT_COLOR_CYCLE, RESULTS_DIR, TRAIN_SCATTER_KWARGS, Y_COL, format_pace_mmss, load_data,
)
from runner.src.generator import PRESETS, true_pace  # noqa: E402
from runner.src.selection import SelectionSetup, draw_sample  # noqa: E402


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    noise_sd: float = 0.2                    # sigma, min/km (the preset of D has the same)
    n_points: int = 12                       # rows per dataset, as in Lectures 2-6
    data_path: Path = DATA_DIR / "runner_pace.csv"   # D = its training split (read only)
    dataset_indices: tuple = (1, 2)          # r of D' and D'': default_rng([random_seed, r])
    random_seed: int = 29102026              # the lecture date, as in the other L7 scripts
    # Figures made: "three" (three panels in one figure) and/or the single
    # panels "D", "Dprime", "Dsecond". Default: the slide figures.
    figure_set: list = field(default_factory=lambda: ["D", "Dprime", "Dsecond"])
    new_point_panel: str = "D"               # "D", "Dprime" or "Dsecond"
    # Axis limits: None = as in the Lecture 2 scatter (autoscale of D, frozen);
    # or explicit ((d_min, d_max), (pace_min, pace_max)) in km and min/km.
    axis_limits: tuple = None
    # Layers
    show_truth: bool = True                  # dotted true f
    show_fit: bool = True                    # least-squares line
    show_new_point: bool = False             # (X_star, Y_star), in new_point_panel only
    show_titles: bool = False                 # D, D', D'' in each panel
    minimal: bool = True                    # no text at all; same canvas; <name>_minimal.pdf
    # Checks
    min_visible_gap: float = 0.10            # min/km: largest gap between two lines must exceed this
    n_next_candidates: int = 8               # next r listed if the lines are too close
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

STEM = "L7_three_datasets"
PANELS = ("D", "Dprime", "Dsecond")
PANEL_TITLES = {"D": r"$\mathcal{D}$", "Dprime": r"$\mathcal{D}'$", "Dsecond": r"$\mathcal{D}''$"}
NEW_POINT_INDEX = 888_888                    # default_rng([random_seed, NEW_POINT_INDEX]) for (X_star, Y_star)
N_GRID = 800
AXIS_LABELS = {"distance": "distance covered (km)", "pace": "pace (min/km)"}
# Three-panel figure: each panel has the plot area of the single-panel
# canvas (L6 layout), PANEL_GAP_CM apart; tick numbers on the left panel only.
PANEL_GAP_CM = 0.5
FIT_KWARGS = dict(color=FIT_COLOR_CYCLE[0], lw=2.2, zorder=4)     # the Lecture 2 linear fit, #F1A226
TRUE_KWARGS = dict(color="black", ls=":", lw=1.6, zorder=3)
NEW_POINT_COLOR = "#298C8C"                  # y_star on the Lecture 3 slides (sampled from slide 12)
NEW_POINT_KWARGS = dict(color=NEW_POINT_COLOR, s=90, edgecolor="white", linewidth=1.8, zorder=11)
TITLE_KWARGS = dict(x=0.03, y=0.95, ha="left", va="top", fontsize=16)


# ----------------------------------------------------------------------
# Data and fits
# ----------------------------------------------------------------------
def load_dataset_d(cfg: Config) -> tuple:
    """(distance, pace) of D, the training split of cfg.data_path; stops if it has not n_points rows."""
    train_df, _ = load_data(cfg.data_path)
    if len(train_df) != cfg.n_points:
        raise SystemExit(f"STOP: the training split of {cfg.data_path.name} has {len(train_df)} rows, "
                         f"not n_points = {cfg.n_points}. Not subsampling; check the data or the config.")
    return train_df["distance_km"].to_numpy(), train_df[Y_COL].to_numpy()


def draw_generated(r: int, cfg: Config) -> tuple:
    """(distance, pace) of n_points rows from default_rng([random_seed, r])."""
    distance, pace, _ = draw_sample(cfg.n_points, SelectionSetup(noise_sd=cfg.noise_sd),
                                    np.random.default_rng([cfg.random_seed, r]))
    return distance, pace


def draw_new_point(cfg: Config) -> tuple:
    """(X_star, Y_star, f(X_star)): one row from default_rng([random_seed, NEW_POINT_INDEX])."""
    distance, pace, true = draw_sample(1, SelectionSetup(noise_sd=cfg.noise_sd),
                                       np.random.default_rng([cfg.random_seed, NEW_POINT_INDEX]))
    return float(distance[0]), float(pace[0]), float(true[0])


def slope_of(r: int, cfg: Config) -> tuple:
    """(intercept, slope) of the line fitted on the dataset of index r (for the candidate list)."""
    distance, pace = draw_generated(r, cfg)
    return tuple(ols_fit(distance[:, None], pace))


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def l2_limits(distance: np.ndarray, pace: np.ndarray) -> tuple:
    """(xlim, ylim) as in L2_runner_fits.make_plot(): autoscale of the training scatter, frozen."""
    fig, ax = plt.subplots()
    ax.scatter(distance, pace, **TRAIN_SCATTER_KWARGS)
    limits = ax.get_xlim(), ax.get_ylim()
    plt.close(fig)
    return limits


def draw_panel(ax, panel: str, data: dict, beta: dict, curves: tuple, new_point: tuple, limits: tuple, cfg: Config, tick_numbers_y: bool = True, xlabel: bool = True,
               ylabel: bool = True) -> None:
    """One panel; curves = (grid of the lines, grid of f, f on it)."""
    distance, pace = data[panel]
    grid, grid_f, f_grid = curves
    xlim, ylim = limits
    ax.scatter(distance, pace, **TRAIN_SCATTER_KWARGS)
    if cfg.show_truth:
        ax.plot(grid_f, f_grid, **TRUE_KWARGS)
    if cfg.show_fit:
        ax.plot(grid, ols_predict(beta[panel], grid[:, None]), **FIT_KWARGS)
    if cfg.show_new_point and panel == cfg.new_point_panel:
        ax.scatter([new_point[0]], [new_point[1]], **NEW_POINT_KWARGS)
    if cfg.show_titles:
        ax.text(s=PANEL_TITLES[panel], transform=ax.transAxes, **TITLE_KWARGS)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.yaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
    if not tick_numbers_y:
        ax.tick_params(axis="y", labelleft=False)
    if xlabel:
        ax.set_xlabel(AXIS_LABELS["distance"])
    if ylabel:
        ax.set_ylabel(AXIS_LABELS["pace"])


def plot_three_panels(data, beta, curves, new_point, limits, cfg: Config) -> list:
    """Three panels in one figure, each with the plot area of the single-panel figure; shared axes."""
    margins = L6_MARGINS_CM
    plot_w = L6_FIGSIZE_CM[0] - margins["left"] - margins["right"]
    plot_h = L6_FIGSIZE_CM[1] - margins["bottom"] - margins["top"]
    width = margins["left"] + 3 * plot_w + 2 * PANEL_GAP_CM + margins["right"]
    height = L6_FIGSIZE_CM[1]
    fig = plt.figure(figsize=figsize_cm(width, height))
    for j, panel in enumerate(PANELS):
        left = margins["left"] + j * (plot_w + PANEL_GAP_CM)
        ax = fig.add_axes((left / width, margins["bottom"] / height, plot_w / width, plot_h / height))
        hide_top_right_spines(ax)
        # Shared axes: y tick numbers and label on the left panel, x label under the middle one.
        draw_panel(ax, panel, data, beta, curves, new_point, limits, cfg, tick_numbers_y=(j == 0),
                   xlabel=(j == 1), ylabel=(j == 0))
    return save_pdf(fig, cfg.out_dir, STEM, minimal=cfg.minimal)


def plot_single_panel(panel, data, beta, curves, new_point, limits, cfg: Config) -> list:
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    draw_panel(ax, panel, data, beta, curves, new_point, limits, cfg)
    return save_pdf(fig, cfg.out_dir, f"{STEM}_{panel}", minimal=cfg.minimal)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def build_table(data, beta, new_point, grid, f_grid, sources, cfg: Config) -> pd.DataFrame:
    x_star, y_star, f_x_star = new_point
    rows = []
    for panel in PANELS:
        distance, pace = data[panel]
        b0, b1 = beta[panel]
        prediction = float(ols_predict(beta[panel], np.array([[x_star]]))[0])
        rows.append(dict(
            dataset=panel, source=sources[panel], n_points=len(distance), intercept_min_per_km=b0,
            slope_min_per_km_per_km=b1, slope_s_per_km2=60.0 * b1,
            train_mse=float(np.mean((pace - ols_predict(beta[panel], distance[:, None])) ** 2)),
            x_star_km=x_star, y_star_min_per_km=y_star, f_hat_at_x_star=prediction,
            squared_error_new_pair=(y_star - prediction) ** 2,
            oracle_error_grid=cfg.noise_sd ** 2 + float(np.mean((ols_predict(beta[panel], grid[:, None]) - f_grid) ** 2)),
        ))
    return pd.DataFrame(rows)


def run_checks(data, beta, new_point, grid, limits, cfg: Config) -> tuple:
    """
    (check lines, smallest pairwise largest gap, points outside the axis
    limits). The gaps between lines are measured on grid, the plotted
    distance range (what the slide shows).
    """
    lines = []
    sizes = {panel: len(data[panel][0]) for panel in PANELS}
    ok = all(n == cfg.n_points for n in sizes.values())
    lines.append(f"  [{'PASS' if ok else 'FAIL'}] every dataset has n_points = {cfg.n_points} rows: "
                 + ", ".join(f"{p} {n}" for p, n in sizes.items()))
    gaps = {}
    for a, b in combinations(PANELS, 2):
        diff = np.abs(ols_predict(beta[a], grid[:, None]) - ols_predict(beta[b], grid[:, None]))
        gaps[(a, b)] = (float(diff.max()), float(grid[np.argmax(diff)]))
    (a, b), (largest, where) = max(gaps.items(), key=lambda item: item[1][0])
    smallest_pair = min(gaps.values())[0]
    ok = smallest_pair > cfg.min_visible_gap
    lines.append(f"  [{'PASS' if ok else 'CHECK'}] the lines differ: largest gap on the grid {largest:.3f} min/km "
                 f"({60 * largest:.0f} s/km, {a} vs {b}, at {where:.1f} km, over the plotted range); every pair's largest gap exceeds "
                 f"{cfg.min_visible_gap:g} min/km: " + ", ".join(f"{p}-{q} {g:.3f}" for (p, q), (g, _) in gaps.items()))
    x_star, y_star, _ = new_point
    matches = [p for p in PANELS if np.any(np.isclose(data[p][0], x_star) & np.isclose(data[p][1], y_star))]
    nearest = min(float(np.min(np.abs(data[p][0] - x_star))) for p in PANELS)
    lines.append(f"  [{'PASS' if not matches else 'FAIL'}] the new pair is not a row of any dataset "
                 f"(nearest distance in any dataset: {nearest:.3f} km away)")
    (x0, x1), (y0, y1) = limits
    outside = [f"{p} ({d:.1f} km, {y:.2f})" for p in PANELS for d, y in zip(*data[p])
               if not (x0 <= d <= x1 and y0 <= y <= y1)]
    if not (x0 <= x_star <= x1 and y0 <= y_star <= y1):
        outside.append(f"new pair ({x_star:.1f} km, {y_star:.2f})")
    all_d = np.concatenate([data[p][0] for p in PANELS] + [[x_star]])
    all_y = np.concatenate([data[p][1] for p in PANELS] + [[y_star]])
    lines.append(f"  [{'PASS' if not outside else 'CHECK'}] every point inside the axis limits"
                 + ("" if not outside else ": outside (not drawn): " + "; ".join(outside)
                    + f". All points span distance {all_d.min():.1f}-{all_d.max():.1f} km, pace "
                    f"{all_y.min():.2f}-{all_y.max():.2f} min/km (Config.axis_limits sets other limits)"))
    return lines, smallest_pair, outside


def format_report(table, check_lines, smallest_gap, limits, sources, new_point, cfg, canvas_warnings) -> list:
    x_star, y_star, f_x_star = new_point
    (x0, x1), (y0, y1) = limits
    setup = SelectionSetup(noise_sd=cfg.noise_sd)
    lines = [
        "=== L7 three datasets, three least-squares lines (L7 slides 10-15) ===",
        f"  model          : pace = 4 d^0.1 + N(0, {cfg.noise_sd:g}^2) min/km, distance from the generator's "
        f"mixture over {setup.runner_config().dist_min_km:g}-{setup.runner_config().dist_max_km:g} km",
        f"  n_points       : {cfg.n_points} per dataset",
        f"  D              : {sources['D']}",
        f"  D'             : {sources['Dprime']}",
        f"  D''            : {sources['Dsecond']}",
        f"  (X_star, Y_star): default_rng([{cfg.random_seed}, {NEW_POINT_INDEX}]), one row of the same model; "
        f"drawn in panel {cfg.new_point_panel}",
        f"  random_seed    : {cfg.random_seed}; nothing written to runner/data/",
        "  fit            : least squares of pace on distance, f_hat_D(d) = b0 + b1 d (common/fitting.py ols_fit)",
        ("  axes           : " + ("as in the L2 runner scatter (autoscale of D, frozen)" if cfg.axis_limits is None
                            else "Config.axis_limits") + f": distance {x0:.2f}-{x1:.2f} km, "
        f"pace {y0:.3f}-{y1:.3f} min/km, the same in every panel; f drawn for d > 0 within the generator's range"),
        f"  figures        : PDF; single panels {L6_FIGSIZE_CM[0]:g} x {L6_FIGSIZE_CM[1]:g} cm, margins "
        f"{L6_MARGINS_CM}; three-panel figure with the same plot area per panel, {PANEL_GAP_CM:g} cm apart",
        "  layers         : " + ", ".join(f"{n}={getattr(cfg, n)}" for n in
                                         ("show_truth", "show_fit", "show_new_point", "show_titles", "minimal")),
        "",
        "--- least-squares lines ---",
        f"  {'dataset':<9}{'intercept':>11}{'slope':>12}{'slope':>9}{'train MSE':>11}",
        f"  {'':<9}{'(min/km)':>11}{'(min/km/km)':>12}{'(s/km^2)':>9}{'':>11}",
    ]
    for row in table.itertuples():
        lines.append(f"  {row.dataset:<9}{row.intercept_min_per_km:>11.4f}{row.slope_min_per_km_per_km:>12.5f}"
                     f"{row.slope_s_per_km2:>9.3f}{row.train_mse:>11.5f}")
    lines += [
        "",
        f"--- the new pair: X_star = {x_star:.3f} km, Y_star = {y_star:.4f} min/km "
        f"({format_pace_mmss(y_star)}), f(X_star) = {f_x_star:.4f} ---",
        f"  {'dataset':<9}{'f_hat_D(X_star)':>16}{'(Y_star - f_hat_D(X_star))^2':>31}",
    ]
    for row in table.itertuples():
        lines.append(f"  {row.dataset:<9}{row.f_hat_at_x_star:>16.4f}{row.squared_error_new_pair:>31.5f}")
    lines += [
        "",
        f"--- oracle error (ORACLE VIEW: uses the true f, which is unknown in practice): sigma^2 + mean (f_hat_D - f)^2 on a uniform grid of {N_GRID} "
        f"distances over {setup.runner_config().dist_min_km:g}-{setup.runner_config().dist_max_km:g} km "
        "(not the distance distribution of the data) ---",
    ]
    for row in table.itertuples():
        lines.append(f"  {row.dataset:<9}{row.oracle_error_grid:>10.5f}   (sigma^2 = {cfg.noise_sd ** 2:.4f})")
    lines += ["", "--- checks ---", *check_lines]
    if smallest_gap <= cfg.min_visible_gap:
        lines += ["", "  The lines of some pair differ by less than the threshold. Next candidate r "
                  "(default_rng([random_seed, r])), not used, to choose from:"]
        start = max(cfg.dataset_indices) + 1
        for r in range(start, start + cfg.n_next_candidates):
            b0, b1 = slope_of(r, cfg)
            lines.append(f"    r = {r:<3}: intercept {b0:.4f} min/km, slope {b1:.5f} min/km per km ({60 * b1:.3f} s/km^2)")
    lines += ["", "  figure warnings: " + ("; ".join(canvas_warnings) if canvas_warnings else "none")]
    return lines


def main(cfg: Config = CONFIG) -> None:
    if cfg.new_point_panel not in PANELS:
        raise ValueError(f"new_point_panel must be one of {PANELS}, got {cfg.new_point_panel!r}.")
    unknown = [name for name in cfg.figure_set if name not in ("three", *PANELS)]
    if unknown:
        raise ValueError(f"unknown figure(s) {unknown}; choose from {('three', *PANELS)}.")
    if cfg.noise_sd != PRESETS["runner_pace"].noise_sd:
        print(f"WARNING: noise_sd = {cfg.noise_sd} differs from the preset of D "
              f"({PRESETS['runner_pace'].noise_sd}): D' and D'' are not from the same model as D.")
    apply_style()
    data = {"D": load_dataset_d(cfg)}
    sources = {"D": f"training split of runner/data/{cfg.data_path.name} (read only; preset runner_pace, seed "
                    f"{PRESETS['runner_pace'].random_seed}; sha256 {file_sha256(cfg.data_path)[:16]}...)"}
    for panel, r in zip(PANELS[1:], cfg.dataset_indices):
        data[panel] = draw_generated(r, cfg)
        sources[panel] = f"generated in memory, default_rng([{cfg.random_seed}, {r}])"
    beta = {panel: ols_fit(data[panel][0][:, None], data[panel][1]) for panel in PANELS}
    new_point = draw_new_point(cfg)

    runner_cfg = SelectionSetup(noise_sd=cfg.noise_sd).runner_config()
    limits = l2_limits(*data["D"]) if cfg.axis_limits is None else tuple(map(tuple, cfg.axis_limits))
    grid_plot = np.linspace(*limits[0], N_GRID)          # the lines, across the whole plot
    # f only where it is defined and the model has data: d > 0, within the generator's range.
    grid_f = np.linspace(max(limits[0][0], runner_cfg.dist_min_km), min(limits[0][1], runner_cfg.dist_max_km), N_GRID)
    grid_oracle = np.linspace(runner_cfg.dist_min_km, runner_cfg.dist_max_km, N_GRID)
    f_plot, f_oracle = true_pace(grid_f, runner_cfg), true_pace(grid_oracle, runner_cfg)

    curves = (grid_plot, grid_f, f_plot)
    canvas_warnings = []
    if "three" in cfg.figure_set:
        canvas_warnings += plot_three_panels(data, beta, curves, new_point, limits, cfg)
    for panel in PANELS:
        if panel in cfg.figure_set:
            canvas_warnings += plot_single_panel(panel, data, beta, curves, new_point, limits, cfg)

    table = build_table(data, beta, new_point, grid_oracle, f_oracle, sources, cfg)
    check_lines, smallest_gap, _ = run_checks(data, beta, new_point, grid_plot, limits, cfg)
    table.to_csv(cfg.out_dir / f"{STEM}.csv", index=False, float_format="%.6g")
    print(f"Saved table to {cfg.out_dir / STEM}.csv")
    log = Report()
    log("\n".join(format_report(table, check_lines, smallest_gap, limits, sources, new_point, cfg,
                                canvas_warnings)))
    log.write(cfg.out_dir / f"{STEM}.txt")
    plt.show()


if __name__ == "__main__":
    main()
