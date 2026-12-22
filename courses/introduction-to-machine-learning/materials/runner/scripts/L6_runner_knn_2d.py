"""
Lecture 6, slide 33: k-nearest-neighbour regression on the Lecture 3 runner data
with two features, race distance and weekly training volume (terrain left
out), shown as a map of the predicted pace over the (distance, weekly
volume) plane, with and without standardised features.

Slide figures (the default Config makes exactly these: k = 1 and 5,
standardised features, minimal; results/, PDF, with a report each):
    L6_runner_knn_2d-k1_std_minimal.pdf, L6_runner_knn_2d-k5_std_minimal.pdf
The raw-feature maps (scalings = ["raw", "std"]) and the 3D figure
(show_3d) are options, on no slide.

Data: data/runner_pace_multi.csv (30 training + 100 test runners; read
only, never written), via runner/src/analysis.py load_data().

Model: k-NN regression (common/fitting.py knn_regress(): Euclidean,
uniform weights) on the feature vector x = (d, w), d = distance (km) and
w = weekly volume (km/week). The prediction at x is the mean pace of the
k training runners closest to x,
    f_hat(x) = (1/k) sum_{i in N_k(x)} y_i,
piecewise constant over the (d, w) plane (for k = 1: constant on the
region closest to each training runner). k takes the FIXED values of
knn_k (default 1 and 5): k is NOT tuned (choosing k is Lecture 7).

Scaling of the features (scalings; default "std" only, as on the slide):
- "std": each feature centred and scaled with the TRAINING mean and
  standard deviation (ddof = 0, common/fitting.py standardise()), the same
  transformation applied to the test points and to the plotting grid; the
  values used are written in the report;
- "raw": no scaling, the Euclidean distance is computed in km and km/week,
  so the feature with the larger spread weighs more in the choice of
  neighbours (here the two training sds are close, 11.2 km and 13.2
  km/week, so the effect is modest; the report counts how often the
  neighbours change).
The plot axes are in the original units in both cases.

Main figure (map): the predicted pace f_hat(d, w) on a fine grid
(n_grid x n_grid cells) as colour, a cmcrameri sequential map (cmap,
default batlow), with a colour bar (pace, min/km, M:SS ticks); the training
runners on top, filled with their observed pace on the same map (black
edge); no test runners; axis labels. One colour scale for every figure
(the range of the training paces, which contains every k-NN prediction)
and one layout: a MAP_FIGSIZE_CM canvas with the plot area at fixed
margins in cm (common/plot_style.py new_figure_margins_cm()) and the
colour bar in the right margin, so the four maps overlay exactly.

Optional 3D figure (show_3d): the same predictions as an opaque surface,
coloured with the same map (the walls between steps in the colour of the
upper step, darkened), in the 3D box of runner/src/plot3d.py (the size and
pane style of the Lecture 3 figure of L4_runner_ols.py), seen from higher
up (VIEW_PRESETS_3D, elevation 40 degrees) than the Lecture 3 views, the
box shrunk (ZOOM_3D) to make room for the axis labels and the pace axis on
the other vertical edge, away from the weekly-volume label; the training
points (black) on top of the surface, or hidden behind it when their k-NN
residual is negative, and their projections onto the two back panes; no
test points, no outline. Not meant to overlay the Lecture 3 figures
(labels and camera differ).

Minimal version (minimal = True): the same figures without any text (no
axis labels, no tick numbers, no colour-bar numbers or label; the tick
marks stay), on the same canvas with the plot area, colour bar and 3D box
in the same place, so a minimal figure overlays its full version exactly;
"_minimal" is appended to the figure names (the report does not change).

Output (results/), per k and scaling:
L6_runner_knn_2d-k<k>_<raw|std>[_minimal].pdf (map), with show_3d also
L6_runner_knn_2d-k<k>_<raw|std>[_minimal]_3d_<view>.{pdf,png}, and a report
.txt with the basename of the full map: features, scaling (training mean and sd),
k, train and test MSE (with RMSE and R^2) of the k-NN fit and, for
reference, of the OLS plane on the same two features (the plane of
L4_runner_ols.py with regressors distance + weekly, raw), and the
comparison with the other scaling. No randomness, hence no random_seed
(k-NN and least squares are deterministic; ties in distance do not occur
in these continuous data).

Notation: d (distance), w (weekly volume), pace y as in Lecture 3 (the
target symbol is not fixed in docs/notations.md: code says
pace_min_per_km); k = number of neighbours.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import cmcrameri.cm as cmc
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, NullFormatter

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.fitting import knn_regress, standardise  # noqa: E402
from common.data_io import Report  # noqa: E402
from common.plot_style import apply_style, canvas_overflow, new_figure_margins_cm, save_figure, save_pdf_png  # noqa: E402
from runner.src.analysis import (  # noqa: E402
    DATA_DIR, PNG_DPI, RESULTS_DIR, Y_COL, format_pace_mmss, load_data, regression_metrics,
)
from runner.src.ols import build_features, feature_names, fit_ols  # noqa: E402
from runner.src.plot3d import (  # noqa: E402
    POINT_3D_KWARGS, data_limits_3d, draw_point_projections, new_figure_3d, use_manual_draw_order,
)

# The two features, in the order of L4_runner_ols.py (x axis, y axis); terrain
# is left out. Distance enters raw (km), as in the Lecture 3 raw figure.
REGRESSORS = ["distance", "weekly"]
DISTANCE_TRANSFORM = "raw"
AXIS_LABELS = {"distance": "distance (km)", "weekly": "weekly volume (km/week)", "pace": "pace (min/km)"}


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    knn_k: list = field(default_factory=lambda: [1, 5])            # fixed k values, NOT tuned
    scalings: list = field(default_factory=lambda: ["std"])  # "raw": km and km/week; "std": standardised
    cmap: str = "batlow"              # cmcrameri sequential map, for the map, the points and the 3D surface
    distance_lim: tuple = (0.0, 42.0)   # map x range (km): covers every training and test distance
    weekly_lim: tuple = (10.0, 75.0)    # map y range (km/week): covers every training and test volume
    n_grid: int = 400                 # grid cells per axis of the map (fine, so the cell borders look sharp)
    show_3d: bool = False             # also draw the optional 3D figure
    minimal: bool = True             # no text at all (labels, tick numbers, colour-bar text); same layout
    n_grid_3d: int = 150              # grid points per axis of the 3D surface
    data_path: Path = DATA_DIR / "runner_pace_multi.csv"
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# Map layout (cm): canvas, fixed margins of the plot area (the right margin
# holds the colour bar, its tick labels and its label), colour bar width
# and its gap to the plot area.
MAP_FIGSIZE_CM = (15.0, 10.0)
MAP_MARGINS_CM = {"left": 2.1, "right": 3.4, "bottom": 1.6, "top": 0.4}
COLORBAR_GAP_CM = 0.4
COLORBAR_WIDTH_CM = 0.45
MAP_POINT_KWARGS = dict(s=45, edgecolor="w", linewidth=1.0, zorder=3)

# 3D figure: camera presets {name: (elev, azim)}, higher than the Lecture 3
# views (elevation 15-30 degrees) so the surface is seen more from above.
VIEW_PRESETS_3D = {
    "view1": (40.0, -130.0),
    "view2": (40.0, -60.0),
}
ZOOM_3D = 0.68         # size of the 3D box within the figure (1 = matplotlib default), room for the labels
LABELPAD_3D = 6
WALL_DARKEN_3D = 0.75  # the walls between steps take the colour of the upper step, darkened by this factor


def surface_colors(pace: np.ndarray, cmap, norm) -> np.ndarray:
    """
    (n, n, 4) facet colours of the 3D surface. Facet (i, j) is the grid cell
    with corners pace[i:i+2, j:j+2]. A flat cell (one step) gets the colour
    of its pace; a cell spanning two steps is a piece of the wall between
    them, and gets the colour of the upper step, darkened, so the walls are
    uniform (no stripes) and set off from the steps.
    """
    corners = np.stack([pace[:-1, :-1], pace[1:, :-1], pace[:-1, 1:], pace[1:, 1:]])
    top, bottom = corners.max(axis=0), corners.min(axis=0)
    colors = cmap(norm(top))
    wall = ~np.isclose(top, bottom)
    colors[wall, :3] *= WALL_DARKEN_3D
    # plot_surface reads one colour per facet from an (n, n) array (the last
    # row and column are unused): pad the (n - 1, n - 1) facet array.
    return np.pad(colors, ((0, 1), (0, 1), (0, 0)), mode="edge")


def build_basename(k: int, scaling: str, minimal: bool = False) -> str:
    """
    e.g. L6_runner_knn_2d-k5_std (also the report's name), or
    L6_runner_knn_2d-k5_std_minimal; the 3D figures get "_3d_<view>" appended.
    """
    return f"L6_runner_knn_2d-k{k}_{scaling}" + ("_minimal" if minimal else "")


# ----------------------------------------------------------------------
# k-NN with or without standardisation
# ----------------------------------------------------------------------
def scaled(X_train: np.ndarray, X_query: np.ndarray, scaling: str) -> tuple:
    """(train, query) features in the space where the neighbours are found."""
    if scaling == "std":
        return standardise(X_train, X_query)
    if scaling == "raw":
        return X_train, X_query
    raise ValueError(f"scaling must be 'raw' or 'std', got {scaling!r}")


def knn_predict(X_train, y_train, X_query, k: int, scaling: str) -> np.ndarray:
    """k-NN predictions at the m x 2 features X_query (km, km/week)."""
    Z_train, Z_query = scaled(X_train, X_query, scaling)
    return knn_regress(Z_train, y_train, Z_query, k)


def neighbour_sets(X_train, X_query, k: int, scaling: str) -> np.ndarray:
    """(m, k) indices of the k nearest training points of each query point, sorted (a set per row)."""
    Z_train, Z_query = scaled(X_train, X_query, scaling)
    sq_dist = ((Z_query[:, None, :] - Z_train[None, :, :]) ** 2).sum(axis=2)
    return np.sort(np.argsort(sq_dist, axis=1)[:, :k], axis=1)


def predict_on_grid(X_train, y_train, k: int, scaling: str, d_values, w_values) -> np.ndarray:
    """k-NN predictions on the grid d_values x w_values, shape (len(w_values), len(d_values))."""
    gd, gw = np.meshgrid(d_values, w_values)
    return knn_predict(X_train, y_train, np.column_stack([gd.ravel(), gw.ravel()]), k, scaling).reshape(gd.shape)


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def plot_map(X_train, y_train, k: int, scaling: str, norm: Normalize, cfg: Config) -> None:
    """Main figure: the predicted pace as colour over the (distance, weekly volume) plane."""
    fig, ax = new_figure_margins_cm(*MAP_FIGSIZE_CM, MAP_MARGINS_CM)
    cmap = getattr(cmc, cfg.cmap)

    # An n_grid x n_grid grid of cells over the plotted range; each cell is
    # coloured by the prediction at its centre.
    d_edges = np.linspace(*cfg.distance_lim, cfg.n_grid + 1)
    w_edges = np.linspace(*cfg.weekly_lim, cfg.n_grid + 1)
    d_centres, w_centres = (d_edges[:-1] + d_edges[1:]) / 2, (w_edges[:-1] + w_edges[1:]) / 2
    pace = predict_on_grid(X_train, y_train, k, scaling, d_centres, w_centres)
    # rasterized: the PDF holds one image instead of n_grid^2 cells.
    mesh = ax.pcolormesh(d_edges, w_edges, pace, cmap=cmap, norm=norm, shading="flat", rasterized=True, zorder=1)
    ax.scatter(X_train[:, 0], X_train[:, 1], c=y_train, cmap=cmap, norm=norm, **MAP_POINT_KWARGS)

    ax.set_xlim(cfg.distance_lim)
    ax.set_ylim(cfg.weekly_lim)
    if cfg.minimal:
        ax.tick_params(labelbottom=False, labelleft=False)
    else:
        ax.set_xlabel(AXIS_LABELS["distance"])
        ax.set_ylabel(AXIS_LABELS["weekly"])
    # The map fills the plot area: draw the top and right spines too.
    for side in ("top", "right"):
        ax.spines[side].set_visible(True)

    # Colour bar in the right margin, the height of the plot area.
    width_cm, height_cm = MAP_FIGSIZE_CM
    m = MAP_MARGINS_CM
    cax = fig.add_axes(((width_cm - m["right"] + COLORBAR_GAP_CM) / width_cm, m["bottom"] / height_cm,
                        COLORBAR_WIDTH_CM / width_cm, (height_cm - m["bottom"] - m["top"]) / height_cm))
    bar = fig.colorbar(mesh, cax=cax)
    if cfg.minimal:
        bar.ax.tick_params(labelright=False)
    else:
        bar.ax.yaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
        bar.set_label(AXIS_LABELS["pace"], labelpad=6)

    problem = canvas_overflow(fig)
    if problem:
        print(f"WARNING ({build_basename(k, scaling, cfg.minimal)}): {problem}")
    path = cfg.out_dir / f"{build_basename(k, scaling, cfg.minimal)}.pdf"
    save_figure(fig, path)
    print(f"Saved figure to {path}")
    plt.close(fig)


def plot_3d(X_train, y_train, k: int, scaling: str, norm: Normalize, cfg: Config) -> None:
    """Optional figure: the predicted pace as an opaque, colour-mapped surface in the Lecture 3 3D box."""
    fig, ax = new_figure_3d(*next(iter(VIEW_PRESETS_3D.values())))
    cmap = getattr(cmc, cfg.cmap)
    # Limits frozen from the training points, as in L4_runner_ols.py (every
    # k-NN prediction lies within the training paces, so the surface fits).
    xlim, ylim, zlim = data_limits_3d(ax, X_train[:, 0], X_train[:, 1], y_train)
    manual_order = use_manual_draw_order(ax)

    d_values, w_values = np.linspace(*xlim, cfg.n_grid_3d), np.linspace(*ylim, cfg.n_grid_3d)
    gd, gw = np.meshgrid(d_values, w_values)
    pace = predict_on_grid(X_train, y_train, k, scaling, d_values, w_values)
    y_hat_train = knn_predict(X_train, y_train, X_train, k, scaling)

    # Points below the surface (hidden by it, as it is opaque), the surface,
    # then the points on or above it: seen from above (elev > 0). For k = 1
    # every point lies on the surface (residual 0), so all are drawn on top.
    above = y_train >= y_hat_train
    ax.scatter(X_train[~above, 0], X_train[~above, 1], y_train[~above], depthshade=False, zorder=1,
               **POINT_3D_KWARGS)
    ax.plot_surface(gd, gw, pace, facecolors=surface_colors(pace, cmap, norm), linewidth=0, shade=False,
                    antialiased=False, rstride=1, cstride=1, axlim_clip=True, zorder=2)
    ax.scatter(X_train[above, 0], X_train[above, 1], y_train[above], depthshade=False, zorder=3,
               **POINT_3D_KWARGS)

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_zlim(zlim)
    if cfg.minimal:
        # Tick marks only: no numbers, no labels (the box keeps its place).
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_formatter(NullFormatter())
    else:
        ax.zaxis.set_major_formatter(FuncFormatter(format_pace_mmss))
        ax.set_xlabel(AXIS_LABELS["distance"], labelpad=LABELPAD_3D)
        ax.set_ylabel(AXIS_LABELS["weekly"], labelpad=LABELPAD_3D)
        ax.set_zlabel(AXIS_LABELS["pace"], labelpad=LABELPAD_3D + 12)   # past the M:SS tick labels
    # Pace ticks and label on the other vertical edge of the box than
    # matplotlib's default, away from the weekly-volume label (they collide
    # at elevation 40 degrees otherwise).
    ax.zaxis.set_ticks_position("lower")
    ax.zaxis.set_label_position("lower")
    # The 3D box fills the figure (plot3d.new_figure_3d); shrink it so the
    # axis labels stay on the canvas.
    ax.set_box_aspect(None, zoom=ZOOM_3D)

    wall_points = []
    for preset_name, (elev, azim) in VIEW_PRESETS_3D.items():
        if manual_order and elev < 0:
            print(f"WARNING: preset {preset_name!r} looks from below (elev < 0); points above/below "
                  "the surface will look swapped.")
        ax.view_init(elev=elev, azim=azim)
        for artist in wall_points:
            artist.remove()
        wall_points = draw_point_projections(ax, X_train[:, 0], X_train[:, 1], y_train, elev, azim)
        stem = f"{build_basename(k, scaling, cfg.minimal)}_3d_{preset_name}"
        problem = canvas_overflow(fig)
        if problem:
            print(f"WARNING ({stem}): {problem}")
        save_pdf_png(fig, cfg.out_dir, stem, png_dpi=PNG_DPI)
    plt.close(fig)


# ----------------------------------------------------------------------
# Fits and report
# ----------------------------------------------------------------------
def fit_summary(X_train, y_train, X_test, y_test, k: int, scaling: str, cfg: Config) -> dict:
    """Train/test metrics of k-NN for this scaling and the other one, and how much the two differ."""
    other = "raw" if scaling == "std" else "std"
    d_values = np.linspace(*cfg.distance_lim, cfg.n_grid)
    w_values = np.linspace(*cfg.weekly_lim, cfg.n_grid)
    same_test = (neighbour_sets(X_train, X_test, k, scaling)
                 == neighbour_sets(X_train, X_test, k, other)).all(axis=1)
    grid_this = predict_on_grid(X_train, y_train, k, scaling, d_values, w_values)
    grid_other = predict_on_grid(X_train, y_train, k, other, d_values, w_values)
    return dict(
        k=k, scaling=scaling, other=other,
        train=regression_metrics(y_train, knn_predict(X_train, y_train, X_train, k, scaling)),
        test=regression_metrics(y_test, knn_predict(X_train, y_train, X_test, k, scaling)),
        other_test=regression_metrics(y_test, knn_predict(X_train, y_train, X_test, k, other)),
        n_test_changed=int((~same_test).sum()), n_test=len(y_test),
        grid_share_changed=float(np.mean(~np.isclose(grid_this, grid_other))),
    )


def format_report(cfg: Config, fit: dict, ols: dict, X_train: np.ndarray, n_train: int, n_test: int) -> str:
    k, scaling = fit["k"], fit["scaling"]
    names, units = feature_names(REGRESSORS, DISTANCE_TRANSFORM), ["km", "km/week"]
    mean, sd = X_train.mean(axis=0), X_train.std(axis=0)
    scaling_text = {"std": "standardised", "raw": "raw units"}

    def metrics(m: dict) -> str:
        return f"MSE {m['mse']:.4f} (RMSE {m['rmse']:.4f}, R^2 {m['r2']:.4f})"

    views_3d = ", ".join(f"{name} (elev {e:g}, azim {a:g})" for name, (e, a) in VIEW_PRESETS_3D.items())
    lines = [f"=== {build_basename(k, scaling)} ===",
             f"  data           : {cfg.data_path.name} ({n_train} train, {n_test} test), pace (min/km) vs. "
             f"{names[0]} and {names[1]} (terrain not used)",
             "  model          : k-NN regression (Euclidean distance, uniform weights)",
             f"  k              : {k}, a fixed value, NOT tuned (choosing k is Lecture 7)"]
    if scaling == "std":
        lines.append("  scaling        : standardised: each feature centred and scaled with the TRAINING mean "
                     "and sd (ddof = 0); the same transformation applied to the test points and to the "
                     "plotting grid")
    else:
        lines.append("  scaling        : none (raw units, km and km/week); the feature with the larger spread "
                     "weighs more in the choice of neighbours")
    for name, unit, m, s in zip(names, units, mean, sd):
        lines.append(f"  {name:<15}: training mean {m:.4f} {unit}, sd {s:.4f} {unit}")
    lines += [f"  k-NN, k = {k:<5}: train {metrics(fit['train'])}",
              f"  {'':<15}  test  {metrics(fit['test'])}"]
    if k == 1:
        lines.append(f"  {'':<15}  (k = 1: each training runner is its own nearest neighbour, so the "
                     "training MSE is 0)")
    lines += [f"  OLS plane      : train {metrics(ols['train'])}",
              f"  {'':<15}  test  {metrics(ols['test'])}",
              f"  {'':<15}  (reference: the plane of L4_runner_ols.py on the same two features, raw; not drawn)",
              f"  other scaling  : {scaling_text[fit['other']]}, k-NN test {metrics(fit['other_test'])}; the "
              f"neighbour set changes for {fit['n_test_changed']} of {fit['n_test']} test runners, and the "
              f"prediction on {100 * fit['grid_share_changed']:.1f}% of the map",
              f"  map            : predicted pace on a {cfg.n_grid} x {cfg.n_grid} grid over distance "
              f"{cfg.distance_lim[0]:g}-{cfg.distance_lim[1]:g} km and weekly volume "
              f"{cfg.weekly_lim[0]:g}-{cfg.weekly_lim[1]:g} km/week; colour map cmcrameri {cfg.cmap}, one scale "
              "for every figure (the range of the training paces); training runners filled with their pace; "
              "no test runners",
              "  3D figure      : " + (f"drawn, views {views_3d}" if cfg.show_3d else "not drawn (show_3d = False)")]
    return "\n".join(lines)


def main(cfg: Config = CONFIG) -> None:
    apply_style()   # course-wide font sizes (common/plot_style.py), before any figure
    train_df, test_df = load_data(cfg.data_path)
    X_train = build_features(train_df, REGRESSORS, DISTANCE_TRANSFORM)
    X_test = build_features(test_df, REGRESSORS, DISTANCE_TRANSFORM)
    y_train, y_test = train_df[Y_COL].to_numpy(), test_df[Y_COL].to_numpy()
    ols = fit_ols(X_train, y_train, X_test, y_test, names=feature_names(REGRESSORS, DISTANCE_TRANSFORM))
    # One colour scale for every figure: every k-NN prediction is a mean of
    # training paces, so it lies within their range.
    norm = Normalize(y_train.min(), y_train.max())

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    for k in cfg.knn_k:
        for scaling in cfg.scalings:
            plot_map(X_train, y_train, k, scaling, norm, cfg)
            if cfg.show_3d:
                plot_3d(X_train, y_train, k, scaling, norm, cfg)
            fit = fit_summary(X_train, y_train, X_test, y_test, k, scaling, cfg)
            log = Report()
            log(format_report(cfg, fit, ols, X_train, len(train_df), len(test_df)))
            log.write(cfg.out_dir / f"{build_basename(k, scaling)}.txt")


if __name__ == "__main__":
    main()
