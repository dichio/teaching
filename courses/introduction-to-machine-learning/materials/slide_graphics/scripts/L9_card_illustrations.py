"""
Lecture 9, slides 34-37 (the flash cards C.1-C.5 of the supervised-methods
landscape: regression splines, smoothing splines, loess, random forest,
SVM): one schematic illustration of how each method works, on small
synthetic data.

Slide figures (the default FIGURE_SET makes exactly these):
    L9_illu_regspline-points-knots-pieces          L9 slide 34
    L9_illu_smoothspline-points-wild-chosen-line   L9 slide 35
    L9_illu_loess-points-window-local-curve        L9 slide 36
    L9_illu_forest-tree1, -tree2, -tree3, -vote    L9 slide 37
    L9_illu_svm-margin                             L9 slide 37
Not on the slides (commented out in FIGURE_SET): the
intermediate layers of C.1-C.3 and L9_illu_svm-rbf.

NO TEXT IN ANY FIGURE (the slides add it): no title, legend,
axis label, tick mark or number, annotation, and no "+" or "=>" between
panels. So there is one version per figure, and the `minimal` option of the
other scripts does not exist here. 1D panels keep a thin bottom spine only,
2D panels a thin light frame.

All figures (results/, PDF, 17 in all). Each figure of a card is built in
layers: its name lists them and each figure shows every layer of its name, on
the same canvas and axes, so that the PDFs of a card overlay exactly.
C.1 Regression splines (1D, n = 40)
    L9_illu_regspline-points                the data (light grey)
    L9_illu_regspline-points-knots          + K = 3 dashed vertical lines at
                                            the quartiles of x
    L9_illu_regspline-points-knots-pieces   + the cubic regression spline
                                            (least squares): its four pieces
                                            alternate dark grey and accent, an
                                            open circle on the curve at each knot
C.2 Smoothing splines (1D, n = 18)
    L9_illu_smoothspline-points
    L9_illu_smoothspline-points-wild                 + lambda ~ 0, nearly
                                                     interpolating (thin, dark grey)
    L9_illu_smoothspline-points-wild-chosen          + lambda_hat by 5-fold CV
                                                     (thick, accent)
    L9_illu_smoothspline-points-wild-chosen-line     + lambda -> infinity: the
                                                     least-squares line (dashed, dark grey)
C.3 Loess (1D, n = 40)
    L9_illu_loess-points
    L9_illu_loess-points-window              + the window around x0 = 6.2 with
                                             the span n nearest points (shaded);
                                             points sized by their tricube weight,
                                             zero-weight points light grey
    L9_illu_loess-points-window-local        + the weighted local line (accent), the
                                             fitted value at x0 (accent dot) and a
                                             dotted vertical at x0
    L9_illu_loess-points-window-local-curve  + the full loess curve (dark grey,
                                             behind everything)
C.4 Random forest (2D, n = 90): four separate square figures
    L9_illu_forest-tree1, -tree2, -tree3     one tree each (the first three of the
                                             200) with its bootstrap points: leaf
                                             rectangles outlined light grey, the
                                             class-1 leaves filled light grey
    L9_illu_forest-vote                      the vote of the 200 trees on all points:
                                             class-1 region filled where the vote is
                                             at least 1/2, its boundary in accent
C.5 SVM (2D): two square figures
    L9_illu_svm-margin                       linear SVM (C = 1e4) on a separable toy:
                                             boundary accent, margins dashed dark grey,
                                             support vectors ringed in accent
    L9_illu_svm-rbf                          RBF SVM (gamma = 6, C = 30) on the disc
                                             toy: class-1 region filled, boundary
                                             accent, support vectors ringed

Data (synthetic, one generator per card, default_rng([random_seed, 9, k])):
1D toy y = sin(x / 1.6) + 0.15 x + N(0, 0.25^2), x uniform on [0, 10] (inputs
first, then the noise); 2D disc toy: n = 90 points uniform on [0, 1]^2, class
1 inside the disc of radius 0.3 centred at (0.5, 0.5), each label flipped with
probability 0.04 (inputs, then the uniforms of the flips); separable toy: two
Gaussian clouds of 20 points, sd 0.09, centres (0.32, 0.65) (class 0) and
(0.68, 0.35) (class 1). Streams k: 4 regression splines, 5 smoothing splines,
6 loess, 7 forest (the data, then for each of the 200 trees a bootstrap sample
and a tree seed), 8 SVM margin, 9 SVM rbf; the report checks that none is one
of the other Lecture 9 streams. The disc toy of the forest and of the RBF SVM
are two different samples (two streams).

Method: C.1 scipy LSQUnivariateSpline, k = 3, interior knots at the quartiles
of x. C.2 scipy make_smoothing_spline through common/fitting.py,
lambda_hat = the minimum of the 5-fold CV error over a log
grid (folds from common/fitting.py kfold_indices on the same generator); the
"wild" fit has lambda = wild_lambda (nearly interpolating); the report gives
the effective df of both. C.3 local linear regression with tricube weights
(common/fitting.py loess_matrix): the k = ceil(span n) nearest points
to x0 get the weights (1 - (|x_i - x0| / D)^3)^3, D the distance to the k-th
nearest (weight 0). C.4 scikit-learn DecisionTreeClassifier(max_depth = 4,
max_features = 1, min_samples_leaf = 3) on bootstrap samples; the vote of the
trees is the share predicting class 1. C.5 scikit-learn SVC.

Layout: 1D figures have one canvas and one axes rectangle (plot_1d_cm), 2D
figures another, square (plot_2d_cm), with the same fixed margins; ticks off.
Colours (plot_style.py): the accent ROLE_COLORS["baseline"] (marigold) for the
element each card is about; dark grey ROLE_COLORS["flexible"] for structure;
light grey for the data in 1D and for the regions predicted as class 1. No
class colours: class 1 filled dark circles, class 0 open circles, in every 2D
panel.

Output (results/): the PDFs (byte-stable, gitignored) and the report
L9_card_illustrations.txt (data, fits, lambda_hat, support vectors, errors,
stream check, curves against the axes limits, overlay check).

Notation (docs/notations.md): x, y, n, K the number of knots, lambda the
penalty, x0 the target point, C and gamma the SVM parameters.

Run: python materials/slide_graphics/scripts/L9_card_illustrations.py (from
any working directory; MPLBACKEND=Agg to skip the plot window).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import LSQUnivariateSpline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# Make materials/ importable (for common/ and runner/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.fitting import kfold_indices, loess_matrix, seed_state, smoothing_spline, smoothing_spline_df  # noqa: E402
from common.plot_style import (  # noqa: E402
    BOUNDARY_LW, ROLE_COLORS, OverlayCheck, apply_style, new_figure_margins_cm, save_pdf,
)

STEM = "L9_illu"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# One margin for every figure: a little room so that markers and the spines are not cut by the canvas.
MARGIN_CM = 0.25
MARGINS_CM = {"left": MARGIN_CM, "right": MARGIN_CM, "bottom": MARGIN_CM, "top": MARGIN_CM}

ACCENT = ROLE_COLORS["baseline"]        # marigold: the element each card is about
DARK = ROLE_COLORS["flexible"]          # dark grey: structure
LIGHT = "#BDBDBD"                       # light grey: 1D data, zero-weight points, leaf outlines
FILL = "#E4E4E4"                        # light grey fill: regions predicted as class 1
POINT = "#333333"                       # class 1: filled; class 0: open, same colour
FRAME = "#BDBDBD"                       # the thin light frame of the 2D panels

# Axes limits (fixed: every figure of a family overlays exactly). 1D: x in [0, 10], room for the noisy curve.
XLIM_1D = (-0.2, 10.2)
YLIM_1D = (-1.3, 2.9)
LIM_2D = (-0.03, 1.03)

# The layers of each card, in drawing order (a figure shows a prefix of them; its name lists them).
CARD_LAYERS = {
    "regspline": ("points", "knots", "pieces"),
    "smoothspline": ("points", "wild", "chosen", "line"),
    "loess": ("points", "window", "local", "curve"),
}
# Figure index k of each card: the generator is default_rng([random_seed, 9, k]).
CARD_STREAM = {"regspline": 4, "smoothspline": 5, "loess": 6, "forest": 7, "svm-margin": 8, "svm-rbf": 9}


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET: edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    # data
    n_1d: int = 40                      # n of the regression splines and loess toys
    n_smooth: int = 18                  # n of the smoothing spline toy
    noise_sd: float = 0.25              # sd of the noise of the 1D toy
    n_disc: int = 90                    # n of the disc toy
    disc_radius: float = 0.3
    label_noise: float = 0.04           # probability of flipping a label
    n_cloud: int = 20                   # points per cloud of the separable toy
    cloud_sd: float = 0.09
    # methods
    n_knots: int = 3                    # K, at the quantiles 1/4, 2/4, 3/4 of x
    wild_lambda: float = 1e-5           # "lambda ~ 0": 1e-6 overshoots to y = -2.74 and 4.12, off the axes
    lambda_grid: tuple = (-5.0, 4.0, 37)   # log10 of the CV grid: start, stop, number
    n_folds: int = 5
    span: float = 0.35                  # loess
    x0: float = 6.2                     # loess target point
    n_trees: int = 200
    tree_depth: int = 4
    tree_min_leaf: int = 3
    svm_c_linear: float = 1e4
    svm_c_rbf: float = 30.0
    svm_gamma: float = 6.0
    # layout (cm)
    plot_1d_cm: tuple = (8.0, 5.0)      # plot area of the 1D figures (width, height)
    plot_2d_cm: float = 5.5             # side of the square plot area of the 2D figures
    point_size: float = 22.0            # marker area (pt^2)
    random_seed: int = 19112026         # the lecture date, as every L9 script
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry: the card and the layers shown. Default: exactly the slide figures. Each card's data and fit
# are computed once, whatever its figures, and the report covers every card.
FIGURE_SET = [
    dict(card="regspline", layers=CARD_LAYERS["regspline"]),                   # L9 slide 34
    dict(card="smoothspline", layers=CARD_LAYERS["smoothspline"]),             # L9 slide 35
    dict(card="loess", layers=CARD_LAYERS["loess"]),                           # L9 slide 36
    *[dict(card="forest", layers=(name,)) for name in ("tree1", "tree2", "tree3", "vote")],    # L9 slide 37
    dict(card="svm-margin", layers=("margin",)),                               # L9 slide 37
    # Not on the slides:
    # *[dict(card="regspline", layers=CARD_LAYERS["regspline"][:i]) for i in range(1, 3)],
    # *[dict(card="smoothspline", layers=CARD_LAYERS["smoothspline"][:i]) for i in range(1, 4)],
    # *[dict(card="loess", layers=CARD_LAYERS["loess"][:i]) for i in range(1, 4)],
    # dict(card="svm-rbf", layers=("rbf",)),
]


def stream(cfg: Config, card: str) -> np.random.Generator:
    """The generator of a card: default_rng([random_seed, 9, k])."""
    return np.random.default_rng([cfg.random_seed, 9, CARD_STREAM[card]])


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def toy_1d(rng: np.random.Generator, n: int, noise_sd: float) -> tuple:
    """(x sorted, y): y = sin(x / 1.6) + 0.15 x + N(0, noise_sd^2), x uniform on [0, 10] (inputs first, then the noise)."""
    x = np.sort(rng.uniform(0.0, 10.0, size=n))
    return x, np.sin(x / 1.6) + 0.15 * x + rng.normal(0.0, noise_sd, size=n)


def toy_disc(rng: np.random.Generator, cfg: Config) -> tuple:
    """(X, y): class 1 inside the disc, each label flipped with probability label_noise (points first, then the flips)."""
    X = rng.uniform(0.0, 1.0, size=(cfg.n_disc, 2))
    y = (np.hypot(X[:, 0] - 0.5, X[:, 1] - 0.5) < cfg.disc_radius).astype(int)
    flip = rng.uniform(size=cfg.n_disc) < cfg.label_noise
    return X, np.where(flip, 1 - y, y)


def toy_clouds(rng: np.random.Generator, cfg: Config) -> tuple:
    """(X, y): two Gaussian clouds, class 0 around (0.32, 0.65) then class 1 around (0.68, 0.35)."""
    X0 = rng.normal(0.0, cfg.cloud_sd, size=(cfg.n_cloud, 2)) + np.array([0.32, 0.65])
    X1 = rng.normal(0.0, cfg.cloud_sd, size=(cfg.n_cloud, 2)) + np.array([0.68, 0.35])
    return np.vstack([X0, X1]), np.repeat([0, 1], cfg.n_cloud)


# ----------------------------------------------------------------------
# Fits
# ----------------------------------------------------------------------
def fit_regspline(x: np.ndarray, y: np.ndarray, cfg: Config) -> tuple:
    """(spline, knots): cubic regression spline by least squares, K interior knots at the quantiles of x."""
    knots = np.quantile(x, np.arange(1, cfg.n_knots + 1) / (cfg.n_knots + 1))
    return LSQUnivariateSpline(x, y, t=knots, k=3), knots


def cv_smoothing_spline(x, y, cfg: Config, rng: np.random.Generator) -> dict:
    """lambda_hat: the minimum of the K-fold CV error of the smoothing spline over the log grid."""
    grid = np.logspace(*cfg.lambda_grid)
    folds = kfold_indices(len(x), cfg.n_folds, rng)
    cv_error = np.zeros(len(grid))
    for j, lam in enumerate(grid):
        fold_mse = []
        for validation in folds:
            train = np.setdiff1d(np.arange(len(x)), validation)
            fold_mse.append(np.mean((y[validation] - smoothing_spline(x[train], y[train], lam)(x[validation])) ** 2))
        cv_error[j] = np.mean(fold_mse)
    best = int(np.argmin(cv_error))
    return {"grid": grid, "cv_error": cv_error, "best": best, "lam": float(grid[best])}


def tricube_window(x: np.ndarray, x0: float, span: float) -> dict:
    """The loess window at x0: the k = ceil(span n) nearest points, D the distance to the k-th, the tricube weights."""
    k = int(np.ceil(span * len(x)))
    distance = np.abs(x - x0)
    radius = np.sort(distance)[k - 1]
    weights = np.where(distance < radius, (1.0 - (distance / radius) ** 3) ** 3, 0.0)
    return {"k": k, "radius": float(radius), "weights": weights}


def local_line(x, y, x0, weights) -> tuple:
    """(intercept at x0, slope): the weighted least-squares line y = a + b (x - x0) through the points of weight > 0."""
    keep = weights > 0
    design = np.column_stack([np.ones(keep.sum()), x[keep] - x0])
    a, b = np.linalg.solve(design.T @ (design * weights[keep, None]), design.T @ (weights[keep] * y[keep]))
    return float(a), float(b)


def fit_forest(X: np.ndarray, y: np.ndarray, cfg: Config, rng: np.random.Generator) -> list:
    """n_trees trees, each on a bootstrap sample (index draw, then a tree seed, in this order for every tree)."""
    trees = []
    for _ in range(cfg.n_trees):
        index = rng.integers(0, len(y), size=len(y))
        seed = int(rng.integers(0, 2 ** 31 - 1))
        tree = DecisionTreeClassifier(max_depth=cfg.tree_depth, max_features=1, min_samples_leaf=cfg.tree_min_leaf,
                                      random_state=seed).fit(X[index], y[index])
        trees.append({"tree": tree, "index": index})
    return trees


def leaf_rectangles(tree: DecisionTreeClassifier) -> list:
    """[(x_lo, x_hi, y_lo, y_hi, class)] of the leaves of a tree on the unit square."""
    t = tree.tree_
    leaves = []

    def walk(node, box):
        if t.children_left[node] == -1:
            leaves.append((*box, int(tree.classes_[int(np.argmax(t.value[node, 0]))])))
            return
        f, thr = int(t.feature[node]), float(t.threshold[node])
        left, right = list(box), list(box)
        left[2 * f + 1] = thr          # box = (x_lo, x_hi, y_lo, y_hi): the upper bound of feature f
        right[2 * f] = thr             # and the lower bound
        walk(t.children_left[node], left)
        walk(t.children_right[node], right)

    walk(0, [0.0, 1.0, 0.0, 1.0])
    return leaves


def vote(trees: list, grid: np.ndarray) -> np.ndarray:
    """Share of the trees that predict class 1 at each row of grid."""
    return np.mean([t["tree"].predict(grid) for t in trees], axis=0)


def grid_2d(n: int = 400) -> tuple:
    g = np.linspace(0.0, 1.0, n)
    xx, yy = np.meshgrid(g, g)
    return xx, yy, np.column_stack([xx.ravel(), yy.ravel()])


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def new_axes(cfg: Config, kind: str):
    """(fig, ax): a 1D or a square 2D plot area on its fixed canvas, no ticks, thin spines, no text anywhere."""
    w, h = cfg.plot_1d_cm if kind == "1d" else (cfg.plot_2d_cm, cfg.plot_2d_cm)
    fig, ax = new_figure_margins_cm(w + 2 * MARGIN_CM, h + 2 * MARGIN_CM, MARGINS_CM)
    ax.set_xticks([])
    ax.set_yticks([])
    if kind == "1d":
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(DARK)
        ax.spines["bottom"].set_linewidth(0.8)
        ax.set_xlim(*XLIM_1D)
        ax.set_ylim(*YLIM_1D)
    else:
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_color(FRAME)
            ax.spines[side].set_linewidth(0.8)
        ax.set_xlim(*LIM_2D)
        ax.set_ylim(*LIM_2D)
    ax.patch.set_alpha(0.0)
    return fig, ax


def draw_points_1d(ax, x, y, cfg: Config, sizes=None, colors=LIGHT) -> None:
    ax.scatter(x, y, s=cfg.point_size if sizes is None else sizes, color=colors, linewidth=0, zorder=3, clip_on=True)


def draw_points_2d(ax, X, y, cfg: Config) -> None:
    """Class 1: filled dark circles; class 0: open circles (same in every 2D panel)."""
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=cfg.point_size, facecolor="white", edgecolor=POINT, linewidth=1.0, zorder=6)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=cfg.point_size, facecolor=POINT, edgecolor=POINT, linewidth=1.0, zorder=6)


def draw_support_vectors(ax, X, support, cfg: Config) -> None:
    ax.scatter(X[support, 0], X[support, 1], s=cfg.point_size * 4.5, facecolor="none", edgecolor=ACCENT, linewidth=1.5,
               zorder=7)


# ----------------------------------------------------------------------
# One card = its data and fits (computed once), then one figure per entry of the figure set
# ----------------------------------------------------------------------
class Regspline:
    """C.1"""
    def __init__(self, cfg: Config):
        self.x, self.y = toy_1d(stream(cfg, "regspline"), cfg.n_1d, cfg.noise_sd)
        self.spline, self.knots = fit_regspline(self.x, self.y, cfg)
        self.grid = np.linspace(self.x.min(), self.x.max(), 400)
        self.curves = {"regression spline": self.spline(self.grid)}

    def draw(self, ax, layers, cfg):
        draw_points_1d(ax, self.x, self.y, cfg)
        if "knots" in layers:
            for knot in self.knots:
                ax.axvline(knot, color=DARK, lw=0.9, ls=(0, (4, 3)), zorder=2)
        if "pieces" in layers:
            edges = np.concatenate([[self.x.min()], self.knots, [self.x.max()]])
            for i in range(len(edges) - 1):      # consecutive pieces alternate dark grey / accent
                piece = np.linspace(edges[i], edges[i + 1], 120)
                ax.plot(piece, self.spline(piece), color=DARK if i % 2 == 0 else ACCENT, lw=2.2, solid_capstyle="butt",
                        zorder=4)
            ax.scatter(self.knots, self.spline(self.knots), s=48, facecolor="white", edgecolor=DARK, linewidth=1.3,
                       zorder=5)


class Smoothspline:
    """C.2"""
    def __init__(self, cfg: Config):
        rng = stream(cfg, "smoothspline")
        self.x, self.y = toy_1d(rng, cfg.n_smooth, cfg.noise_sd)
        self.cv = cv_smoothing_spline(self.x, self.y, cfg, rng)
        self.lam_wild = cfg.wild_lambda
        self.wild = smoothing_spline(self.x, self.y, self.lam_wild)
        self.chosen = smoothing_spline(self.x, self.y, self.cv["lam"])
        self.line = np.polyfit(self.x, self.y, 1)
        self.df_wild = smoothing_spline_df(self.x, self.lam_wild)
        self.df_chosen = smoothing_spline_df(self.x, self.cv["lam"])
        self.grid = np.linspace(self.x.min(), self.x.max(), 600)
        self.curves = {"wild (lambda ~ 0)": self.wild(self.grid), "chosen (lambda_hat)": self.chosen(self.grid),
                       "least-squares line": np.polyval(self.line, self.grid)}

    def draw(self, ax, layers, cfg):
        draw_points_1d(ax, self.x, self.y, cfg)
        if "wild" in layers:
            ax.plot(self.grid, self.curves["wild (lambda ~ 0)"], color=DARK, lw=0.9, zorder=4)
        if "chosen" in layers:
            ax.plot(self.grid, self.curves["chosen (lambda_hat)"], color=ACCENT, lw=2.6, zorder=5)
        if "line" in layers:
            ax.plot(self.grid, self.curves["least-squares line"], color=DARK, lw=1.3, ls=(0, (4, 3)), zorder=4)


class Loess:
    """C.3"""
    def __init__(self, cfg: Config):
        self.x, self.y = toy_1d(stream(cfg, "loess"), cfg.n_1d, cfg.noise_sd)
        self.x0 = cfg.x0
        self.window = tricube_window(self.x, cfg.x0, cfg.span)
        self.a, self.b = local_line(self.x, self.y, cfg.x0, self.window["weights"])
        self.grid = np.linspace(self.x.min(), self.x.max(), 400)
        self.curve = loess_matrix(self.x, self.grid, cfg.span) @ self.y
        # the fitted value at x0 by the shared smoother, to check the local line against it
        self.fit_x0 = float(loess_matrix(self.x, [cfg.x0], cfg.span)[0] @ self.y)
        reach = self.window["radius"]
        self.segment = np.array([cfg.x0 - reach, cfg.x0 + reach])
        self.curves = {"loess curve": self.curve, "local line over the window": self.a + self.b * (self.segment - cfg.x0)}

    def draw(self, ax, layers, cfg):
        weights = self.window["weights"]
        if "curve" in layers:                  # behind everything
            ax.plot(self.grid, self.curve, color=DARK, lw=1.5, zorder=1)
        if "window" in layers:
            ax.axvspan(self.x0 - self.window["radius"], self.x0 + self.window["radius"], color=FILL, alpha=0.7, lw=0,
                       zorder=0)
            in_window = weights > 0         # sized by the weight; the zero-weight points stay light grey
            draw_points_1d(ax, self.x[~in_window], self.y[~in_window], cfg)
            draw_points_1d(ax, self.x[in_window], self.y[in_window], cfg, sizes=14 + 70 * weights[in_window], colors=POINT)
        else:
            draw_points_1d(ax, self.x, self.y, cfg)
        if "local" in layers:
            ax.axvline(self.x0, color=DARK, lw=1.0, ls=(0, (1, 2)), zorder=2)
            ax.plot(self.segment, self.curves["local line over the window"], color=ACCENT, lw=2.4, solid_capstyle="butt",
                    zorder=5)
            ax.scatter([self.x0], [self.a], s=60, color=ACCENT, edgecolor="white", linewidth=0.8, zorder=6)


class Forest:
    """C.4"""
    def __init__(self, cfg: Config):
        rng = stream(cfg, "forest")
        self.X, self.y = toy_disc(rng, cfg)
        self.trees = fit_forest(self.X, self.y, cfg, rng)
        self.xx, self.yy, self.flat = grid_2d()
        self.vote = vote(self.trees, self.flat).reshape(self.xx.shape)

    def draw(self, ax, layers, cfg):
        (layer,) = layers
        if layer == "vote":
            ax.contourf(self.xx, self.yy, (self.vote >= 0.5).astype(float), levels=[0.5, 1.5], colors=[FILL], zorder=1)
            ax.contour(self.xx, self.yy, (self.vote >= 0.5).astype(float), levels=[0.5], colors=ACCENT,
                       linewidths=BOUNDARY_LW, zorder=5)
            draw_points_2d(ax, self.X, self.y, cfg)
            return
        entry = self.trees[int(layer[-1]) - 1]
        for x_lo, x_hi, y_lo, y_hi, label in leaf_rectangles(entry["tree"]):
            ax.add_patch(plt.Rectangle((x_lo, y_lo), x_hi - x_lo, y_hi - y_lo, facecolor=FILL if label == 1 else "none",
                                       edgecolor=LIGHT, linewidth=1.0, zorder=1))
        unique = np.unique(entry["index"])          # the bootstrap points (each once, whatever its multiplicity)
        draw_points_2d(ax, self.X[unique], self.y[unique], cfg)


class SvmMargin:
    """C.5, linear"""
    def __init__(self, cfg: Config):
        self.X, self.y = toy_clouds(stream(cfg, "svm-margin"), cfg)
        self.model = SVC(kernel="linear", C=cfg.svm_c_linear).fit(self.X, self.y)
        self.w, self.b = self.model.coef_[0], float(self.model.intercept_[0])

    def line(self, level: float) -> tuple:
        """The line w . x + b = level across the unit square (clipped by the axes), as (x, y) arrays."""
        x = np.array([-0.1, 1.1])
        return x, (level - self.b - self.w[0] * x) / self.w[1]

    def draw(self, ax, layers, cfg):
        for level in (-1.0, 1.0):
            ax.plot(*self.line(level), color=DARK, lw=1.2, ls=(0, (4, 3)), zorder=2)
        ax.plot(*self.line(0.0), color=ACCENT, lw=BOUNDARY_LW + 0.5, zorder=4)
        draw_support_vectors(ax, self.X, self.model.support_, cfg)
        draw_points_2d(ax, self.X, self.y, cfg)


class SvmRbf:
    """C.5, RBF"""
    def __init__(self, cfg: Config):
        self.X, self.y = toy_disc(stream(cfg, "svm-rbf"), cfg)
        self.model = SVC(kernel="rbf", gamma=cfg.svm_gamma, C=cfg.svm_c_rbf).fit(self.X, self.y)
        self.xx, self.yy, flat = grid_2d()
        self.score = self.model.decision_function(flat).reshape(self.xx.shape)

    def draw(self, ax, layers, cfg):
        ax.contourf(self.xx, self.yy, (self.score > 0).astype(float), levels=[0.5, 1.5], colors=[FILL], zorder=1)
        ax.contour(self.xx, self.yy, self.score, levels=[0.0], colors=ACCENT, linewidths=BOUNDARY_LW, zorder=5)
        draw_support_vectors(ax, self.X, self.model.support_, cfg)
        draw_points_2d(ax, self.X, self.y, cfg)


CARDS = {"regspline": (Regspline, "1d"), "smoothspline": (Smoothspline, "1d"), "loess": (Loess, "1d"),
         "forest": (Forest, "2d"), "svm-margin": (SvmMargin, "2d"), "svm-rbf": (SvmRbf, "2d")}
FOREST_LAYERS = ("tree1", "tree2", "tree3", "vote")


def build_stem(card: str, layers: tuple) -> str:
    """Output name: L9_illu_<card>-<layer>-<layer>...; the layers must be a prefix of the card's layer order."""
    if card not in CARDS:
        raise ValueError(f"card {card!r}: one of {sorted(CARDS)}.")
    order = CARD_LAYERS.get(card)
    allowed = {"forest": [(name,) for name in FOREST_LAYERS], "svm-margin": [("margin",)], "svm-rbf": [("rbf",)]}
    if order is not None and tuple(layers) != order[:len(layers)] or order is None and tuple(layers) not in allowed[card]:
        raise ValueError(f"card {card}: layers {layers} are not allowed (layers of {card}: {order or allowed[card]}).")
    if card.startswith("svm"):
        return f"{STEM}_{card}"
    return f"{STEM}_{card}-" + "-".join(layers)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def stream_lines(cfg: Config) -> list:
    """The streams [seed, 9, k] of this script against the other Lecture 9 streams."""
    s = cfg.random_seed
    others = {"runner_age.csv [s, 9]": [s, 9], "folds of the age data [s, 9, 1]": [s, 9, 1],
              "folds of the sex data [s, 9, 2]": [s, 9, 2], "L9_feature_map [s, 9, 3]": [s, 9, 3],
              **{f"L9_check_basis check {c} [s, 9, 2, {c}]": [s, 9, 2, c] for c in range(1, 12)}}
    ours = {card: seed_state([s, 9, k]) for card, k in CARD_STREAM.items()}
    clash = [f"{card} = {name}" for card, st in ours.items() for name, seed in others.items() if seed_state(seed) == st]
    clash += [f"{a} = {b}" for a in ours for b in ours if a < b and ours[a] == ours[b]]
    return [f"  random streams [{s}, 9, k], k = " + ", ".join(f"{k} {card}" for card, k in CARD_STREAM.items()),
            f"  against the other Lecture 9 streams ([{s}, 9] age data, [{s}, 9, 1] its folds, [{s}, 9, 2] the sex folds, "
            f"[{s}, 9, 3] the feature map, [{s}, 9, 2, 1..11] the basis checks) and each other: "
            + ("PASS (no coincidence)" if not clash else "FAIL: " + "; ".join(clash))]


def curve_lines(cards: dict, cfg: Config) -> tuple:
    """The extent of every drawn curve against the axes limits (a curve outside would be clipped): (lines, ok)."""
    lines, ok = [], True
    for name in ("regspline", "smoothspline", "loess"):
        card = cards[name]
        for label, values in card.curves.items():
            inside = YLIM_1D[0] < values.min() and values.max() < YLIM_1D[1]
            ok &= inside
            lines.append(f"    {name:<13} {label:<28} y from {values.min():6.2f} to {values.max():5.2f} (axes {YLIM_1D}): "
                         f"{'inside' if inside else 'OUTSIDE'}")
        data_inside = YLIM_1D[0] < card.y.min() and card.y.max() < YLIM_1D[1]
        ok &= data_inside
        lines.append(f"    {name:<13} data{'':<24} y from {card.y.min():6.2f} to {card.y.max():5.2f}: "
                     f"{'inside' if data_inside else 'OUTSIDE'}")
    for name in ("forest", "svm-margin", "svm-rbf"):
        X = cards[name].X
        inside = bool(np.all((X > LIM_2D[0]) & (X < LIM_2D[1])))
        ok &= inside
        lines.append(f"    {name:<13} points in [{X.min():.3f}, {X.max():.3f}]^2 (axes {LIM_2D}): "
                     f"{'inside' if inside else 'OUTSIDE'}")
    return lines, bool(ok)


def format_report(cards: dict, cfg: Config, saved: list, overlay: OverlayCheck, warnings: list) -> tuple:
    rs, ss, lo, fo = cards["regspline"], cards["smoothspline"], cards["loess"], cards["forest"]
    sm, sr = cards["svm-margin"], cards["svm-rbf"]
    cv = ss.cv
    # 1D data and fits
    k_window = lo.window["k"]
    in_window = int(np.sum(lo.window["weights"] > 0))
    # forest
    tree_lines = []
    for i, entry in enumerate(fo.trees[:3], start=1):
        pred_all = entry["tree"].predict(fo.X)
        pred_boot = entry["tree"].predict(fo.X[entry["index"]])
        tree_lines.append(f"    tree {i}: {len(np.unique(entry['index']))} distinct bootstrap points, "
                          f"{len(leaf_rectangles(entry['tree']))} leaves; training error on its bootstrap sample "
                          f"{np.mean(pred_boot != fo.y[entry['index']]):.4f}, on all {len(fo.y)} points "
                          f"{np.mean(pred_all != fo.y):.4f}")
    vote_error = np.mean((vote(fo.trees, fo.X) >= 0.5).astype(int) != fo.y)
    tree_errors = [np.mean(e["tree"].predict(fo.X) != fo.y) for e in fo.trees]
    # SVM
    margin_pred = sm.model.predict(sm.X)
    width = 2.0 / np.linalg.norm(sm.w)
    distance_clouds = np.linalg.norm(sm.X[sm.y == 1].mean(axis=0) - sm.X[sm.y == 0].mean(axis=0))
    curves, curves_ok = curve_lines(cards, cfg)
    lines = [
        "=" * 70,
        "L9_card_illustrations: schematic illustrations of the cards C.1-C.5 (Lecture 9, slides 34-37)",
        "=" * 70,
        f"  no text in any figure; {len(saved)} PDF(s) (no minimal versions); 1D plot area "
        f"{cfg.plot_1d_cm[0]:g} x {cfg.plot_1d_cm[1]:g} cm, 2D plot area {cfg.plot_2d_cm:g} x {cfg.plot_2d_cm:g} cm, "
        f"margin {MARGIN_CM:g} cm",
        f"  random_seed    : {cfg.random_seed}",
        *stream_lines(cfg),
        "",
        "-" * 70,
        "C.1 Regression splines (stream 4)",
        "-" * 70,
        f"  data           : n = {len(rs.x)}, y = sin(x / 1.6) + 0.15 x + N(0, {cfg.noise_sd:g}^2), x uniform on [0, 10]",
        f"  fit            : LSQUnivariateSpline, k = 3, K = {cfg.n_knots} knots at the quartiles of x: "
        + ", ".join(f"{t:.3f}" for t in rs.knots) + f"; residual sum of squares {rs.spline.get_residual():.4f}",
        "",
        "-" * 70,
        "C.2 Smoothing splines (stream 5)",
        "-" * 70,
        f"  data           : n = {len(ss.x)}",
        f"  lambda_hat     : {cv['lam']:.4g}, by {cfg.n_folds}-fold CV (kfold_indices on the same generator, after the data) "
        f"over {cfg.lambda_grid[2]} values of lambda, log10 from {cfg.lambda_grid[0]:g} to {cfg.lambda_grid[1]:g} (GCV not used); "
        f"CV error {cv['cv_error'][cv['best']]:.4f} (grid minimum at index {cv['best']} of {cfg.lambda_grid[2] - 1}"
        + ("; ON THE EDGE of the grid" if cv["best"] in (0, len(cv["grid"]) - 1) else "") + ")",
        f"  effective df   : chosen fit {ss.df_chosen:.2f}; wild fit (lambda = {ss.lam_wild:g}) {ss.df_wild:.2f}; "
        f"the line has 2; n = {len(ss.x)}",
        f"  least squares  : y = {ss.line[1]:.3f} + {ss.line[0]:.3f} x (the limit lambda -> infinity)",
        "",
        "-" * 70,
        "C.3 Loess (stream 6)",
        "-" * 70,
        f"  data           : n = {len(lo.x)}; span {cfg.span:g}, x0 = {cfg.x0:g}",
        f"  window         : k = ceil(span n) = {k_window} nearest points, D = {lo.window['radius']:.3f}, window "
        f"[{lo.x0 - lo.window['radius']:.3f}, {lo.x0 + lo.window['radius']:.3f}]; {in_window} point(s) of weight > 0 "
        f"(the k-th nearest has weight 0), largest weight {lo.window['weights'].max():.3f}",
        f"  local line     : y = {lo.a:.4f} + {lo.b:.4f} (x - x0); fitted value at x0 {lo.a:.6f}, loess_matrix value "
        f"{lo.fit_x0:.6f}: {'agree' if abs(lo.a - lo.fit_x0) < 1e-9 else 'DISAGREE'}",
        "",
        "-" * 70,
        "C.4 Random forest (stream 7)",
        "-" * 70,
        f"  data           : n = {len(fo.y)} points on [0, 1]^2, class 1 inside the disc of radius {cfg.disc_radius:g} "
        f"around (0.5, 0.5), label noise {cfg.label_noise:g}: {int(fo.y.sum())} point(s) of class 1",
        f"  trees          : {cfg.n_trees} DecisionTreeClassifier(max_depth={cfg.tree_depth}, max_features=1, "
        f"min_samples_leaf={cfg.tree_min_leaf}) on bootstrap samples; the figures show the first three",
        *tree_lines,
        f"  all {cfg.n_trees} trees : training error on all points, mean {np.mean(tree_errors):.4f}, range "
        f"{np.min(tree_errors):.4f} to {np.max(tree_errors):.4f}",
        f"  vote           : training error {vote_error:.4f} (class 1 where the share of trees is at least 1/2)",
        "",
        "-" * 70,
        "C.5 SVM (streams 8 and 9)",
        "-" * 70,
        f"  linear         : SVC(kernel='linear', C={cfg.svm_c_linear:g}) on two clouds of {cfg.n_cloud} (sd {cfg.cloud_sd:g}); "
        f"{len(sm.model.support_)} support vector(s) ({', '.join(str(int(c)) + ' of class ' + str(k) for k, c in zip(sm.model.classes_, sm.model.n_support_))}); "
        f"training error {np.mean(margin_pred != sm.y):.4f}; margin width 2 / ||w|| = {width:.3f}; "
        f"distance of the cloud means {distance_clouds:.3f}",
        f"  rbf            : SVC(kernel='rbf', gamma={cfg.svm_gamma:g}, C={cfg.svm_c_rbf:g}) on the disc toy (n = {len(sr.y)}, "
        f"{int(sr.y.sum())} of class 1); {len(sr.model.support_)} support vector(s) "
        f"({', '.join(str(int(c)) + ' of class ' + str(k) for k, c in zip(sr.model.classes_, sr.model.n_support_))}); "
        f"training error {np.mean(sr.model.predict(sr.X) != sr.y):.4f}",
        "",
        "-" * 70,
        "Figures and checks",
        "-" * 70,
        *[f"    {name}.pdf" for name in saved],
        "  curves and points against the axes limits (nothing may leave the plot area):",
        *curves,
        "  overlay check (one axes rectangle and the same limits per family):",
        *overlay.lines(show=("1d", "2d")),
        "  clipping warnings (canvas): " + ("; ".join(warnings) if warnings else "none"),
    ]
    return lines, curves_ok


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    cards, overlay, saved, warnings = {}, OverlayCheck(), [], []
    for overrides in figure_set:
        fig_cfg = replace(cfg, **{k: v for k, v in overrides.items() if k not in ("card", "layers")})
        card, layers = overrides["card"], tuple(overrides["layers"])
        stem = build_stem(card, layers)
        if card not in cards:                    # one data set and one fit per card, whatever the layers
            cards[card] = CARDS[card][0](cfg)
        kind = CARDS[card][1]
        fig, ax = new_axes(fig_cfg, kind)
        cards[card].draw(ax, layers, fig_cfg)
        overlay.record(kind, stem, fig)
        warnings += save_pdf(fig, fig_cfg.out_dir, stem)
        saved.append(stem)
        plt.close(fig)
    missing = [c for c in CARDS if c not in cards]      # the report needs every card, even if a figure set omits one
    for card in missing:
        cards[card] = CARDS[card][0](cfg)
    log = Report()
    lines, curves_ok = format_report(cards, cfg, saved, overlay, warnings)
    log("\n".join(lines))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / "L9_card_illustrations.txt")
    if not overlay.ok():
        sys.exit("overlay check failed: see the report")
    if not curves_ok:
        sys.exit("a curve or a point leaves the plot area: see the report")
    plt.show()


if __name__ == "__main__":
    main()
