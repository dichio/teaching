"""
Shared module (penguins, Lecture 11): the data, the K-means starts, the
drawing helpers and the animation helpers shared by the three L11 penguin
scripts (scripts/L11_penguin_kmeans.py, L11_penguin_hierarchical.py,
L11_penguin_reveal.py) and checks/L11_check_clusters.py. Not a figure
script. The clustering algorithms themselves are in
penguins/src/clustering.py, the hierarchical-clustering drawing in
penguins/src/hierarchy.py.

Data: the cleaned snapshot (src/data.py load_penguins(): rows with a missing
body measurement dropped, n = 342), the three species pooled; the two
features bill length and flipper length (mm), bill on x and flipper on y as
the Lecture 10 scatter figures (L10_penguin_pca.py, geometry
"bill_flipper"). Rows with a missing value in these two features are
dropped again here (none are left after load_penguins). Standardised by
default: x_ij <- (x_ij - xbar_j) / sd_j with sd_j = sqrt((1/n) sum_i (x_ij -
xbar_j)^2), the 1/n of the Lecture 10 standardisation slide
(common/fitting.py fit_standardiser, ddof = 0). Species is never used to
fit; only the reveal figure colours by species.

K-means starts: start s of K clusters on the standardised data draws its
random assignment from np.random.default_rng([random_seed, K, s]); on the
raw data (mm) from [random_seed, K, s, 1] (numpy pads a seed list with
zeros, so the tag 1 keeps the two families apart). best_kmeans() is the
best of n_starts, the same function in every L11 script, so the kmeans and
reveal figures show the same partition; hierarchical_cut() is the K-cluster
cut of a scipy linkage, likewise shared by the hierarchical and reveal
scripts.

Cluster numbering (src/clustering.py relabel_by_centroids): C_1, C_2, ...
ordered by the centroid's flipper length (ascending), ties by bill length,
so reruns and the different methods use the same numbers and colours
(common/plot_style.py CLUSTER_COLORS). The numbering is a convention:
cluster labels carry no meaning.

Drawing: the scatter canvas of Lecture 10 (a square plot area at fixed
margins, equal axes); standardised axes -3..3 with ticks at -2, 0, 2;
observations in PC_POINT_COLOR (dark grey) as in Lecture 10, or in their
cluster colour; centroids xbar_k as large squares in the cluster colour with
a black edge (the Lecture 10 mean is a small black dot); draw_voronoi(),
the boundaries of the nearest-centroid cells.

Animations: CAPTION_XY_CM (the caption position of both GIFs), ease() (the
cubic ease-in-out of their motions) and LoopingPillowWriter (matplotlib's
GIF writer with the loop as an option).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass

import numpy as np
from matplotlib import animation
from scipy.cluster.hierarchy import fcluster, linkage

from penguins.src.clustering import kmeans_best, relabel_by_centroids
from common.fitting import fit_standardiser
from common.plot_style import CLUSTER_COLORS, PC_POINT_COLOR, hide_top_right_spines, new_figure_cm
from penguins.src.data import load_penguins

FEATURES = ("bill_length_mm", "flipper_length_mm")
STD_LABELS = ("Bill length standardised", "Flipper length standardised")
MM_LABELS = ("Bill length (mm)", "Flipper length (mm)")
ORDER_COLUMNS = (1, 0)                 # cluster numbering: centroid flipper length, then bill length
STD_LIMITS = (-3.0, 3.0)
STD_TICKS = (-2, 0, 2)
SCATTER_SIDE_CM = 8.0                  # the square plot area of Lecture 10
SCATTER_MARGINS_CM = {"left": 2.0, "right": 0.4, "bottom": 1.7, "top": 0.4}
POINT_KWARGS = dict(s=16, edgecolor="white", linewidth=0.4, zorder=3)
CENTROID_KWARGS = dict(marker="s", s=110, edgecolor="black", linewidth=1.4, zorder=8)


@dataclass
class PenguinData:
    X: np.ndarray          # n x 2, mm (bill, flipper)
    Z: np.ndarray          # n x 2, standardised
    species: np.ndarray
    rows: np.ndarray       # row index in the cleaned snapshot
    mean: np.ndarray
    sd: np.ndarray         # divisor n

    @property
    def n(self) -> int:
        return len(self.X)

    def to_mm(self, P: np.ndarray) -> np.ndarray:
        """Standardised coordinates back to mm."""
        return P * self.sd + self.mean


def load_data() -> tuple:
    """(PenguinData, n_dropped): the two features, standardised with 1/n."""
    df = load_penguins(verbose=False)
    keep = df[list(FEATURES)].notna().all(axis=1).to_numpy()
    df = df[keep]
    X = df[list(FEATURES)].to_numpy(dtype=float)
    scaler = fit_standardiser(X)
    return PenguinData(X, scaler.transform(X), df["species"].to_numpy(), df.index.to_numpy(), scaler.mean,
                       scaler.sd), int((~keep).sum())


def start_seed(random_seed: int, K: int, s: int, raw: bool = False) -> list:
    return [random_seed, K, s, 1] if raw else [random_seed, K, s]


def best_kmeans(P: np.ndarray, K: int, n_starts: int, random_seed: int, raw: bool = False) -> tuple:
    """(Starts, labels, centroids): the best of n_starts runs, its clusters renumbered (ORDER_COLUMNS)."""
    starts = kmeans_best(P, K, n_starts, lambda s: start_seed(random_seed, K, s, raw))
    best = starts.runs[starts.best_index]
    perm = relabel_by_centroids(P, best.labels, K, ORDER_COLUMNS)
    labels = perm[best.labels]
    centroids = np.empty_like(best.centroids)
    centroids[perm] = best.centroids
    return starts, labels, centroids


def hierarchical_labels(P: np.ndarray, L: np.ndarray, K: int) -> np.ndarray:
    """The K-cluster cut of the linkage matrix L (scipy fcluster, criterion "maxclust"), renumbered 0..K-1 by
    centroid (ORDER_COLUMNS)."""
    raw = fcluster(L, K, criterion="maxclust") - 1
    k = int(raw.max()) + 1
    return relabel_by_centroids(P, raw, k, ORDER_COLUMNS)[raw]


def hierarchical_cut(P: np.ndarray, method: str, K: int) -> np.ndarray:
    """hierarchical_labels() of scipy's linkage(P, method) (Euclidean distance)."""
    return hierarchical_labels(P, linkage(P, method), K)


def cluster_color(k: int) -> str:
    return CLUSTER_COLORS[k]


def add_panel(fig, width_cm: float, height_cm: float, left_cm: float, bottom_cm: float, w_cm: float, h_cm: float):
    ax = fig.add_axes((left_cm / width_cm, bottom_cm / height_cm, w_cm / width_cm, h_cm / height_cm))
    hide_top_right_spines(ax)
    return ax


def scatter_canvas():
    """(fig, ax): the square scatter canvas of Lecture 10 (8 cm plot area, fixed margins)."""
    m = SCATTER_MARGINS_CM
    width = m["left"] + SCATTER_SIDE_CM + m["right"]
    height = m["bottom"] + SCATTER_SIDE_CM + m["top"]
    fig = new_figure_cm(width, height)
    return fig, add_panel(fig, width, height, m["left"], m["bottom"], SCATTER_SIDE_CM, SCATTER_SIDE_CM)


def set_std_axes(ax, labels: bool = True, fontsize: float = None) -> None:
    ax.set_xlim(*STD_LIMITS)
    ax.set_ylim(*STD_LIMITS)
    ax.set_aspect("equal")
    ax.set_xticks(STD_TICKS)
    ax.set_yticks(STD_TICKS)
    if labels:
        kw = {} if fontsize is None else dict(fontsize=fontsize)
        ax.set_xlabel(STD_LABELS[0], **kw)
        ax.set_ylabel(STD_LABELS[1], **kw)


def draw_points(ax, P: np.ndarray, labels: np.ndarray = None, **kwargs) -> None:
    """The observations: dark grey, or coloured by cluster (labels 0..K-1)."""
    style = {**POINT_KWARGS, **kwargs}
    if labels is None:
        ax.scatter(P[:, 0], P[:, 1], color=PC_POINT_COLOR, **style)
    else:
        ax.scatter(P[:, 0], P[:, 1], color=[CLUSTER_COLORS[k] for k in labels], **style)


def draw_centroids(ax, centroids: np.ndarray, **kwargs) -> None:
    """The centroids xbar_k: large squares in the cluster colour, black edge (NaN rows skipped)."""
    style = {**CENTROID_KWARGS, **kwargs}
    for k, centroid in enumerate(centroids):
        if not np.isnan(centroid).any():
            ax.scatter(*centroid, color=CLUSTER_COLORS[k], **style)


def draw_voronoi(ax, centroids: np.ndarray, limits=STD_LIMITS) -> None:
    """The boundaries between the cells of the nearest-centroid map: the parts of each perpendicular bisector where
    its two centroids are the nearest ones."""
    K = len(centroids)
    span = limits[1] - limits[0]
    for j in range(K):
        for k in range(j + 1, K):
            m = (centroids[j] + centroids[k]) / 2
            d = centroids[k] - centroids[j]
            u = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            t = np.linspace(-2 * span, 2 * span, 4001)
            pts = m + np.outer(t, u)
            dist = ((pts[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            ok = dist.min(axis=1) >= dist[:, j] - 1e-12
            pts = np.where(ok[:, None], pts, np.nan)
            ax.plot(pts[:, 0], pts[:, 1], color="#888888", lw=0.9, zorder=2)


# ----------------------------------------------------------------------
# Animations (the figure="animation" entries of L11_penguin_kmeans.py and L11_penguin_hierarchical.py)
# ----------------------------------------------------------------------
CAPTION_XY_CM = (0.15, 0.12)            # line 1: from the left edge of the figure, this far below its top edge


def ease(u: float) -> float:
    """Cubic ease-in-out (smoothstep): 0 -> 0, 1 -> 1, zero speed at both ends."""
    return u * u * (3.0 - 2.0 * u)


class LoopingPillowWriter(animation.PillowWriter):
    """matplotlib's PillowWriter (GIF), with the loop as an option: loop=False plays the GIF once."""

    def __init__(self, *args, loop: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop = loop

    def finish(self):
        extra = dict(loop=0) if self.loop else {}
        self._frames[0].save(self.outfile, save_all=True, append_images=self._frames[1:],
                             duration=int(1000 / self.fps), **extra)
