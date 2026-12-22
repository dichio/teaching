"""
Shared module (penguins, Lecture 11): the subsamples, the dendrogram
drawing and the scatter + dendrogram canvas of hierarchical clustering,
shared by scripts/L11_penguin_hierarchical.py (the steps, cut and linkage
figures, and the animation of the same 9 penguins as the steps build)
and checks/L11_check_clusters.py (the subsamples). Not a figure script.

    subsample(data, ...)        the 40-penguin subsample (numbered 1..40)
    steps_subset(P40, ...)      the 9 of the 40 of the steps build
    Tree, tree_of(L)            scipy's dendrogram coordinates (no_plot),
                                drawn here so that layers and colours are
                                under control
    link_order(L, tree)         the fusion index of each drawn link
    draw_tree, set_tree_axes    the links; the axes (leaves at 5, 15, 25,
                                ..., height from 0, y label "Height")
    zoom_limits, set_zoom_axes  a square, equal-aspect zoom on some points
    number_points, ring         point numbers; a ring around points
    pair_canvas()               the scatter (7.5 cm square) + dendrogram
                                (10 x 7.5 cm) canvas of the steps build
    groups_after(L, n, upto)    the groups after the first fusions
    group_outline, draw_group   a fused group on the scatter (a segment for
                                two points, the convex hull for more)

Subsamples: 40 penguins drawn without replacement with
np.random.default_rng([random_seed, n_subsample]), sorted by row (the
script stops if a species is missing; species is only checked, never
shown); the steps points: 9 of the 40 from
np.random.default_rng([random_seed, n_steps_points, t]), the first t = 0,
1, ... whose points are all at least min_distance (0.3) apart. The
defaults below are those of both scripts.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass

import numpy as np
from matplotlib.patches import Polygon
from scipy.cluster.hierarchy import dendrogram
from scipy.spatial import ConvexHull

from common.plot_style import new_figure_cm
from penguins.src.cluster_figures import STD_LABELS, add_panel
from penguins.src.data import SPECIES

RANDOM_SEED = 5122026            # every L11 script
N_SUBSAMPLE = 40                 # penguins of the reading and linkage figures
N_STEPS_POINTS = 9               # penguins of the steps figures and of the animation (drawn from the subsample)
STEPS_MIN_DISTANCE = 0.3         # the steps points at least this far apart (standardised units)
LINK_COLOR = "black"


# ----------------------------------------------------------------------
# Subsamples
# ----------------------------------------------------------------------
def subsample(data, n_subsample: int = N_SUBSAMPLE, random_seed: int = RANDOM_SEED) -> np.ndarray:
    """Rows of the 40-penguin subsample (sorted); point number = position + 1."""
    idx = np.sort(np.random.default_rng([random_seed, n_subsample]).choice(data.n, n_subsample, replace=False))
    missing = [s for s in SPECIES if not np.any(data.species[idx] == s)]
    if missing:
        raise SystemExit(f"the subsample lacks {missing}: change random_seed")
    return idx


def steps_subset(P40: np.ndarray, n_steps_points: int = N_STEPS_POINTS, random_seed: int = RANDOM_SEED,
                 min_distance: float = STEPS_MIN_DISTANCE) -> tuple:
    """
    (positions, t): the steps points, positions (0-based, in the subsample, sorted) drawn with
    np.random.default_rng([random_seed, n_steps_points, t]) for t = 0, 1, ...: the first draw whose points are all
    at least min_distance apart (so that every point and every fusion is visible on the scatter). With
    n_steps_points >= len(P40): the whole subsample, t = None.
    """
    n_subsample = len(P40)
    if n_steps_points >= n_subsample:
        return np.arange(n_subsample), None
    for t in range(10000):
        pos = np.sort(np.random.default_rng([random_seed, n_steps_points, t]).choice(
            n_subsample, n_steps_points, replace=False))
        P = P40[pos]
        d = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2))
        if d[np.triu_indices(len(P), 1)].min() >= min_distance:
            return pos, t
    raise SystemExit("no draw of the steps points is spread enough: lower steps_min_distance")


# ----------------------------------------------------------------------
# Dendrograms
# ----------------------------------------------------------------------
@dataclass
class Tree:
    icoord: list
    dcoord: list
    leaves: list            # leaf order (indices into the clustered rows)
    colors: list
    n: int


def tree_of(L: np.ndarray, link_color=None) -> Tree:
    kw = {} if link_color is None else dict(link_color_func=link_color)
    d = dendrogram(L, no_plot=True, **kw)
    return Tree(d["icoord"], d["dcoord"], d["leaves"], d["color_list"], len(L) + 1)


def link_order(L: np.ndarray, tree: Tree) -> list:
    """For each drawn link (icoord order), the fusion index in L (matched by height and children positions)."""
    n = tree.n
    pos = {leaf: 5.0 + 10.0 * i for i, leaf in enumerate(tree.leaves)}
    node_x, node_h = dict(pos), {leaf: 0.0 for leaf in pos}
    for f, (a, b, h, _) in enumerate(L):
        a, b = int(a), int(b)
        node_x[n + f] = (node_x[a] + node_x[b]) / 2
        node_h[n + f] = h
    lookup = {}
    for f, (a, b, h, _) in enumerate(L):
        xs = tuple(sorted((round(node_x[int(a)], 6), round(node_x[int(b)], 6))))
        lookup[(xs, round(float(h), 9))] = f
    out = []
    for xs, ys in zip(tree.icoord, tree.dcoord):
        key = (tuple(sorted((round(xs[0], 6), round(xs[3], 6)))), round(float(ys[1]), 9))
        out.append(lookup[key])
    return out


def draw_tree(ax, tree: Tree, colors=None, upto: int = None, order=None, lw: float = 1.0) -> None:
    """The dendrogram's links; colors: one per link (else black); upto: only fusions < upto (order: link_order)."""
    for i, (xs, ys) in enumerate(zip(tree.icoord, tree.dcoord)):
        if upto is not None and order[i] >= upto:
            continue
        ax.plot(xs, ys, color=colors[i] if colors else LINK_COLOR, lw=lw, solid_capstyle="butt", zorder=3)


def set_tree_axes(ax, tree: Tree, top: float, leaf_labels=None, fontsize: float = 8) -> None:
    ax.set_xlim(0, 10 * tree.n)
    ax.set_ylim(0, top)
    ax.spines["bottom"].set_visible(False)
    if leaf_labels is None:
        ax.set_xticks([])
    else:
        ax.set_xticks(5.0 + 10.0 * np.arange(tree.n))
        ax.set_xticklabels(leaf_labels, fontsize=fontsize, rotation=90)
        ax.tick_params(axis="x", length=0, pad=2)
    ax.set_ylabel("Height")


# ----------------------------------------------------------------------
# Scatter panels and the scatter + dendrogram canvas
# ----------------------------------------------------------------------
def zoom_limits(P: np.ndarray, pad: float) -> tuple:
    """Square limits around the points P with a margin pad (standardised units), for an equal-aspect panel."""
    lo, hi = P.min(axis=0) - pad, P.max(axis=0) + pad
    half = float((hi - lo).max()) / 2
    mid = (lo + hi) / 2
    return (mid[0] - half, mid[0] + half), (mid[1] - half, mid[1] + half)


def set_zoom_axes(ax, limits) -> None:
    (x0, x1), (y0, y1) = limits
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.set_xlabel(STD_LABELS[0])
    ax.set_ylabel(STD_LABELS[1])


def number_points(ax, P: np.ndarray, numbers, fontsize: float = 8) -> None:
    for (x, y), num in zip(P, numbers):
        ax.text(x + 0.06, y + 0.06, str(num), fontsize=fontsize, ha="left", va="bottom", color="#333333", zorder=6)


def ring(ax, points: np.ndarray, color, s: float = 150) -> None:
    ax.scatter(points[:, 0], points[:, 1], s=s, facecolor="none", edgecolor=color, linewidth=1.8, zorder=7)


# Scatter + dendrogram canvas (reading, steps, cut).
PAIR_SIDE_CM = 7.5
TREE_W_CM = 10.0
PAIR_MARGINS_CM = {"left": 2.0, "right": 0.3, "bottom": 1.7, "top": 0.4, "gap": 2.0}


def pair_canvas():
    m = PAIR_MARGINS_CM
    width = m["left"] + PAIR_SIDE_CM + m["gap"] + TREE_W_CM + m["right"]
    height = m["bottom"] + PAIR_SIDE_CM + m["top"]
    fig = new_figure_cm(width, height)
    ax_s = add_panel(fig, width, height, m["left"], m["bottom"], PAIR_SIDE_CM, PAIR_SIDE_CM)
    ax_t = add_panel(fig, width, height, m["left"] + PAIR_SIDE_CM + m["gap"], m["bottom"], TREE_W_CM, PAIR_SIDE_CM)
    return fig, ax_s, ax_t


def groups_after(L: np.ndarray, n: int, upto: int) -> dict:
    """The groups after the first `upto` fusions of L: {node id (scipy numbering): member rows}."""
    groups = {i: [i] for i in range(n)}
    for f in range(upto):
        a, b = int(L[f, 0]), int(L[f, 1])
        groups[n + f] = groups.pop(a) + groups.pop(b)
    return groups


def group_outline(P: np.ndarray) -> np.ndarray:
    """The outline of a group of 3 or more points: its convex hull (vertices in order); collinear points: a segment
    through them."""
    try:
        return P[ConvexHull(P).vertices]
    except Exception:                          # collinear points: a segment through them
        return P[np.argsort(P[:, 0])]


def draw_group(ax, P: np.ndarray, alpha: float = None) -> None:
    """A fused group on the scatter: nothing for one point, a grey segment for two, the grey convex hull for more
    (alpha: its opacity, None = opaque; the animation fades groups in and out)."""
    if len(P) == 2:
        ax.plot(*P.T, color="#888888", lw=2.0, zorder=2, solid_capstyle="round", alpha=alpha)
    elif len(P) >= 3:
        ax.add_patch(Polygon(group_outline(P), closed=True, facecolor="#DDDDDD", edgecolor="#888888", lw=1.5,
                             zorder=1, joinstyle="round", alpha=alpha))
