"""
Lecture 11 (Clustering), slides 32-37: agglomerative clustering as in ISL
12.4.2 on the penguins, bill length (x) and flipper length (y),
standardised, Euclidean distance, the three species pooled (species is NOT
used: clustering is unsupervised, and no figure here shows it). The
animations of slides 32-34 are the entries figure="animation".

Slide figures (the default FIGURE_SET makes these, all _minimal: no text,
same canvas as the full version, the point numbers and leaf labels going
too; tick marks stay; results/, PDF or GIF, with a report per family):
    L11_penguin_hierarchical_anim_points_minimal.gif  slide 32 (the
                     algorithm slide): anim_show_tree = False, the
                     scatter panel alone; with its still
                     _anim_points_still_minimal.pdf (not placed) and report
                     _anim_points_minimal.txt
    L11_penguin_hierarchical_anim_minimal.gif  slide 33: the animation of the
                     8 merges of the 9 penguins of the steps build, the
                     scatter and the dendrogram (GIF, Pillow writer, 20
                     frames/s, loops); report _anim_minimal.txt (settings,
                     merges, timeline, frames, duration, size)
    L11_penguin_hierarchical_anim_still_minimal.pdf  slides 33, 34: its last
                     frame, the same file as the layer steps-8
    L11_penguin_hierarchical_steps-<s>_minimal  slide 34, layers s = 0..7
                     (ISL Fig. 12.13): the first fusions of complete linkage
                     on a sub-subsample of 9 of the 40 penguins of the
                     subsample: s = 0 (no fusion) .. 8 (all fused); left the
                     points with each fused group joined (a segment for two,
                     the convex hull for more), right the dendrogram growing,
                     on its final axes. Layer 8 is not placed (it is
                     byte-identical to the placed still of the animation,
                     L11_penguin_hierarchical_anim_still_minimal)
    L11_penguin_hierarchical_cut-k2_minimal, cut-k3_minimal  slides 35, 36:
                     ALL 342 penguins, complete linkage: the dendrogram without
                     leaf labels, and next to it the scatter; the cut line for
                     K = 2 or 3, the branches below it and the points coloured
                     by cluster; the report gives the height window of each
                     K = 2..5. Layer cut-base (grey, no cut) is not placed
    L11_penguin_hierarchical_linkage_full_black_minimal  slide 37: complete,
                     average, single and centroid linkage on ALL 342 penguins,
                     2 x 2, no leaf labels, own height scales, every link
                     black, no cut line (linkage_full_colour = False)
Not on the slides (commented FIGURE_SET entries; minimal = False
gives the full versions):
    L11_penguin_hierarchical_reading-<layer>  (ISL Fig. 12.12) left the 40
                     penguins of the subsample, numbered 1..40, right their
                     complete-linkage dendrogram. Layers: base (no numbers);
                     a-low (two penguins fused low: similar, ringed and
                     numbered in both panels); b-high (two penguins ADJACENT
                     in the leaf order but fused at the top: not similar,
                     ringed and numbered in the dendrogram); c-scatter (the
                     same pair ringed and numbered on the scatter: far
                     apart). Only these four penguins are numbered, at the
                     tick-label size;
                     leaf_labels = "all" numbers every penguin on both panels
    L11_penguin_hierarchical_linkage  (ISL Fig. 12.14) the four linkages on
                     the 40-penguin subsample: four dendrograms, own scales,
                     y label "Height", no leaf labels (leaf_labels = "all"
                     adds them)
    L11_penguin_hierarchical_linkage_cuts  the K = 3 cut of each linkage on
                     all 342 penguins, as four scatters
    L11_penguin_hierarchical_linkage_full  linkage_full_black with each tree coloured by its own
                     K = 3 cut, with the cluster numbers and colours of
                     linkage_cuts (links inside a cluster in its colour, the
                     links above black) and the cut drawn dashed as in cut-k3
                     (the slide 37 caption describes this version; the slide
                     shows the black one)
    L11_penguin_hierarchical_steps-<s>-n40  n_steps_points = 40: the steps on
                     the whole subsample (crowded)
    L11_penguin_hierarchical_anim.gif, _anim_points.gif  the full animations
                     (minimal = False), with the captions, + _still.pdf (plus
                     the caption) and .txt
    L11_penguin_hierarchical_steps_grid.pdf  anim_also_grid = True (full
                     version only): a handout figure, the 9 dendrogram states
                     (start, merges 1..8) as a 3 x 3 grid, each panel titled
                     like the caption, shared y axis "Height"; report
                     L11_penguin_hierarchical_steps_grid.txt
    L11_penguin_hierarchical_anim.mp4  only with anim_also_mp4 = True and
                     ffmpeg installed (H.264, -preset veryfast)
    Animation stems with options: anim_style = "discrete" adds _discrete,
    anim_show_farthest_pair _farthest, anim_show_height_guide = False
    _noguide, anim_show_tree = False _points.

Data: penguins/src/cluster_figures.py load_data() (n = 342, bill and flipper
length standardised with 1/n). Subsample (penguins/src/hierarchy.py
subsample(), steps_subset()): 40 penguins drawn without replacement
with np.random.default_rng([random_seed, n_subsample]), sorted by row and
numbered 1..40 in that order; the script stops if a species is missing
(species only checked, never shown). Sub-subsample for the steps: 9 of the
40 from np.random.default_rng([random_seed, n_steps_points, t]), the first
t = 0, 1, ... whose 9 points are all at least steps_min_distance (0.3)
apart, so that every point and every fusion can be seen (Config
n_steps_points = 40 makes the steps on the whole subsample).

Method: scipy.cluster.hierarchy.linkage (Euclidean distance; complete,
average, single, centroid), fcluster(criterion="maxclust") for the K-cluster
cuts, dendrogram(no_plot=True) for the leaf order and the drawing
coordinates (drawn here, so that layers and colours are under control).
Clusters numbered C_1, C_2, ... by centroid flipper length, then bill
length (penguins/src/cluster_figures.py), with the colours of the K-means figures
(common/plot_style.py CLUSTER_COLORS); the numbers of different K or
linkages need not correspond. Cut height: any height strictly between the
fusion that leaves K clusters and the next one gives K clusters
(penguins/src/clustering.py cut_heights); the line is drawn at the midpoint.
linkage_full places each K = 3 cut as fcluster(maxclust) does, which also
holds with inversions (centroid): fcluster keeps the largest sub-trees whose
highest fusion (anywhere inside them) is at most a threshold t, so the cut
lies between low = the highest fusion inside the three clusters and high =
the lowest "highest fusion" of a sub-tree that spans two clusters; the line
is drawn at the midpoint (for a monotone tree this is cut_heights). In
the report: the first three fusions of the 9-point set recomputed by brute
force (all pairwise complete-linkage distances between the current groups)
and compared with scipy; the pairs of the reading figure; the cut heights;
the cluster sizes per linkage; inversions (a fusion lower than the one
before it, possible with centroid linkage).

Pair rules (reading): a-low, among the fusions of two single penguins, the
lowest whose two penguins are at least min_visible_distance apart (so the
pair is visible on the scatter); b-high, the two adjacent leaves on either
side of the top split (fused at the largest height).

Layout: scatter panels square with axes -3..3 (reading and steps: zoomed
on their points), equal aspect; dendrograms with the leaves at 5, 15, 25, ... (scipy)
and the height from 0. Fixed canvases per family, so the layers overlay.
The subsamples and the steps drawing (pair_canvas(), groups_after(),
draw_group(), draw_tree(), ...) are in penguins/src/hierarchy.py (shared
with penguins/checks/L11_check_clusters.py).

Animation (figure="animation", the anim_* settings of the Config): the 9
penguins of the steps build (the subsample and sub-subsample with the
defaults N_SUBSAMPLE = 40, N_STEPS_POINTS = 9, STEPS_MIN_DISTANCE = 0.3 of
penguins/src/hierarchy.py, whatever n_subsample and n_steps_points say),
on the steps canvas, 21.8 x 9.6 cm (scatter 7.5 cm square, dendrogram
10 x 7.5 cm, on its FINAL axes, the leaves already in their final order
and numbered, y label "Height"). Nothing moves between frames; things are
only added. Phases, each with a one-line caption at the top of the canvas
(10 pt, 0.12 cm below the top edge as the K-means GIF, but starting 0.1 cm
right of the scatter's y axis; a caption that would reach the dendrogram's
tick labels, merge 8 only, is broken before "height"):
    start   "Start: each penguin is its own cluster" (no links, no groups)
    merge s "Merge s: A + B, height h" for s = 1..8: A and B the two groups
            fused, by point number (a group in braces, numbers sorted), h
            to 2 decimals. anim_caption_order = "size" (default): the
            smaller group first, ties by the smaller number; "number": the
            group with the smallest point number first. The last merge
            reads "Merge 8: the last two clusters, height 3.87"
            (anim_last_merge_label; "" lists the groups)
    end     "One cluster: 9 penguins, 8 merges"
Motion of merge s (anim_style "smooth", the default): select
(anim_select_s = 0.4 s) the two clusters about to merge are highlighted in
anim_highlight_color (oxblood #8C2F3A, the colour of the reading rings):
a single penguin gets a ring, a pair its segment drawn thicker, a larger
group its hull outline drawn thicker; on the dendrogram a single leaf gets
a ring, a group its sub-tree drawn in the same colour
(anim_show_farthest_pair = True also draws, dashed, the farthest pair, the
pair whose distance is the complete-linkage height); grow (anim_grow_s =
0.6 s, cubic ease-in-out 3u^2 - 2u^3 as the K-means GIF) the two legs of
the new link rise to the fusion height, then the bar appears; meanwhile
the new group fades in on the scatter and the two old ones fade out; with
the bar a thin dashed guide appears across the dendrogram at the fusion
height (anim_show_height_guide); hold (anim_hold_s = 1 s) the newest link
stays thicker (anim_newest_lw) until the next merge grows. The start is
held anim_start_hold_s = 1.5 s, the end (= the steps-8 layer)
anim_final_hold_s = 3 s; the GIF loops. anim_style "discrete": the 9
static layers steps-0 .. steps-8 with their captions, each held
anim_discrete_hold_s = 1.5 s, then the end caption. The GIF stores a held
picture once, with a long duration (Pillow merges identical consecutive
frames). anim_show_tree = False (the _points GIF): the same timeline,
frames and colours, the scatter panel drawn exactly as in the full GIF but
alone, 9.8 x 10.4 cm, a 1.2 cm band above it for the caption (at the
K-means GIF's position); no dendrogram, and the merge captions say
"dissimilarity" instead of "height". Pixels: the canvas at anim_dpi
(default 300 -> 2574 x 1133 px). GIF writer and
easing: penguins/src/cluster_figures.py (LoopingPillowWriter, ease,
CAPTION_XY_CM, shared with L11_penguin_kmeans.py).

Output: results/<stem>.pdf and one report per family,
L11_penguin_hierarchical_<family>_minimal.txt (without _minimal for the full
versions); the animations <stem>.gif, <stem>_still.pdf and <stem>.txt.

Randomness: the subsample and the sub-subsample only (seeds above);
random_seed = 5122026. The animations draw them again from the same seeds
(fresh generators, as before the merge).

Notation (ISL 12.4.2): the height of a fusion is the dissimilarity between
the two groups fused (complete: the largest pairwise distance; average: the
mean; single: the smallest; centroid: the distance between the centroids).

Run: python materials/penguins/scripts/L11_penguin_hierarchical.py (about
1 min, nearly all of it the two GIFs; 3 min with every figure).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import shutil
import sys
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator
from PIL import Image
from scipy.cluster.hierarchy import linkage

# Make materials/ importable (for common/ and penguins/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penguins.src.clustering import cut_heights  # noqa: E402
from common.data_io import Report  # noqa: E402
from common.plot_style import (  # noqa: E402
    CLUSTER_COLOR_NAMES, CLUSTER_COLORS, CM, PC_ERROR_COLOR, TICK_FONTSIZE, apply_style, new_figure_cm, save_pdf,
    strip_text,
)
from penguins.src.cluster_figures import (  # noqa: E402
    CAPTION_XY_CM, STD_LABELS, LoopingPillowWriter, add_panel, draw_points, ease, hierarchical_labels, load_data,
    set_std_axes,
)
from penguins.src.hierarchy import (  # noqa: E402
    LINK_COLOR, N_STEPS_POINTS, N_SUBSAMPLE, PAIR_MARGINS_CM, PAIR_SIDE_CM, RANDOM_SEED, STEPS_MIN_DISTANCE, Tree,
    draw_group, draw_tree, group_outline, groups_after, link_order, number_points, pair_canvas, ring, set_tree_axes,
    set_zoom_axes, steps_subset, subsample, tree_of, zoom_limits,
)
from penguins.src.data import RESULTS_DIR, SPECIES  # noqa: E402

PREFIX = "L11_penguin_hierarchical"
LINKAGES = ("complete", "average", "single", "centroid")


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    n_subsample: int = N_SUBSAMPLE       # 40, penguins of the reading and linkage figures
    n_steps_points: int = N_STEPS_POINTS  # 9, penguins of the steps figure (drawn from the subsample)
    steps_min_distance: float = STEPS_MIN_DISTANCE   # 0.3, steps: the points at least this far apart (standardised)
    random_seed: int = RANDOM_SEED       # 5122026, the subsample and the sub-subsample
    cut_ks: tuple = (2, 3)               # the cut layers
    min_visible_distance: float = 0.2    # reading, pair a-low: at least this far apart (standardised units)
    leaf_labels: str = "highlighted"     # reading and linkage: "highlighted" (only the four penguins of the
                                         # reading pairs; none on linkage) or "all" (every number)
    window_ks: tuple = (2, 3, 4, 5)      # cut report: the height window of each K
    linkage_full_colour: bool = True     # linkage_full: trees coloured by the K = 3 cut, cut line (False: black)
    # The animations (figure="animation"; random_seed and minimal as here):
    anim_style: str = "smooth"           # "smooth" (select, grow, hold) or "discrete" (the static layers, one each)
    anim_show_tree: bool = True          # False: the scatter alone (_points; its own canvas, a band above it for the
                                         # caption; "dissimilarity" instead of "height" in the captions)
    anim_caption_order: str = "size"     # merge captions: "size" (smaller group first) or "number" (smallest number)
    anim_last_merge_label: str = "the last two clusters"   # the last merge's caption names no groups ("": list them)
    anim_show_height_guide: bool = True  # a thin dashed line at the fusion height, from the bar to the next merge
    anim_show_farthest_pair: bool = False   # select: the farthest pair of the two clusters, dashed (sets the height)
    anim_fps: int = 20                   # frames per second of the GIF (and of the MP4)
    anim_start_hold_s: float = 1.5       # hold on the start (no merge)
    anim_select_s: float = 0.4           # each merge: the two clusters highlighted
    anim_grow_s: float = 0.6             # each merge: the legs rise, the bar appears (cubic ease-in-out)
    anim_hold_s: float = 1.0             # each merge: hold, newest link thicker
    anim_discrete_hold_s: float = 1.5    # anim_style "discrete": hold of each layer
    anim_final_hold_s: float = 3.0       # hold on the end (one cluster)
    anim_loop: bool = True               # the GIF loops
    anim_dpi: int = 300                  # pixels per inch (21.8 x 9.6 cm -> 2574 x 1133 px)
    anim_caption_fontsize: float = 10.0  # the caption, top-left corner (as the K-means GIF)
    anim_highlight_color: str = PC_ERROR_COLOR   # oxblood #8C2F3A, the reading rings
    anim_link_lw: float = 1.5            # the links (as the steps build)
    anim_newest_lw: float = 2.6          # the growing and the newest link
    anim_also_grid: bool = False         # the handout grid (full version only, minimal = False)
    anim_also_mp4: bool = False          # also an MP4 (H.264, -preset veryfast), if ffmpeg is installed
    anim_max_gif_mb: float = 5.0         # report a warning if the GIF is larger
    minimal: bool = True                # True: no text at all; <stem>_minimal.pdf
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One family of figures per entry, each overriding CONFIG ("figure" is not a Config field).
# The defaults make exactly the figures of the Lecture 11 slides (all _minimal).
FIGURE_SET = [
    dict(figure="steps"),                                     # slide 34 (layers 0..7; 8 = the animation's still)
    dict(figure="cut"),                                       # slides 35-36 (k2, k3; cut-base is not placed)
    dict(figure="linkage_full", linkage_full_colour=False),   # linkage_full_black, slide 37
    dict(figure="animation"),                                 # slide 33 (the GIF; its still on slides 33-34)
    dict(figure="animation", anim_show_tree=False),           # _points, slide 32
    # Not on the slides:
    # dict(figure="reading"),
    # dict(figure="linkage"),
    # dict(figure="linkage_cuts"),
    # dict(figure="linkage_full"),                      # coloured by the K = 3 cut, with the cut line
    # dict(figure="steps", n_steps_points=40),          # the steps on all 40 (crowded: see the report)
    # *[dict(figure=f, minimal=False) for f in ("reading", "steps", "cut", "linkage", "linkage_cuts",
    #                                           "linkage_full")],   # the full versions (with text)
    # The animations, full versions:
    # dict(figure="animation", minimal=False, anim_also_grid=True),              # the full GIF, still and handout grid
    # dict(figure="animation", minimal=False, anim_show_tree=False),             # _points, full
    # dict(figure="animation", minimal=False, anim_style="discrete"),            # one picture per merge
    # dict(figure="animation", minimal=False, anim_show_farthest_pair=True),  # to judge
]

RING_A = "black"              # reading: the pair fused low
RING_B = PC_ERROR_COLOR       # reading: the adjacent pair fused high
CUT_LINE_KWARGS = dict(color="black", lw=1.2, ls="--", zorder=4)   # the K-cluster cut (cut-k2, cut-k3, linkage_full)
FULL_LINK_LW = 0.6            # linkage_full: the links of the 342-leaf trees


# ----------------------------------------------------------------------
# Data, subsamples, clusters
# ----------------------------------------------------------------------
def maxclust_cut(L: np.ndarray, labels: np.ndarray) -> tuple:
    """
    (low, high, node_cluster) of a flat cut made by fcluster(criterion="maxclust"): node_cluster[node] is the
    cluster of every leaf under the node (scipy node ids), or -1 if they differ; the clusters are sub-trees, and any
    threshold t with low <= t < high on the highest fusion inside a sub-tree gives them (low = the highest fusion
    inside a cluster, high = the smallest such maximum over the sub-trees that span two clusters). Holds with
    inversions; for a monotone tree (low, high) = cut_heights().
    """
    n = len(L) + 1
    node_cluster = {i: int(labels[i]) for i in range(n)}
    highest = {i: 0.0 for i in range(n)}                       # the highest fusion inside the sub-tree of a node
    for f, (a, b, h, _) in enumerate(L):
        a, b = int(a), int(b)
        ca, cb = node_cluster[a], node_cluster[b]
        node_cluster[n + f] = ca if ca == cb else -1
        highest[n + f] = max(float(h), highest[a], highest[b])
    inside = [highest[k] for k, c in node_cluster.items() if c >= 0]
    spanning = [highest[k] for k, c in node_cluster.items() if c < 0]
    return max(inside), min(spanning), node_cluster


def inversions(L: np.ndarray) -> list:
    """(fusion number from 1, height before, height) where a fusion is lower than the previous one."""
    h = L[:, 2]
    return [(i + 1, float(h[i - 1]), float(h[i])) for i in range(1, len(h)) if h[i] < h[i - 1] - 1e-12]


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
LABEL_FONTSIZE_PT = TICK_FONTSIZE    # reading, leaf_labels "highlighted": the numbers, as large as the tick labels


def label_pair_points(ax, P: np.ndarray, pair, numbers, color) -> None:
    """The numbers of the two penguins of a pair next to their points, each on the side away from the other."""
    i, j = pair[0], pair[1]
    for a, b in ((i, j), (j, i)):
        away = P[a] - P[b]
        away = away / np.linalg.norm(away)
        x, y = P[a] + 0.16 * away
        ax.text(x, y, str(numbers[a]), fontsize=LABEL_FONTSIZE_PT, color=color, zorder=8,
                ha="left" if away[0] >= 0 else "right", va="bottom" if away[1] >= 0 else "top")


def label_pair_leaves(ax, leaf_x: dict, pair, numbers, color) -> None:
    """The numbers of two adjacent leaves under them, horizontal: the left one ending at its leaf, the right one
    starting at its leaf, so that they do not overlap (leaves are 2.5 mm apart)."""
    i, j = sorted(pair[:2], key=lambda leaf: leaf_x[leaf])
    for leaf, ha in ((i, "right"), (j, "left")):
        ax.text(leaf_x[leaf], -0.03, str(numbers[leaf]), transform=ax.get_xaxis_transform(), fontsize=LABEL_FONTSIZE_PT,
                color=color, ha=ha, va="top", zorder=8, clip_on=False)


def figure_reading(P40, numbers, L, tree, top, layer: str, pair_a, pair_b, cfg: Config):
    """
    Layers: base; a-low (pair a ringed and numbered in both panels); b-high (pair b ringed and numbered on the
    dendrogram); c-scatter (pair b ringed and numbered on the scatter). leaf_labels = "all": every number on both
    panels, the pairs ringed only.
    """
    fig, ax_s, ax_t = pair_canvas()
    draw_points(ax_s, P40, s=22)
    every = cfg.leaf_labels == "all"
    if every:
        number_points(ax_s, P40, numbers)
    set_zoom_axes(ax_s, zoom_limits(P40, 0.3))
    draw_tree(ax_t, tree)
    set_tree_axes(ax_t, tree, top, [numbers[i] for i in tree.leaves] if every else None)
    leaf_x = {leaf: 5.0 + 10.0 * i for i, leaf in enumerate(tree.leaves)}
    stage = ("base", "a-low", "b-high", "c-scatter").index(layer)
    for k, (pair, color) in enumerate(((pair_a, RING_A), (pair_b, RING_B))):
        if stage < k + 1:
            continue
        i, j, h = pair
        ax_t.scatter([leaf_x[i], leaf_x[j]], [0, 0], s=70, facecolor="none", edgecolor=color, linewidth=1.8,
                     zorder=6, clip_on=False)
        ax_t.axhline(h, color=color, lw=1.0, ls=(0, (4, 2)), zorder=2)
        if not every:
            label_pair_leaves(ax_t, leaf_x, pair, numbers, color)
        if k == 0 or stage >= 3:
            ring(ax_s, P40[[i, j]], color)
            if not every:
                label_pair_points(ax_s, P40, pair, numbers, color)
    return fig


def figure_steps(P9, numbers9, L, tree, top, upto: int, limits):
    fig, ax_s, ax_t = pair_canvas()
    for members in groups_after(L, len(P9), upto).values():
        draw_group(ax_s, P9[members])
    draw_points(ax_s, P9, s=40)
    number_points(ax_s, P9, numbers9, fontsize=11)
    set_zoom_axes(ax_s, limits)
    order = link_order(L, tree)
    draw_tree(ax_t, tree, upto=upto, order=order, lw=1.5)
    set_tree_axes(ax_t, tree, top, [numbers9[i] for i in tree.leaves], fontsize=11)
    ax_t.tick_params(axis="x", rotation=0)
    return fig


def figure_cut(P, L, tree_colors, top, labels, height, K):
    fig, ax_s, ax_t = pair_canvas()
    tree, colors = tree_colors
    draw_tree(ax_t, tree, colors=colors, lw=0.8)
    set_tree_axes(ax_t, tree, top)
    if height is not None:
        ax_t.axhline(height, **CUT_LINE_KWARGS)
    draw_points(ax_s, P, labels)
    set_std_axes(ax_s)
    return fig


TREE4_W_CM, TREE4_H_CM = 8.5, 5.0
TREE4_MARGINS_CM = {"left": 1.6, "right": 0.3, "bottom": 0.8, "top": 0.8, "gap_x": 1.6, "gap_y": 1.6}


def figure_linkage(trees: dict, numbers, cfg: Config, colors: dict = None, cuts: dict = None, lw: float = 0.9,
                   round_ticks: bool = False):
    """
    The four dendrograms, 2 x 2, trees[name] = (tree, top). linkage_full also passes colors[name] (one per link),
    cuts[name] (the height of the dashed cut line), lw and round_ticks; numbers None: no leaf labels.
    """
    m, w, h = TREE4_MARGINS_CM, TREE4_W_CM, TREE4_H_CM
    width = m["left"] + 2 * w + m["gap_x"] + m["right"]
    height = m["bottom"] + 2 * h + m["gap_y"] + m["top"]
    fig = new_figure_cm(width, height)
    for i, name in enumerate(LINKAGES):
        row, col = divmod(i, 2)
        ax = add_panel(fig, width, height, m["left"] + col * (w + m["gap_x"]),
                       m["bottom"] + (1 - row) * (h + m["gap_y"]), w, h)
        tree, top = trees[name]
        draw_tree(ax, tree, colors=colors[name] if colors else None, lw=lw)
        if cuts:
            ax.axhline(cuts[name], **CUT_LINE_KWARGS)
        if round_ticks:
            # at most 4 round ticks (single linkage: 0, 0.5, 1 rather than 0.00 .. 1.25, whose wide labels push
            # "Height" off the canvas)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        labelled = numbers is not None and cfg.leaf_labels == "all"
        set_tree_axes(ax, tree, top, [numbers[j] for j in tree.leaves] if labelled else None, fontsize=6)
        ax.tick_params(axis="y", labelsize=11)
        ax.set_ylabel("Height", fontsize=13)
        ax.set_title(f"{name} linkage", fontsize=13, loc="left")
    return fig


CUT4_SIDE_CM = 5.0
SMALL_CLUSTER = 5            # linkage_cuts: clusters with fewer penguins are drawn larger
CUT4_MARGINS_CM = {"left": 1.4, "right": 0.3, "bottom": 1.3, "top": 0.8, "gap_x": 0.5, "gap_y": 1.0}


def figure_linkage_cuts(P, labels_by: dict):
    m, side = CUT4_MARGINS_CM, CUT4_SIDE_CM
    width = m["left"] + 2 * side + m["gap_x"] + m["right"]
    height = m["bottom"] + 2 * side + m["gap_y"] + m["top"]
    fig = new_figure_cm(width, height)
    for i, name in enumerate(LINKAGES):
        row, col = divmod(i, 2)
        ax = add_panel(fig, width, height, m["left"] + col * (side + m["gap_x"]),
                       m["bottom"] + (1 - row) * (side + m["gap_y"]), side, side)
        labels = labels_by[name]
        draw_points(ax, P, labels, s=8, linewidth=0.2)
        small = np.isin(labels, np.flatnonzero(np.bincount(labels) < SMALL_CLUSTER))
        if small.any():                                  # tiny clusters (singletons): larger, black edge
            draw_points(ax, P[small], labels[small], s=40, edgecolor="black", linewidth=0.8, zorder=5)
        set_std_axes(ax, labels=False)
        ax.tick_params(labelsize=11)
        if col:
            ax.tick_params(labelleft=False)
        if row == 0:
            ax.tick_params(labelbottom=False)
        sizes = np.bincount(labels).tolist()
        ax.set_title(f"{name}: {', '.join(str(v) for v in sizes)}", fontsize=12, loc="left")
    fig.text((m["left"] + side + m["gap_x"] / 2) / width, 0.25 / height, STD_LABELS[0], ha="center", va="bottom",
             fontsize=13)
    fig.text(0.2 / width, (m["bottom"] + side + m["gap_y"] / 2) / height, STD_LABELS[1], rotation=90, ha="left",
             va="center", fontsize=13)
    return fig


# ----------------------------------------------------------------------
# Report pieces
# ----------------------------------------------------------------------
def brute_force_complete(P: np.ndarray, n_fusions: int) -> list:
    """The first fusions of complete linkage, recomputed from all pairwise distances: [(members a, members b, h)]."""
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2))
    groups = [[i] for i in range(len(P))]
    out = []
    for _ in range(n_fusions):
        best = None
        for (ia, a), (ib, b) in combinations(enumerate(groups), 2):
            h = D[np.ix_(a, b)].max()
            if best is None or h < best[0]:
                best = (h, ia, ib)
        h, ia, ib = best
        out.append((sorted(groups[ia]), sorted(groups[ib]), float(h)))
        merged = groups[ia] + groups[ib]
        groups = [g for k, g in enumerate(groups) if k not in (ia, ib)] + [merged]
    return out


def scipy_members(L: np.ndarray, n: int, n_fusions: int) -> list:
    members = {i: [i] for i in range(n)}
    out = []
    for f in range(n_fusions):
        a, b, h = int(L[f, 0]), int(L[f, 1]), float(L[f, 2])
        out.append((sorted(members[a]), sorted(members[b]), h))
        members[n + f] = members[a] + members[b]
    return out


def choose_pairs(P40: np.ndarray, L: np.ndarray, tree: Tree, cfg: Config) -> tuple:
    n = len(P40)
    pair_a = None
    for a, b, h, _ in L:
        a, b = int(a), int(b)
        if a < n and b < n and np.linalg.norm(P40[a] - P40[b]) >= cfg.min_visible_distance:
            pair_a = (a, b, float(h))
            break
    top_left = int(L[-1, 0])
    size_left = 1 if top_left < n else int(L[top_left - n, 3])
    i, j = tree.leaves[size_left - 1], tree.leaves[size_left]
    pair_b = (i, j, float(L[-1, 2]))
    return pair_a, pair_b


def sizes_text(labels) -> str:
    return ", ".join(f"C_{k + 1} {v}" for k, v in enumerate(np.bincount(labels)))


def species_counts(species) -> str:
    return ", ".join(f"{s} {int(np.sum(species == s))}" for s in SPECIES)


# ----------------------------------------------------------------------
# The animation (figure="animation")
# ----------------------------------------------------------------------
CAPTION_INDENT_CM = 0.1                # the caption starts this far right of the scatter's y axis (clear of the spine)
SCATTER_ONLY_TOP_CM = 1.2              # show_tree = False: the band above the plot area (up to 2 caption lines)
CAPTION_CLEARANCE_CM = 0.8             # the caption ends at least this far left of the dendrogram (its tick labels)
GUIDE_KWARGS = dict(color="#666666", lw=0.8, ls=(0, (4, 3)), zorder=2)
FARTHEST_KWARGS = dict(lw=1.4, ls=(0, (3, 2)), zorder=6)


# ----------------------------------------------------------------------
# The steps data and the merges
# ----------------------------------------------------------------------
@dataclass
class Steps:
    P: np.ndarray          # 9 x 2, standardised
    numbers: list          # their numbers in the 40-penguin subsample
    draw: int              # t of the sub-subsample draw
    L: np.ndarray          # scipy linkage matrix (complete)
    tree: object           # Tree (penguins/src/hierarchy.py)
    order: list            # for each drawn link, its fusion index
    top: float             # dendrogram y limit
    limits: tuple          # scatter limits
    merges: list           # one dict per fusion (see merge_info)


def load_steps(cfg: Config) -> Steps:
    """The 9 penguins, their linkage and tree, exactly as the steps figures of L11_penguin_hierarchical.py."""
    data, _ = load_data()
    P40 = data.Z[subsample(data, N_SUBSAMPLE, cfg.random_seed)]
    sub, draw = steps_subset(P40, N_STEPS_POINTS, cfg.random_seed, STEPS_MIN_DISTANCE)
    P = P40[sub]
    numbers = [int(i) + 1 for i in sub]
    L = linkage(P, "complete")
    tree = tree_of(L)
    order = link_order(L, tree)
    steps = Steps(P, numbers, draw, L, tree, order, float(L[-1, 2]) * 1.05, zoom_limits(P, 0.35), [])
    if cfg.anim_caption_order not in ("size", "number"):
        raise SystemExit(f"caption_order must be 'size' or 'number', not {cfg.anim_caption_order!r}")
    steps.merges = [merge_info(steps, f, cfg.anim_caption_order) for f in range(len(L))]
    return steps


def group_text(members: list, numbers: list) -> str:
    nums = sorted(numbers[i] for i in members)
    return str(nums[0]) if len(nums) == 1 else "{" + ", ".join(str(v) for v in nums) + "}"


def merge_info(st: Steps, f: int, order: str = "size") -> dict:
    """Fusion f (0-based): its children (node ids, members), height, drawn link, farthest pair, caption text
    (order: Config.caption_order, which group is named first)."""
    n = len(st.P)
    before = groups_after(st.L, n, f)
    a, b, h = int(st.L[f, 0]), int(st.L[f, 1]), float(st.L[f, 2])
    first = lambda m: min(st.numbers[i] for i in m)
    A, B = sorted((before[a], before[b]), key=(lambda m: (len(m), first(m))) if order == "size" else first)
    D = np.sqrt(((st.P[A][:, None, :] - st.P[B][None, :, :]) ** 2).sum(axis=2))
    i, j = np.unravel_index(np.argmax(D), D.shape)
    return dict(f=f, children=(a, b), A=A, B=B, height=h, link=st.order.index(f), node=n + f,
                farthest=(A[i], B[j], float(D[i, j])),
                label=f"{group_text(A, st.numbers)} + {group_text(B, st.numbers)}")


def subtree_fusions(L: np.ndarray, node: int, n: int) -> set:
    """The fusion indices inside the sub-tree of a node (empty for a leaf)."""
    if node < n:
        return set()
    f = node - n
    return {f} | subtree_fusions(L, int(L[f, 0]), n) | subtree_fusions(L, int(L[f, 1]), n)


def height_word(cfg: Config) -> str:
    """The word for a fusion height in the captions: "height" next to the dendrogram, "dissimilarity" without it."""
    return "height" if cfg.anim_show_tree else "dissimilarity"


def caption_of(kind: str, st: Steps, m: int = 0, word: str = "height", last: str = "") -> str:
    """The caption of a phase; last: Config.last_merge_label, which replaces the groups of the last merge."""
    n = len(st.P)
    if kind == "start":
        return "Start: each penguin is its own cluster"
    if kind == "end":
        return f"One cluster: {n} penguins, {n - 1} merges"
    mg = st.merges[m - 1]
    label = (last or mg["label"]) if m == len(st.merges) else mg["label"]
    return f"Merge {m}: {label}, {word} {mg['height']:.2f}"


# ----------------------------------------------------------------------
# Timeline
# ----------------------------------------------------------------------
def animation_timeline(st: Steps, cfg: Config) -> list:
    """
    One dict per video frame: kind ("start", "select", "grow", "hold", "end"; "state" in style "discrete"), m (the
    merge in progress, 1..8; for "state" the number of merges shown), e (grow progress after easing, 0..1), caption.
    """
    n_frames = lambda seconds: max(1, int(round(seconds * cfg.anim_fps)))
    n_merges = len(st.L)
    word = height_word(cfg)
    frames = []
    if cfg.anim_style == "discrete":
        for s in range(n_merges + 1):
            kind = "start" if s == 0 else "merge"
            frames += [dict(kind="state", m=s, e=1.0, caption=caption_of(kind, st, s, word, cfg.anim_last_merge_label))
                       ] * n_frames(cfg.anim_discrete_hold_s)
    else:
        frames += [dict(kind="start", m=0, e=0.0, caption=caption_of("start", st))] * n_frames(cfg.anim_start_hold_s)
        for m in range(1, n_merges + 1):
            cap = caption_of("merge", st, m, word, cfg.anim_last_merge_label)
            frames += [dict(kind="select", m=m, e=0.0, caption=cap)] * n_frames(cfg.anim_select_s)
            steps = n_frames(cfg.anim_grow_s)
            frames += [dict(kind="grow", m=m, e=ease(i / steps), caption=cap) for i in range(1, steps + 1)]
            frames += [dict(kind="hold", m=m, e=1.0, caption=cap)] * n_frames(cfg.anim_hold_s)
    frames += [dict(kind="end", m=n_merges, e=1.0, caption=caption_of("end", st))] * n_frames(cfg.anim_final_hold_s)
    return frames


def phase_summary(frames: list) -> list:
    """[(kind, m, number of frames)] for consecutive runs of the same phase."""
    out = []
    for f in frames:
        if out and out[-1][0] == f["kind"] and out[-1][1] == f["m"]:
            out[-1][2] += 1
        else:
            out.append([f["kind"], f["m"], 1])
    return out


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def build_animation(st: Steps, cfg: Config):
    """
    (fig, update, ax_s, ax_t): the steps canvas with the static content (points, numbers, axes, leaf labels);
    update(frame) removes what the previous frame added and draws this frame's groups, links and highlights.
    """
    P, n, L, tree, order = st.P, len(st.P), st.L, st.tree, st.order
    if cfg.anim_show_tree:
        fig, ax_s, ax_t = pair_canvas()
    else:                                     # the scatter panel of pair_canvas() alone, a taller band above it
        m = PAIR_MARGINS_CM
        width, height = m["left"] + PAIR_SIDE_CM + m["right"], m["bottom"] + PAIR_SIDE_CM + SCATTER_ONLY_TOP_CM
        fig = new_figure_cm(width, height)
        ax_s, ax_t = add_panel(fig, width, height, m["left"], m["bottom"], PAIR_SIDE_CM, PAIR_SIDE_CM), None
    draw_points(ax_s, P, s=40)                                        # as figure_steps() of the steps build
    number_points(ax_s, P, st.numbers, fontsize=11)
    set_zoom_axes(ax_s, st.limits)
    if ax_t is not None:
        set_tree_axes(ax_t, tree, st.top, [st.numbers[i] for i in tree.leaves], fontsize=11)
        ax_t.tick_params(axis="x", rotation=0)
    width, height = fig.get_size_inches() / CM
    if ax_t is not None:
        # The caption: CAPTION_XY_CM[1] below the top edge as the K-means GIF, but from the scatter's y axis (here the
        # y label reaches the top of the plot area, so the figure's left edge would run the caption into it); it must
        # end left of the dendrogram's tick labels.
        caption_x = (PAIR_MARGINS_CM["left"] + CAPTION_INDENT_CM) / width
        caption_right = ax_t.get_position().x0 - CAPTION_CLEARANCE_CM / width
    else:                                     # scatter only: the caption in the band above, at CAPTION_XY_CM as K-means
        caption_x = CAPTION_XY_CM[0] / width
        caption_right = 1 - CAPTION_XY_CM[0] / width
    caption = fig.text(caption_x, 1 - CAPTION_XY_CM[1] / height, "", ha="left", va="top",
                       fontsize=cfg.anim_caption_fontsize)
    wrapped = {}                                                      # caption -> its text, broken if too wide
    axes = [ax for ax in (ax_s, ax_t) if ax is not None]
    static = {ax: set(ax.get_children()) for ax in axes}
    leaf_x = {leaf: 5.0 + 10.0 * i for i, leaf in enumerate(tree.leaves)}
    accent = cfg.anim_highlight_color
    word = height_word(cfg)

    def link(ax, i, lw, color="black"):
        ax.plot(tree.icoord[i], tree.dcoord[i], color=color, lw=lw, solid_capstyle="butt", zorder=3)

    def update(frame: dict):
        for ax in axes:                                               # remove the previous frame's artists
            for artist in set(ax.get_children()) - static[ax]:
                artist.remove()
        text = frame["caption"]
        if caption.figure is None:                                    # minimal: the caption was removed (strip_text)
            wrapped[text] = text
        if text not in wrapped:                                       # too wide: break before the height (merge 8)
            caption.set_text(text)
            right = caption.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width
            wrapped[text] = text.replace(f", {word}", f",\n{word}") if right > caption_right else text
        caption.set_text(wrapped[text])
        kind, m, e = frame["kind"], frame["m"], frame["e"]
        mg = st.merges[m - 1] if m >= 1 else None
        done = {"start": 0, "select": m - 1, "grow": m - 1, "hold": m, "end": m, "state": m}[kind]
        thick = {"hold": m - 1, "select": m - 2}.get(kind)            # the newest link, drawn thicker
        thick = thick if thick is not None and thick >= 0 else None
        highlight = kind in ("select", "grow")
        hot = set()                                                   # fusions of the highlighted sub-trees
        if highlight:
            for child in mg["children"]:
                hot |= subtree_fusions(L, child, n)

        # scatter: the groups (in "grow" the two old ones fade out and the new one fades in)
        for node, members in groups_after(L, n, done).items():
            if kind == "grow" and node in mg["children"]:
                if e < 1:
                    draw_group(ax_s, P[members], alpha=1 - e)
            else:
                draw_group(ax_s, P[members])
        if kind == "grow" and e > 0:
            draw_group(ax_s, P[mg["A"] + mg["B"]], alpha=None if e >= 1 else e)
        if highlight:
            for members in (mg["A"], mg["B"]):
                if len(members) == 1:
                    ring(ax_s, P[members], accent)
                elif len(members) == 2:
                    ax_s.plot(*P[members].T, color=accent, lw=3.2, zorder=2.5, solid_capstyle="round")
                else:
                    ax_s.add_patch(Polygon(group_outline(P[members]), closed=True, fill=False, edgecolor=accent,
                                           lw=2.6, zorder=1.5, joinstyle="round"))
            if cfg.anim_show_farthest_pair and kind == "select":
                i, j, _ = mg["farthest"]
                ax_s.plot(*P[[i, j]].T, color=accent, **FARTHEST_KWARGS)

        # dendrogram: the links done (the newest thicker), the highlighted sub-trees, the growing link, the guide
        if ax_t is None:
            return []
        colors = [accent if order[i] in hot else "black" for i in range(len(order))]
        draw_tree(ax_t, tree, colors=colors, upto=done if thick is None else thick, order=order, lw=cfg.anim_link_lw)
        if thick is not None:
            i = order.index(thick)
            link(ax_t, i, cfg.anim_newest_lw, colors[i])
        if highlight:
            for child in mg["children"]:
                if child < n:
                    ax_t.scatter([leaf_x[child]], [0], s=70, facecolor="none", edgecolor=accent, linewidth=1.8,
                                 zorder=6, clip_on=False)
        if kind == "grow":
            i = mg["link"]
            xs, ys = tree.icoord[i], tree.dcoord[i]
            if e >= 1:
                link(ax_t, i, cfg.anim_newest_lw)
            else:
                h = mg["height"]
                for x, y0 in ((xs[0], ys[0]), (xs[3], ys[3])):         # the two legs, rising
                    ax_t.plot([x, x], [y0, y0 + e * (h - y0)], color="black", lw=cfg.anim_newest_lw,
                              solid_capstyle="butt", zorder=3)
        if cfg.anim_show_height_guide and (kind == "hold" or (kind == "grow" and e >= 1)):
            ax_t.axhline(mg["height"], **GUIDE_KWARGS)
        return []

    return fig, update, ax_s, ax_t


# ----------------------------------------------------------------------
# The handout grid
# ----------------------------------------------------------------------
GRID_W_CM, GRID_H_CM = 6.6, 3.8
GRID_MARGINS_CM = {"left": 1.7, "right": 0.3, "bottom": 0.8, "top": 0.7, "gap_x": 0.5, "gap_y": 1.5}


def grid_title(st: Steps, s: int) -> str:
    if s == 0:
        return f"Start: {len(st.P)} clusters"
    mg = st.merges[s - 1]
    return f"Merge {s}: {mg['label']}, {mg['height']:.2f}"


def figure_grid(st: Steps, cfg: Config):
    """The 9 dendrogram states as a 3 x 3 grid; the newest link thicker; shared y axis (left column labelled)."""
    m, w, h = GRID_MARGINS_CM, GRID_W_CM, GRID_H_CM
    width = m["left"] + 3 * w + 2 * m["gap_x"] + m["right"]
    height = m["bottom"] + 3 * h + 2 * m["gap_y"] + m["top"]
    fig = new_figure_cm(width, height)
    for s in range(len(st.L) + 1):
        row, col = divmod(s, 3)
        ax = add_panel(fig, width, height, m["left"] + col * (w + m["gap_x"]),
                       m["bottom"] + (2 - row) * (h + m["gap_y"]), w, h)
        if s >= 1:
            draw_tree(ax, st.tree, upto=s - 1, order=st.order, lw=1.2)
            ax.plot(st.tree.icoord[st.merges[s - 1]["link"]], st.tree.dcoord[st.merges[s - 1]["link"]],
                    color="black", lw=2.2, solid_capstyle="butt", zorder=3)
        set_tree_axes(ax, st.tree, st.top, [st.numbers[i] for i in st.tree.leaves], fontsize=8)
        ax.tick_params(axis="x", rotation=0)
        ax.tick_params(axis="y", labelsize=10)
        if col:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Height", fontsize=11)
        title = ax.set_title(grid_title(st, s), fontsize=9.5, loc="left")
        if title.get_window_extent(fig.canvas.get_renderer()).width > ax.get_window_extent().width:
            title.set_text(grid_title(st, s).replace(" + ", "\n+ "))      # too wide for the panel: two lines
    return fig


def animation_stem(cfg: Config) -> str:
    stem = f"{PREFIX}_anim"
    stem += "_discrete" if cfg.anim_style == "discrete" else ""
    stem += "_farthest" if cfg.anim_show_farthest_pair else ""
    stem += "_noguide" if not cfg.anim_show_height_guide and cfg.anim_show_tree else ""
    stem += "_points" if not cfg.anim_show_tree else ""
    return stem


def make_animation(c: Config) -> None:
    """The entry figure="animation": the GIF, its still (the last frame), its report, and the handout grid if asked."""
    if c.anim_style not in ("smooth", "discrete"):
        raise SystemExit(f"anim_style must be 'smooth' or 'discrete', not {c.anim_style!r}")
    c.out_dir.mkdir(parents=True, exist_ok=True)
    st = load_steps(c)
    stem = animation_stem(c)
    suffix = "_minimal" if c.minimal else ""
    frames = animation_timeline(st, c)

    log = Report()
    log.rule(f"Lecture 11: hierarchical clustering animation ({stem}{suffix}, "
             "L11_penguin_hierarchical.py)")
    log(f"  data           : the 9 penguins of L11_penguin_hierarchical_steps-* (sub-subsample draw t = "
        f"{st.draw}), numbers {st.numbers}; bill length (x) and flipper length (y), standardised (1/n); "
        "Euclidean distance; complete linkage")
    log(f"  settings       : random_seed {c.random_seed}, style {c.anim_style}, show_height_guide "
        f"{c.anim_show_height_guide}, show_farthest_pair {c.anim_show_farthest_pair}, show_tree {c.anim_show_tree}, caption_order "
        f"{c.anim_caption_order}, last_merge_label {c.anim_last_merge_label!r}, highlight {c.anim_highlight_color}, links {c.anim_link_lw:g} pt (newest {c.anim_newest_lw:g} pt), loop {c.anim_loop}, minimal {c.minimal}")
    if c.anim_style == "smooth":
        log(f"  timing         : {c.anim_fps} frames/s; start {c.anim_start_hold_s:g} s; each merge select "
            f"{c.anim_select_s:g} s, grow {c.anim_grow_s:g} s (cubic ease-in-out), hold {c.anim_hold_s:g} s; end "
            f"{c.anim_final_hold_s:g} s")
    else:
        log(f"  timing         : {c.anim_fps} frames/s; each layer {c.anim_discrete_hold_s:g} s; end {c.anim_final_hold_s:g} s")
    log("  merges         : (fusion height = complete linkage = distance of the farthest pair)")
    for mg in st.merges:
        i, j, d = mg["farthest"]
        log(f"    {mg['f'] + 1}: {mg['label']:<24} height {mg['height']:.4f}; farthest pair "
            f"{st.numbers[i]}-{st.numbers[j]} at {d:.4f}")
    log("  captions       :")
    for s in range(len(st.L) + 1):
        log(f"    {caption_of('start' if s == 0 else 'merge', st, s, height_word(c), c.anim_last_merge_label)}")
    log(f"    {caption_of('end', st)}")
    log("  phases         : " + ", ".join(f"{k}{'' if k in ('start', 'end') else ' ' + str(m)} {nf}"
                                          for k, m, nf in phase_summary(frames)) + " (frames)")

    fig, update, _, _ = build_animation(st, c)
    if c.minimal:
        strip_text(fig)                     # the caption too; update() then sets a text that is not drawn
    movie = animation.FuncAnimation(fig, lambda i: update(frames[i]), frames=len(frames), blit=False)
    gif = c.out_dir / f"{stem}{suffix}.gif"
    movie.save(gif, writer=LoopingPillowWriter(fps=c.anim_fps, loop=c.anim_loop), dpi=c.anim_dpi)
    plt.close(fig)
    with Image.open(gif) as im:
        stored, (w_px, h_px) = im.n_frames, im.size
    size_mb = gif.stat().st_size / 1e6
    log(f"  {gif.name:<40}: {len(frames)} frames at {c.anim_fps} frames/s = {len(frames) / c.anim_fps:.2f} s ({stored} "
        f"stored in the GIF: Pillow merges identical consecutive frames), {size_mb:.2f} MB, {w_px} x {h_px} px "
        f"at {c.anim_dpi} dpi ({fig.get_size_inches()[0] / CM:.1f} x {fig.get_size_inches()[1] / CM:.1f} cm), "
        f"{'loops' if c.anim_loop else 'plays once'}")
    if size_mb > c.anim_max_gif_mb:
        log(f"  WARNING        : the GIF is larger than {c.anim_max_gif_mb:g} MB: lower dpi or fps")
    if c.anim_also_mp4:
        if shutil.which("ffmpeg") and animation.FFMpegWriter.isAvailable():
            fig, update, _, _ = build_animation(st, c)
            if c.minimal:
                strip_text(fig)
            writer = animation.FFMpegWriter(fps=c.anim_fps, codec="libx264",
                                            extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"])
            mp4 = c.out_dir / f"{stem}{suffix}.mp4"
            animation.FuncAnimation(fig, lambda i: update(frames[i]), frames=len(frames),
                                    blit=False).save(mp4, writer=writer, dpi=c.anim_dpi)
            plt.close(fig)
            log(f"  {mp4.name:<40}: {mp4.stat().st_size / 1e6:.2f} MB, H.264 (-preset veryfast)")
        else:
            log("  mp4            : not made, ffmpeg is not installed")

    fig, update, _, _ = build_animation(st, c)        # the still: the last frame
    update(frames[-1])
    warnings = save_pdf(fig, c.out_dir, f"{stem}_still", minimal=c.minimal)
    plt.close(fig)
    log(f"  {stem}_still{suffix}.pdf: the last frame (= {PREFIX}_steps-8{suffix}"
        + ("" if c.anim_show_tree else ", its scatter panel") + ("" if c.minimal else ", plus the caption")
        + "); figure warnings: "
        + ("; ".join(warnings) if warnings else "none"))
    log.write(c.out_dir / f"{stem}{suffix}.txt")

    if c.anim_also_grid and not c.minimal:
        fig = figure_grid(st, c)
        warnings = save_pdf(fig, c.out_dir, f"{PREFIX}_steps_grid")
        plt.close(fig)
        grid_log = Report()
        grid_log.rule(f"Lecture 11: hierarchical clustering, handout grid ({PREFIX}_steps_grid, "
                      "L11_penguin_hierarchical.py)")
        grid_log(f"  data           : the 9 penguins of {PREFIX}_steps-* (numbers {st.numbers}), complete linkage")
        grid_log(f"  layout         : 3 x 3 panels of {GRID_W_CM:g} x {GRID_H_CM:g} cm, the dendrogram on its final "
                 "axes in each, the newest link thicker; shared y axis 'Height' (left column); leaves numbered")
        grid_log("  panels         :")
        for s in range(len(st.L) + 1):
            grid_log(f"    {s}: {grid_title(st, s)}")
        grid_log("  figure warnings: " + ("; ".join(warnings) if warnings else "none"))
        grid_log.write(c.out_dir / f"{PREFIX}_steps_grid.txt")


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    data, n_dropped = load_data()
    for overrides in figure_set:
        settings = dict(overrides)
        figure = settings.pop("figure")
        c = replace(cfg, **settings)
        if figure == "animation":                  # the GIFs of slides 32-34, with their stills and reports
            make_animation(c)
            continue
        suffix = "_minimal" if c.minimal else ""
        idx = subsample(data, c.n_subsample, c.random_seed)
        P40 = data.Z[idx]
        numbers = list(range(1, len(idx) + 1))
        warnings = []
        lines = [f"=== L11 penguin hierarchical clustering: {PREFIX}_{figure}{suffix} ===",
                 f"  data           : penguins_raw.csv, cleaned (load_penguins), n = {data.n} ({n_dropped} more "
                 "dropped); bill length (x) and flipper length (y), standardised with 1/n; Euclidean distance; "
                 "species never used",
                 f"  subsample      : {len(idx)} penguins, np.random.default_rng([{c.random_seed}, {c.n_subsample}])"
                 f".choice without replacement, sorted; numbered 1..{len(idx)} in that order; species (checked, "
                 f"not shown): {species_counts(data.species[idx])}",
                 f"  rows           : " + ", ".join(f"{num}: {row}" for num, row in zip(numbers, data.rows[idx]))]
        if figure == "reading":
            L = linkage(P40, "complete")
            tree = tree_of(L)
            top = float(L[-1, 2]) * 1.05
            pair_a, pair_b = choose_pairs(P40, L, tree, c)
            dist_a = float(np.linalg.norm(P40[pair_a[0]] - P40[pair_a[1]]))
            dist_b = float(np.linalg.norm(P40[pair_b[0]] - P40[pair_b[1]]))
            pos = {leaf: i for i, leaf in enumerate(tree.leaves)}
            lines += [
                "  linkage        : complete, on the 40; scatter zoomed to the 40 points (margin 0.3)",
                "  leaf order     : " + " ".join(str(numbers[i]) for i in tree.leaves),
                f"  pair a (low)   : penguins {numbers[pair_a[0]]} and {numbers[pair_a[1]]}, fused at height "
                f"{pair_a[2]:.4f} (the lowest fusion of two single penguins at least {c.min_visible_distance:g} "
                f"apart); distance {dist_a:.4f}; leaf positions {pos[pair_a[0]] + 1}, {pos[pair_a[1]] + 1}; ringed "
                f"{RING_A}",
                f"  pair b (high)  : penguins {numbers[pair_b[0]]} and {numbers[pair_b[1]]}, ADJACENT leaves "
                f"(positions {pos[pair_b[0]] + 1}, {pos[pair_b[1]] + 1}) on either side of the top split, fused at "
                f"the largest height {pair_b[2]:.4f}; distance {dist_b:.4f} ({dist_b / dist_a:.1f} times pair a's); "
                f"ringed {RING_B}",
                f"  reading        : similarity is read from the height of the fusion, not from the leaf order",
                (f"  numbers        : leaf_labels = 'highlighted': only penguins {numbers[pair_a[0]]}, "
                 f"{numbers[pair_a[1]]} (layer a-low, scatter and leaves), {numbers[pair_b[0]]}, {numbers[pair_b[1]]} "
                 f"(leaves from b-high, scatter from c-scatter), in the colour of their rings; base has none; "
                 f"{LABEL_FONTSIZE_PT} pt at the figure's own size, the size of the tick labels (they scale together "
                 "if the figure is scaled on the slide); the other 36 leaves unlabelled"
                 if c.leaf_labels != "all" else
                 "  numbers        : leaf_labels = 'all': every penguin numbered on the scatter and the leaves (8 pt)"),
            ]
            for layer in ("base", "a-low", "b-high", "c-scatter"):
                fig = figure_reading(P40, numbers, L, tree, top, layer, pair_a, pair_b, c)
                warnings += save_pdf(fig, c.out_dir, f"{PREFIX}_reading-{layer}", minimal=c.minimal)
                plt.close(fig)
        elif figure == "steps":
            sub, draw = steps_subset(P40, c.n_steps_points, c.random_seed, c.steps_min_distance)
            P9 = P40[sub]
            numbers9 = [numbers[i] for i in sub]
            L = linkage(P9, "complete")
            tree = tree_of(L)
            top = float(L[-1, 2]) * 1.05
            limits = zoom_limits(P9, 0.35)
            brute = brute_force_complete(P9, 3)
            mine = scipy_members(L, len(P9), 3)
            agree = all({tuple(a1), tuple(a2)} == {tuple(b1), tuple(b2)} and abs(ha - hb) < 1e-12
                        for (a1, a2, ha), (b1, b2, hb) in zip(brute, mine))
            lines += [
                f"  steps points   : {len(sub)} of the 40, np.random.default_rng([{c.random_seed}, "
                f"{c.n_steps_points}, t]).choice without replacement, the first t whose points are all at least "
                f"{c.steps_min_distance:g} apart: t = {draw}; numbers {numbers9}; smallest distance "
                f"{min(np.linalg.norm(P9[i] - P9[j]) for i, j in combinations(range(len(P9)), 2)):.4f}; species "
                f"(not shown): {species_counts(data.species[idx][sub])}",
                "  linkage        : complete; fusions (groups by point number, height):",
                *[f"    {f + 1}: {[numbers9[i] for i in a]} + {[numbers9[i] for i in b]} at {h:.4f}"
                  for f, (a, b, h) in enumerate(scipy_members(L, len(P9), len(P9) - 1))],
                "  brute force    : the first 3 fusions from all pairwise distances (complete: the largest distance "
                f"between the groups) = scipy's, groups and heights within 1e-12: {'PASS' if agree else 'FAIL'}",
                f"  layers         : s = 0..{len(P9) - 1} fusions; scatter zoomed to the points ({limits[0][0]:.2f}.."
                f"{limits[0][1]:.2f} x {limits[1][0]:.2f}..{limits[1][1]:.2f}), dendrogram on its final axes",
            ]
            for s in range(len(P9)):
                fig = figure_steps(P9, numbers9, L, tree, top, s, limits)
                stem = f"{PREFIX}_steps-{s}" + ("" if c.n_steps_points == 9 else f"-n{c.n_steps_points}")
                warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
                plt.close(fig)
            figure = "steps" + ("" if c.n_steps_points == 9 else f"-n{c.n_steps_points}")
        elif figure == "cut":
            L = linkage(data.Z, "complete")
            top = float(L[-1, 2]) * 1.05
            lines.append(f"  linkage        : complete, on all {data.n} penguins; inversions: {len(inversions(L))}")
            lines.append("  K windows      : a cut at any height strictly inside the window gives K clusters "
                         "(low = the fusion that leaves K clusters, high = the next one)")
            lines.append("    | K | low | high | width |")
            lines.append("    |---|---|---|---|")
            for K in c.window_ks:
                low, high = cut_heights(L, K)
                lines.append(f"    | {K} | {low:.4f} | {high:.4f} | {high - low:.4f} |")
            base_tree = tree_of(L)
            fig = figure_cut(data.Z, L, (base_tree, None), top, None, None, None)
            warnings += save_pdf(fig, c.out_dir, f"{PREFIX}_cut-base", minimal=c.minimal)
            plt.close(fig)
            for K in c.cut_ks:
                low, high = cut_heights(L, K)
                height = (low + high) / 2
                labels = hierarchical_labels(data.Z, L, K)
                n = data.n
                leaf_cluster = {i: int(labels[i]) for i in range(n)}
                node_cluster = dict(leaf_cluster)
                for f, (a, b, h, _) in enumerate(L):
                    ca, cb = node_cluster[int(a)], node_cluster[int(b)]
                    node_cluster[n + f] = ca if (ca == cb and h < height) else -1
                tree = tree_of(L, link_color=lambda node: CLUSTER_COLORS[node_cluster[node]]
                               if node_cluster[node] >= 0 else LINK_COLOR)
                colors = tree.colors
                lines.append(f"  K = {K}          : cut between heights {low:.4f} and {high:.4f}, drawn at {height:.4f}; "
                             f"sizes {sizes_text(labels)} (colours " + ", ".join(
                                 f"C_{k + 1} {CLUSTER_COLOR_NAMES[k]}" for k in range(K)) + ")")
                fig = figure_cut(data.Z, L, (tree, colors), top, labels, height, K)
                warnings += save_pdf(fig, c.out_dir, f"{PREFIX}_cut-k{K}", minimal=c.minimal)
                plt.close(fig)
        elif figure == "linkage":
            trees = {}
            lines.append("  linkages       : on the 40 (dendrograms, own scales); leaf labels: "
                         + ("all (6 pt)" if c.leaf_labels == "all" else "none (leaf_labels = 'highlighted')"))
            for name in LINKAGES:
                L = linkage(P40, name)
                trees[name] = (tree_of(L), float(L[:, 2].max()) * 1.05)
                inv = inversions(L)
                lines.append(f"    {name:9s}: top fusion {L[-1, 2]:.4f}; inversions {len(inv)}"
                             + (": " + "; ".join(f"fusion {f} at {h:.4f} below the previous {hp:.4f}"
                                                 for f, hp, h in inv) if inv else ""))
            fig = figure_linkage(trees, numbers, c)
            warnings += save_pdf(fig, c.out_dir, f"{PREFIX}_linkage", minimal=c.minimal)
            plt.close(fig)
        elif figure == "linkage_full":
            trees, colors, cuts = {}, {}, {}
            lines.append(f"  linkage_full   : all {data.n} penguins, the four linkages (dendrograms, own scales, no leaf "
                         f"labels, links {FULL_LINK_LW:g} pt); each tree coloured by its own K = 3 cut "
                         "(fcluster maxclust, the numbers and colours of linkage_cuts: links inside a cluster in its "
                         "colour, the others black); cut line dashed as in cut-k3, drawn at the middle of the window "
                         "of thresholds that give the cut (low = highest fusion inside a cluster, high = smallest "
                         "highest fusion of a sub-tree spanning two clusters; see the module docstring)")
            for name in LINKAGES:
                L = linkage(data.Z, name)
                labels = hierarchical_labels(data.Z, L, 3)
                low, high, node_cluster = maxclust_cut(L, labels)
                height = (low + high) / 2
                tree = tree_of(L, link_color=lambda node: CLUSTER_COLORS[node_cluster[node]]
                               if node_cluster[node] >= 0 else LINK_COLOR)
                trees[name] = (tree, float(L[:, 2].max()) * 1.05)
                colors[name], cuts[name] = tree.colors, height
                legs = sum(min(ys[0], ys[1]) < height < max(ys[0], ys[1])
                           for ys in tree.dcoord) + sum(min(ys[2], ys[3]) < height < max(ys[2], ys[3])
                                                         for ys in tree.dcoord)
                inv = inversions(L)
                below = [k for k, c in node_cluster.items() if c < 0 and k >= data.n and L[k - data.n, 2] < height]
                lines.append(f"    {name:9s}: top fusion {L[-1, 2]:.4f} (highest {L[:, 2].max():.4f}); K = 3 cut: "
                             f"thresholds {low:.4f} .. {high:.4f}, line at {height:.4f}"
                             + ("" if inv else f" (= cut_heights {'yes' if np.allclose((low, high), cut_heights(L, 3)) else 'NO'})")
                             + f"; the line crosses {legs} legs; sizes {sizes_text(labels)}; inversions {len(inv)}"
                             + (f" (first at fusion {inv[0][0]}); black links below the line (spanning two clusters "
                                f"but drawn lower than the cut, by an inversion): {len(below)}" if inv else "")
)
            if c.linkage_full_colour:
                fig = figure_linkage(trees, None, c, colors=colors, cuts=cuts, lw=FULL_LINK_LW, round_ticks=True)
            else:                                    # the same trees, black, no cut line
                lines.append("  colour         : linkage_full_colour = False: every link black, no cut line (the cut "
                             "figures above are for reference only)")
                figure = "linkage_full_black"
                fig = figure_linkage(trees, None, c, lw=FULL_LINK_LW, round_ticks=True)
            warnings += save_pdf(fig, c.out_dir, f"{PREFIX}_{figure}", minimal=c.minimal)
            plt.close(fig)
        elif figure == "linkage_cuts":
            labels_by = {}
            lines.append(f"  K = 3 cuts     : all {data.n} penguins (fcluster maxclust), cluster sizes (clusters of fewer "
                         f"than {SMALL_CLUSTER} drawn larger, black edge):")
            for name in LINKAGES:
                L = linkage(data.Z, name)
                labels_by[name] = hierarchical_labels(data.Z, L, 3)
                inv = inversions(L)
                lines.append(f"    {name:9s}: {sizes_text(labels_by[name])}; inversions in the full tree {len(inv)}"
                             + (" (first at fusion " + str(inv[0][0]) + ")" if inv else ""))
            fig = figure_linkage_cuts(data.Z, labels_by)
            warnings += save_pdf(fig, c.out_dir, f"{PREFIX}_linkage_cuts", minimal=c.minimal)
            plt.close(fig)
        else:
            raise ValueError(f"unknown figure {figure!r}")
        lines.append(f"  figure         : PDF{', minimal' if c.minimal else ''}")
        lines.append("  figure warnings: " + ("; ".join(warnings) if warnings else "none"))
        log = Report()
        log("\n".join(lines))
        c.out_dir.mkdir(parents=True, exist_ok=True)
        log.write(c.out_dir / f"{PREFIX}_{figure}{suffix}.txt")
    plt.show()


if __name__ == "__main__":
    main()
