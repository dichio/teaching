"""
Lecture 11 (Clustering), slides 21-23 and 25-30: K-means as in ISL 12.4.1
(Algorithm 12.2) on the penguins, bill length (x) and flipper length (y),
standardised, the three species pooled (species is NOT used: clustering is
unsupervised). The animation of slide 27 is the entry figure="animation".

Slide figures (the default FIGURE_SET makes these, all _minimal: no text,
same canvas as the full version; results/, PDF, with a report each, and
the GIF):
    L11_penguin_kmeans_std_points_minimal   slides 21, 22, 23, 28: the
                                         unlabelled standardised scatter
    L11_penguin_kmeans_partitions_pair_minimal  slide 25: a random partition
                                         (left; the random assignment of the
                                         steps run, its layer 01-init) and the
                                         best one (right), no centroids; the
                                         full version titles them "A random
                                         partition" / "A good partition"
    L11_penguin_kmeans_reconstruction_minimal  slide 26: each point joined to
                                         its centroid (the bridge to PCA:
                                         K-means "reconstructs" x_i by xbar_k)
    L11_penguin_kmeans_steps-NN-<step>_minimal  slide 28, layers 01..08 of one
                                         build (ISL Fig. 12.8): 01-init (step
                                         1, random assignment), then for each
                                         iteration t <t>a-centroids (step 2a)
                                         and <t>b-assign (step 2b), the last
                                         layer being the final centroids (the
                                         confirming pass changes nothing, so
                                         its 2b layer is not drawn); layer
                                         00-data (= std_points) is not placed
    L11_penguin_kmeans_anim_minimal.gif  slide 27: one run of K-means, the
                                         run of the steps build, animated (GIF,
                                         Pillow writer, 20 frames/s, loops),
                                         without any text (captions,
                                         "iteration t", title card, axis labels
                                         and tick numbers all go; tick marks
                                         stay); with its still
                                         L11_penguin_kmeans_anim_still_minimal.pdf
                                         (the last frame = the layer
                                         steps-08-4a-centroids-final; not
                                         placed) and its report
                                         L11_penguin_kmeans_anim_minimal.txt
                                         (settings, frames, duration, size, the
                                         penguins that change cluster at each
                                         step 2(b): 210, 37, 2, 0 as on the
                                         slide)
    L11_penguin_kmeans_multiple_starts_minimal  slide 29: the two outcomes of
                                         the starts side by side, the best
                                         partition and a local optimum (the
                                         full version titles each "MSE ... · m
                                         of 100 starts"; the slide's titles
                                         "W = 316 · 96 out of 100 starts" are
                                         slide text)
    L11_penguin_kmeans_raw_vs_std_minimal  slide 30: K = 3 on the raw features
                                         (mm, left) and on the standardised
                                         ones (right), both drawn in mm on
                                         equal axes
Not on the slides (commented FIGURE_SET entries; minimal = False
gives the full versions):
    L11_penguin_kmeans_partitions-<layer>  three layers on the scatter canvas
                                         (for the question "What Makes a
                                         Partition Good?"): a-random, b-best, c-pairs
                                         (b-best plus, inside cluster
                                         C_pairs_cluster, a seeded subset of
                                         pairs_m penguins joined by all their
                                         pairwise segments: the pairwise form
                                         of W(C_k), ISL 12.17)
    L11_penguin_kmeans_w_trace           the objective after each half-step of
                                         the steps run: decreases, ends flat
    L11_penguin_kmeans_elbow             MSE_K against K = 1..10, the true
                                         minimum found: the lower of our best
                                         of n_starts and scikit-learn's
                                         KMeans(n_init = n_starts); elbow-pca adds
                                         the PCA q = 1 reconstruction MSE
                                         (dashed)
    L11_penguin_kmeans_multiple_starts-grid  layout "grid": six starts in a
                                         2 x 3 grid as ISL Fig. 12.9, the
                                         objective above each
    L11_penguin_kmeans_steps-NN-<step>-voronoi  show_voronoi = True: the
                                         Voronoi boundaries of the current
                                         centroids (thin grey lines) on the
                                         step layers
    L11_penguin_kmeans_anim.gif          the animation with its captions
                                         (minimal = False; _still.pdf with the
                                         caption "Converged", .txt). Stems
                                         with options: anim_starts = [0, 32]
                                         -> L11_penguin_kmeans_anim_two_starts;
                                         anim_style = "discrete" adds
                                         _discrete, anim_show_trace _trace,
                                         show_voronoi _voronoi;
                                         anim_also_mp4 = True also writes an
                                         MP4 if ffmpeg is installed (H.264,
                                         -preset veryfast)

Data: penguins/src/cluster_figures.py load_data(): the cleaned snapshot
(load_penguins, n = 342), bill and flipper length, standardised with the
1/n standard deviation (L10/L11 standardisation slide).

Method: penguins/src/clustering.py kmeans() (ISL Algorithm 12.2, numpy only: a
random assignment, then centroids (a) and reassignment to the nearest
centroid (b) until nothing changes); kmeans_best(): n_starts seeded starts,
the best by WCSS. Cross-checked in the reports against
sklearn.cluster.KMeans (same K, n_init = n_starts, k-means++ starts):
partition up to relabelling and WCSS. Clusters numbered C_1, C_2, ... by
centroid flipper length, then bill length (penguins/src/cluster_figures.py), so
every figure and script uses the same numbers and colours
(common/plot_style.py CLUSTER_COLORS).

The objective drawn (Config.objective, default "mse"): MSE = WCSS / n =
(1/n) sum_k sum_{i in C_k} ||x_i - xbar_k||^2, the mean squared distance of a
penguin to its centroid, the quantity of the PCA reconstruction error
(MSE_q of Lecture 10), so the elbow and the PCA line share a scale;
"W" draws ISL's within-cluster variation W = sum_k W(C_k) = 2 WCSS (ISL
12.17-12.18; = 2 n MSE), "wcss" the sum of squares itself. In w_trace the
value after a half-step is J(C, xbar) = sum_i ||x_i - xbar_{c(i)}||^2 with the
current centroids and clusters (scaled the same way), which is the WCSS
after each step (a).

The run of kmeans_steps: among the n_starts starts of K = 3 (the same seeds
as multiple_starts and the best-of runs), the first whose final partition is
the best one and that takes at least steps_min_iterations iterations
(counting the last, confirming pass; Config.steps_start overrides it).
multiple_starts, layout "pair": left the best partition (its first start),
right the lowest of the local optima (its first start: s = 32), the counts
of the right title merging every local optimum; layout "grid": the first
start of each distinct final partition (best first), then the next starts
in order up to six panels, drawn in start order. If K = 3 shows no local
optimum, the report says so and lists K = 4 and 5 (local_optima_ks).
elbow: random-assignment starts find slightly worse optima than
scikit-learn's k-means++ starts for some K >= 5, so the curve takes, for
each K, the lower WCSS of the two (the report says which; the partitions of
the other figures stay ours, K = 3 being the same in both).

Animation (figure="animation", the anim_* settings of the Config): the
run of start 0 (anim_starts), K = 3, the same run, numbering and colours as
the steps build: the clusters are numbered by the FINAL partition, and that
numbering holds in every frame. Phases, each with a one-line caption in the
top-left corner of the canvas (and "iteration t" under it for steps 2(a)
and 2(b), starting at the left edge of the plot area, clear of the y label):
    Data           the grey scatter
    Step 1         each penguin coloured by its random cluster
    Step 2(a)      the centroids move to the means of their clusters (at the
                   first 2(a) they fade in where they are computed)
    Step 2(b)      each penguin takes the colour of its nearest centroid; the
                   penguins that change cluster get a black ring for a moment
    Converged      the confirming pass: no penguin changes cluster
anim_starts = [0, 32] plays the run of start 0 (the best partition), a
title card "another random start", then the run of start 32 (a local
optimum, MSE 0.6025; numbered by its own final partition). Motion
(anim_style "smooth", the default): centroids glide from the old to the new
position in anim_glide_s = 0.5 s with a cubic ease-in-out (smoothstep,
3u^2 - 2u^3; penguins/src/cluster_figures.py ease()); the fade-in of the
first 2(a) uses the same curve for the opacity. In 2(b) the colours change
at once (the centroids have stopped), the rings show for anim_ring_s =
0.3 s. Every phase is held anim_hold_s = 1 s, the converged partition
anim_final_hold_s = 2.5 s; the GIF loops (anim_loop). anim_style
"discrete": no motion, one picture per half-step held anim_hold_s (the
rings for the whole hold). The GIF stores a held picture once, with a long
duration (Pillow merges identical consecutive frames). Canvas: the
scatter canvas of the steps build (10.4 x 10.1 cm), scatter only;
anim_show_trace = True adds a panel to the right with the MSE after each
half-step, filled in as the steps go (the values of w_trace; a dot after
2(a), a white square after 2(b), the x axis numbered by iteration);
show_voronoi = True draws the Voronoi boundaries of the current centroids.
Pixels: the canvas at anim_dpi (default 150). GIF writer:
penguins/src/cluster_figures.py LoopingPillowWriter (shared with
L11_penguin_hierarchical.py).

Layout: the scatter figures share the square canvas of Lecture 10 (8 cm
plot area, fixed margins, axes -3..3 in standardised units, equal aspect);
w_trace and elbow use the 12 x 8 cm line-plot canvas of Lecture 6;
multiple_starts and raw_vs_std have their own fixed canvases.

Output: results/<stem>.pdf and <stem>.txt (for the step layers one report,
L11_penguin_kmeans_steps_minimal.txt); the reports give n, the settings, the chosen
start, the objective per half-step, the distinct partitions with their
frequency, MSE_K for K = 1..10 (own and scikit-learn), the PCA comparison,
the ISL 12.18 identity, and the species x cluster cross-tables (species
used only there, after fitting). The animation: <stem>.gif, <stem>_still.pdf
and <stem>.txt (with _minimal).

Randomness: the random assignments of step 1, start s of K clusters from
np.random.default_rng([random_seed, K, s]) (raw data: [random_seed, K, s,
1]); random_seed = 5122026. The animation draws its runs from the same
seeds (kmeans() with np.random.default_rng([random_seed, K, s]) for each s
of anim_starts, a fresh generator per run, as before the merge), so start 0
is the run of the steps build. partitions-c-pairs draws its pairs_m penguins of
cluster C_pairs_cluster from np.random.default_rng([random_seed, K,
pairs_cluster, pairs_m]) (a fourth entry >= 2, so never a start's seed).

Notation (docs/notations.md, ISL 12.4): x_i the i-th penguin (bold on the
slides), n = 342, p = 2, K the number of clusters, C_k the k-th cluster,
xbar_k its centroid, W(C_k) the within-cluster variation, MSE_K the mean
squared distance to the centroid with K clusters, MSE_q (PCA) the
reconstruction error with q components.

Run: python materials/penguins/scripts/L11_penguin_kmeans.py (about 10 s,
half of it the animation; 1 min with every figure).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import shutil
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.colors import to_rgba
from PIL import Image
from sklearn.cluster import KMeans

# Make materials/ importable (for common/ and penguins/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penguins.src.clustering import (  # noqa: E402
    canonical, crosstab, isl_w, kmeans, relabel_by_centroids, same_partition, within_cluster_ss,
)
from common.data_io import Report  # noqa: E402
from common.pca import fit_pca  # noqa: E402
from common.plot_style import (  # noqa: E402
    CLUSTER_COLOR_NAMES, CLUSTER_COLORS, CM, L6_FIGSIZE_CM, L6_MARGINS_CM, PC_ERROR_COLOR, PC_POINT_COLOR,
    REFERENCE_LINE_KWARGS, apply_style, new_figure_cm, new_figure_margins_cm, save_pdf, strip_text,
)
from penguins.src.cluster_figures import (  # noqa: E402
    CAPTION_XY_CM, MM_LABELS, ORDER_COLUMNS, SCATTER_MARGINS_CM, SCATTER_SIDE_CM, STD_LABELS, LoopingPillowWriter,
    add_panel, best_kmeans, draw_centroids, draw_points, draw_voronoi, ease, load_data, scatter_canvas, set_std_axes,
    start_seed,
)
from penguins.src.data import RESULTS_DIR, SPECIES  # noqa: E402

PREFIX = "L11_penguin_kmeans"


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    K: int = 3                           # clusters (all figures but elbow)
    n_starts: int = 100                  # seeded starts for every best-of and for multiple_starts
    random_seed: int = 5122026           # every random assignment derives from it
    objective: str = "mse"               # "mse" (WCSS / n), "W" (ISL's sum of W(C_k) = 2 WCSS) or "wcss"
    steps_min_iterations: int = 4        # kmeans_steps: at least this many iterations (with the confirming pass)
    steps_start: int = None              # kmeans_steps: a start index, or None (the rule above)
    show_voronoi: bool = False           # kmeans_steps and the animation: Voronoi boundaries of the current centroids
    layout: str = "pair"                 # multiple_starts: "pair" (the two outcomes) or "grid" (2 x 3 starts)
    n_panels: int = 6                    # multiple_starts, layout "grid": panels (2 x 3)
    local_optima_ks: tuple = (4, 5)      # multiple_starts report: the K tried if K shows no local optimum
    elbow_ks: tuple = tuple(range(1, 11))
    pairs_cluster: int = 2               # partitions-c-pairs: the cluster C_k (1-based; C_2, red, the smallest)
    pairs_m: int = 8                     # partitions-c-pairs: penguins joined pairwise (m (m - 1) / 2 segments)
    # The animation (figure="animation"; K, random_seed, show_voronoi and minimal as above):
    anim_starts: list = field(default_factory=lambda: [0])   # [0, 32]: the best run, a title card, the local optimum
    anim_style: str = "smooth"           # "smooth" (glides, fades, rings) or "discrete" (one picture per half-step)
    anim_show_trace: bool = False        # True: a second panel with the MSE trace, filled in as the steps go
    anim_fps: int = 20                   # frames per second of the GIF (and of the MP4)
    anim_hold_s: float = 1.0             # hold after each phase
    anim_glide_s: float = 0.5            # step 2(a): centroids glide old -> new (cubic ease-in-out)
    anim_ring_s: float = 0.3             # step 2(b): black ring on the penguins that change cluster
    anim_final_hold_s: float = 2.5       # hold on the converged partition
    anim_card_s: float = 1.5             # anim_starts = [0, 32]: the title card between the runs
    anim_loop: bool = True               # the GIF loops
    anim_dpi: int = 150                  # pixels per inch of the canvas (10.4 x 10.1 cm -> 614 x 596 px)
    anim_caption_fontsize: float = 10.0  # the caption (top-left corner, over the empty band above the data)
    anim_also_mp4: bool = False          # also an MP4 (H.264, -preset veryfast), if ffmpeg is installed
    anim_max_gif_mb: float = 5.0         # report a warning if the GIF is larger
    minimal: bool = True                 # True: no text at all; <stem>_minimal.pdf (the slides); False: full versions
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure (or family of layers) per entry, each overriding CONFIG ("figure" is not a Config field).
# The defaults make exactly the figures of the Lecture 11 slides (all _minimal).
FIGURE_SET = [
    dict(figure="std_points"),                         # slides 21-23, 28 (and steps-00-data = the same figure)
    dict(figure="partitions_pair"),                    # slide 25
    dict(figure="steps"),                              # slide 28 (layers 01..08; 00-data is not placed)
    dict(figure="multiple_starts"),                    # slide 29
    dict(figure="reconstruction"),                     # slide 26
    dict(figure="raw_vs_std"),                         # slide 30
    dict(figure="animation"),                          # slide 27 (GIF; with its still and report)
    # Not on the slides:
    # dict(figure="partitions"),                       # three layers, no centroids
    # dict(figure="w_trace"),
    # dict(figure="elbow"),
    # dict(figure="elbow-pca"),
    # dict(figure="steps", show_voronoi=True),
    # dict(figure="multiple_starts", layout="grid"),   # six starts, 2 x 3
    # *[dict(figure=f, minimal=False) for f in ("std_points", "partitions", "partitions_pair", "steps", "w_trace",
    #                                           "multiple_starts", "reconstruction", "elbow", "elbow-pca",
    #                                           "raw_vs_std")],   # the full versions (with text)
    # The animation:
    # dict(figure="animation", minimal=False),         # with the captions (_anim.gif, _still.pdf, .txt)
    # dict(figure="animation", anim_starts=[0, 32]),   # _two_starts: the best run, a title card, the local optimum
    # dict(figure="animation", anim_style="discrete"),  # one picture per half-step
    # dict(figure="animation", anim_show_trace=True),  # with the MSE trace panel
    # dict(figure="animation", show_voronoi=True),     # with the Voronoi boundaries
]

OBJECTIVE_LABELS = {"mse": "MSE (mean squared distance\nto the centroid)", "W": "within-cluster variation $W$",
                    "wcss": "within-cluster sum of squares"}
OBJECTIVE_SYMBOLS = {"mse": "MSE", "W": "W", "wcss": "WCSS"}


def objective_value(wcss: float, n: int, cfg: Config) -> float:
    """The drawn objective from a within-cluster sum of squares (or J(C, xbar))."""
    return {"mse": wcss / n, "W": 2.0 * wcss, "wcss": wcss}[cfg.objective]


# ----------------------------------------------------------------------
# The run of kmeans_steps and the starts
# ----------------------------------------------------------------------
def choose_steps_start(starts, cfg: Config) -> int:
    if cfg.steps_start is not None:
        return int(cfg.steps_start)
    best_key = starts.partitions[0][0]
    for s, run in enumerate(starts.runs):
        if canonical(run.labels) == best_key and run.n_iter >= cfg.steps_min_iterations:
            return s
    raise SystemExit(f"no start of the best partition takes {cfg.steps_min_iterations} iterations or more")


def step_layers(P: np.ndarray, run, K: int) -> list:
    """
    The layers of kmeans_steps: (name, labels or None, centroids or None), labels and centroid indices renumbered
    with the final partition's numbering. The confirming pass's (b) is dropped (identical to the layer before it).
    """
    perm = relabel_by_centroids(P, run.labels, K, ORDER_COLUMNS)

    def renumber(centroids):
        out = np.empty_like(centroids)
        out[perm] = centroids
        return out

    layers = [("data", None, None)]
    history = run.history
    if run.converged:
        history = history[:-1]                      # the last (b): nothing changes
    t = 0
    for what, labels, centroids in history:
        if what == "init":
            layers.append(("init", perm[labels], None))
        elif what == "centroids":
            t += 1
            layers.append((f"{t}a-centroids", perm[labels], renumber(centroids)))
        else:
            layers.append((f"{t}b-assign", perm[labels], renumber(centroids)))
    name, labels, centroids = layers[-1]
    layers[-1] = (f"{name}-final", labels, centroids)
    return layers


def trace_values(P: np.ndarray, run) -> list:
    """J(C, xbar) = sum_i ||x_i - xbar_{c(i)}||^2 after each half-step (from the first (a)): [(label, J)]."""
    out, t = [], 0
    for what, labels, centroids in run.history:
        if what == "init":
            continue
        if what == "centroids":
            t += 1
        J = float(((P - centroids[labels]) ** 2).sum())
        out.append((f"{t}{'a' if what == 'centroids' else 'b'}", J))
    return out


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def figure_std_points(data):
    fig, ax = scatter_canvas()
    draw_points(ax, data.Z)
    set_std_axes(ax)
    return fig


def figure_step(data, labels, centroids, cfg: Config):
    fig, ax = scatter_canvas()
    draw_points(ax, data.Z, labels)
    if centroids is not None:
        if cfg.show_voronoi:
            draw_voronoi(ax, centroids)
        draw_centroids(ax, centroids)
    set_std_axes(ax)
    return fig


def figure_w_trace(trace: list, n: int, cfg: Config):
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    x = np.arange(1, len(trace) + 1)
    y = np.array([objective_value(J, n, cfg) for _, J in trace])
    ax.plot(x, y, color="black", lw=1.5, zorder=3)
    is_a = np.array([name.endswith("a") for name, _ in trace])
    ax.plot(x[is_a], y[is_a], "o", color="black", ms=6, zorder=4, label="after (a): centroids")
    ax.plot(x[~is_a], y[~is_a], "s", color="white", mec="black", mew=1.2, ms=6, zorder=4,
            label="after (b): reassignment")
    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in trace], fontsize=12)
    ax.set_xlim(0.5, len(trace) + 0.5)
    top = float(y.max())
    ax.set_ylim(0, top * 1.15)
    ax.set_xlabel("half-step")
    ax.set_ylabel(OBJECTIVE_SYMBOLS[cfg.objective])
    ax.legend(loc="upper right", frameon=False, fontsize=12, handletextpad=0.4)
    return fig


GRID_SIDE_CM = 4.2
GRID_MARGINS_CM = {"left": 1.3, "right": 0.3, "bottom": 1.3, "top": 0.8, "gap_x": 0.35, "gap_y": 0.9}


def figure_multiple_starts(data, panels: list, K: int, cfg: Config):
    """panels: [(start index, labels renumbered, centroids, objective)] in start order, 2 x 3."""
    m, side = GRID_MARGINS_CM, GRID_SIDE_CM
    width = m["left"] + 3 * side + 2 * m["gap_x"] + m["right"]
    height = m["bottom"] + 2 * side + m["gap_y"] + m["top"]
    fig = new_figure_cm(width, height)
    for i, (s, labels, centroids, value) in enumerate(panels):
        row, col = divmod(i, 3)
        left = m["left"] + col * (side + m["gap_x"])
        bottom = m["bottom"] + (1 - row) * (side + m["gap_y"])
        ax = add_panel(fig, width, height, left, bottom, side, side)
        draw_points(ax, data.Z, labels, s=7, linewidth=0.2)
        draw_centroids(ax, centroids, s=50, linewidth=1.0)
        set_std_axes(ax, labels=False)
        ax.tick_params(labelsize=11)
        if col:
            ax.tick_params(labelleft=False)
        if row == 0:
            ax.tick_params(labelbottom=False)
        ax.set_title(f"{value:.4f}", fontsize=13, pad=3)
    fig.text((m["left"] + 1.5 * side + m["gap_x"]) / width, 0.25 / height, STD_LABELS[0], ha="center",
             va="bottom", fontsize=13)
    fig.text(0.2 / width, (m["bottom"] + side + m["gap_y"] / 2) / height, STD_LABELS[1], rotation=90,
             ha="left", va="center", fontsize=13)
    return fig


PAIR_SIDE_CM = 8.0                       # the square plot area of the scatter canvas (Lecture 10)
PAIR_MARGINS_CM = {"left": 2.0, "right": 0.4, "bottom": 1.7, "top": 0.9, "gap": 0.8}


def figure_two_outcomes(data, panels: list):
    """
    panels: [(labels renumbered, centroids or None, title)], two partitions side by side (multiple_starts: the best
    partition and a local optimum; partitions_pair: a random and the best partition, centroids None = not drawn).
    """
    m, side = PAIR_MARGINS_CM, PAIR_SIDE_CM
    width = m["left"] + 2 * side + m["gap"] + m["right"]
    height = m["bottom"] + side + m["top"]
    fig = new_figure_cm(width, height)
    for i, (labels, centroids, title) in enumerate(panels):
        ax = add_panel(fig, width, height, m["left"] + i * (side + m["gap"]), m["bottom"], side, side)
        draw_points(ax, data.Z, labels)
        if centroids is not None:
            draw_centroids(ax, centroids)
        set_std_axes(ax)
        if i:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
        ax.set_title(title, fontsize=14, loc="left", pad=6)
    return fig


PAIRS_LINE_KWARGS = dict(color=PC_ERROR_COLOR, lw=0.6, zorder=2)      # under the points (zorder 3)
PAIRS_POINT_KWARGS = dict(edgecolor="black", linewidth=0.9, zorder=4)  # the m penguins, on top


def figure_partition(data, labels, pairs=None):
    """
    A partition without centroids, on the scatter canvas (partitions-a-random, -b-best). pairs: indices of penguins
    (one cluster) joined by all their pairwise segments, thin, under the points, the penguins redrawn with a black
    edge (partitions-c-pairs). With pairs = None this is figure_step(data, labels, None, cfg).
    """
    fig, ax = scatter_canvas()
    if pairs is not None:
        for a in range(len(pairs)):
            for b in range(a + 1, len(pairs)):
                i, j = pairs[a], pairs[b]
                ax.plot(data.Z[[i, j], 0], data.Z[[i, j], 1], **PAIRS_LINE_KWARGS)
    draw_points(ax, data.Z, labels)
    if pairs is not None:
        draw_points(ax, data.Z[pairs], labels[pairs], **PAIRS_POINT_KWARGS)
    set_std_axes(ax)
    return fig


def partition_numbers(data, labels: np.ndarray, K: int, name: str) -> list:
    """Report lines: W = sum_k W(C_k) from the pairs (ISL 12.17), MSE = W / (2n), sizes, and the ISL 12.18 check."""
    n = data.n
    w_pairs = isl_w(data.Z, labels, K)
    w_centroids = 2 * within_cluster_ss(data.Z, labels, K)
    ok = abs(w_pairs - w_centroids) <= 1e-12 * w_pairs
    return [f"  {name:<15}: W = sum_k W(C_k) = {w_pairs:.4f} (from the pairs, ISL 12.17); MSE = W / (2n) = "
            f"{w_pairs / (2 * n):.4f}; cluster sizes {np.bincount(labels, minlength=K).tolist()}; "
            f"ISL 12.18: 2 sum_k sum_(i in C_k) ||x_i - xbar_k||^2 = {w_centroids:.4f}, relative difference "
            f"< 1e-12: {'PASS' if ok else 'FAIL'}"]


def figure_reconstruction(data, labels, centroids):
    fig, ax = scatter_canvas()
    for x, k in zip(data.Z, labels):
        ax.plot([x[0], centroids[k, 0]], [x[1], centroids[k, 1]], color=PC_ERROR_COLOR, lw=0.6, alpha=0.8,
                zorder=2)
    draw_points(ax, data.Z, labels)
    draw_centroids(ax, centroids)
    set_std_axes(ax)
    return fig


def figure_elbow(ks, values, pca_value, cfg: Config):
    fig, ax = new_figure_margins_cm(*L6_FIGSIZE_CM, L6_MARGINS_CM)
    ax.plot(ks, values, color="black", lw=1.5, marker="o", ms=6, mec="white", mew=0.6, zorder=4)
    top = float(max(values))
    if pca_value is not None:
        ax.axhline(pca_value, **{**REFERENCE_LINE_KWARGS, "color": PC_ERROR_COLOR, "lw": 1.5},
                   label="PCA, $q = 1$")
        ax.legend(loc="upper right", frameon=False, fontsize=13)
    ax.set_xticks(list(ks))
    ax.set_xlim(min(ks) - 0.5, max(ks) + 0.5)
    ax.set_ylim(0, top * 1.1)
    ax.set_xlabel("number of clusters $K$")
    ax.set_ylabel(OBJECTIVE_SYMBOLS[cfg.objective] + ("$_K$" if cfg.objective == "mse" else ""))
    return fig


RAW_LIMITS_MM = ((30.0, 62.0), (168.0, 234.0))
RAW_PANEL_H_CM = 9.0
RAW_MARGINS_CM = {"left": 2.0, "right": 0.4, "bottom": 1.7, "top": 0.9, "gap": 1.6}


def figure_raw_vs_std(data, raw_labels, raw_centroids, std_labels, std_centroids_mm):
    (x0, x1), (y0, y1) = RAW_LIMITS_MM
    m, h = RAW_MARGINS_CM, RAW_PANEL_H_CM
    w = h * (x1 - x0) / (y1 - y0)                           # equal aspect in mm
    width = m["left"] + 2 * w + m["gap"] + m["right"]
    height = m["bottom"] + h + m["top"]
    fig = new_figure_cm(width, height)
    for i, (labels, centroids, title) in enumerate(((raw_labels, raw_centroids, "raw (mm)"),
                                                     (std_labels, std_centroids_mm, "standardised"))):
        ax = add_panel(fig, width, height, m["left"] + i * (w + m["gap"]), m["bottom"], w, h)
        draw_points(ax, data.X, labels, s=10, linewidth=0.3)
        draw_centroids(ax, centroids, s=70, linewidth=1.2)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.set_xticks([35, 45, 55])
        ax.set_yticks([180, 200, 220])
        ax.set_xlabel(MM_LABELS[0], fontsize=13)
        if i == 0:
            ax.set_ylabel(MM_LABELS[1])
        ax.set_title(title, fontsize=13, loc="left")
    return fig


# ----------------------------------------------------------------------
# Report pieces
# ----------------------------------------------------------------------
def data_lines(data, n_dropped: int) -> list:
    counts = ", ".join(f"{s} {int((data.species == s).sum())}" for s in SPECIES)
    return [
        f"  data           : penguins_raw.csv, cleaned (load_penguins), three species pooled; n = {data.n} "
        f"({n_dropped} more dropped for a missing bill or flipper length); {counts} (species not used to fit)",
        f"  features       : x = bill length (mm), y = flipper length (mm), as L10 points; means "
        f"{data.mean[0]:.4f}, {data.mean[1]:.4f} mm; sd (divisor n) {data.sd[0]:.4f}, {data.sd[1]:.4f} mm "
        f"(variances {data.sd[0] ** 2:.2f}, {data.sd[1] ** 2:.2f} mm^2)",
        "  standardised   : (x_ij - xbar_j) / sd_j, sd with 1/n; drawn on -3..3, equal aspect",
    ]


def sklearn_lines(P: np.ndarray, labels: np.ndarray, wcss: float, K: int, cfg: Config) -> list:
    km = KMeans(n_clusters=K, n_init=cfg.n_starts, random_state=cfg.random_seed).fit(P)
    agree = same_partition(km.labels_, labels)
    rel = abs(km.inertia_ - wcss) / wcss
    return [f"  sklearn        : KMeans(n_clusters={K}, n_init={cfg.n_starts}, random_state={cfg.random_seed}): "
            f"WCSS {km.inertia_:.6f}, ours {wcss:.6f}, relative difference < 1e-9: {'PASS' if rel < 1e-9 else 'FAIL'}; "
            f"same partition up to relabelling: {'PASS' if agree else 'FAIL'}"]


def crosstab_lines(species, labels, K: int, title: str) -> list:
    table = crosstab(species, labels, SPECIES, K)
    header = "| species | " + " | ".join(f"C_{k + 1}" for k in range(K)) + " | total |"
    rule = "|---|" + "---|" * (K + 1)
    rows = [f"| {s} | " + " | ".join(str(v) for v in table[r]) + f" | {table[r].sum()} |"
            for r, s in enumerate(SPECIES)]
    sizes = "| total | " + " | ".join(str(v) for v in table.sum(axis=0)) + f" | {table.sum()} |"
    return [f"  {title}", *[f"    {line}" for line in (header, rule, *rows, sizes)]]


def centroid_lines(centroids: np.ndarray, data, standardised: bool) -> list:
    out = []
    for k, centroid in enumerate(centroids):
        mm = data.to_mm(centroid) if standardised else centroid
        std = centroid if standardised else (centroid - data.mean) / data.sd
        out.append(f"  xbar_{k + 1} ({CLUSTER_COLOR_NAMES[k]}, {CLUSTER_COLORS[k]}): standardised ({std[0]:+.4f}, "
                   f"{std[1]:+.4f}) = ({mm[0]:.2f}, {mm[1]:.2f}) mm")
    return out


def partitions_lines(starts, n: int, cfg: Config, K: int) -> list:
    out = [f"  K = {K}: {len(starts.partitions)} distinct final partition(s) over {len(starts.runs)} starts "
           f"(seeds [{cfg.random_seed}, {K}, s], s = 0..{len(starts.runs) - 1}):"]
    for rank, (key, wcss, count, first) in enumerate(starts.partitions):
        sizes = sorted(np.bincount(np.array(key), minlength=K).tolist(), reverse=True)
        out.append(f"    {'best' if rank == 0 else 'local'}: WCSS {wcss:.6f}, MSE {wcss / n:.6f}, W {2 * wcss:.4f}; "
                   f"{count} start(s), first s = {first}; cluster sizes {sizes}")
    empty = sum(r.empty_events for r in starts.runs)
    out.append(f"    empty clusters re-seeded: {empty} event(s) in {sum(r.empty_events > 0 for r in starts.runs)} "
               "start(s)")
    return out


def renumbered_run(data, run, K: int) -> tuple:
    """(labels, centroids) of a run with the clusters renumbered (penguins/src/cluster_figures.py ORDER_COLUMNS)."""
    perm = relabel_by_centroids(data.Z, run.labels, K, ORDER_COLUMNS)
    centroids = np.empty_like(run.centroids)
    centroids[perm] = run.centroids
    return perm[run.labels], centroids


def multiple_starts_pair(data, starts, n: int, K: int, cfg: Config, lines: list):
    """
    The default layout: the two outcomes side by side, left the best partition, right the lowest of the local
    optima (its first start), each titled with its objective and how many starts end there (all local optima
    counted together). Appends its report lines to lines.
    """
    if len(starts.partitions) < 2:
        raise SystemExit(f"K = {K}: no local optimum over {cfg.n_starts} starts; use layout='grid'")
    _, _, best_count, best_first = starts.partitions[0]
    _, _, _, local_first = starts.partitions[1]
    n_local = sum(count for _, _, count, _ in starts.partitions[1:])
    panels = []
    for s, count in ((best_first, best_count), (local_first, n_local)):
        run = starts.runs[s]
        title = (f"{OBJECTIVE_SYMBOLS[cfg.objective]} {objective_value(run.wcss, n, cfg):.3f} \u00b7 {count} of "
                 f"{cfg.n_starts} starts")
        panels.append((*renumbered_run(data, run, K), title))
    local_values = "; ".join(f"{OBJECTIVE_SYMBOLS[cfg.objective]} {objective_value(w, n, cfg):.6f}, {cnt} start(s), "
                             f"first s = {f}" for _, w, cnt, f in starts.partitions[1:])
    lines += [
        f"  layout         : pair: left the best partition (start s = {best_first}), right the local optimum of start "
        f"s = {local_first} (the lowest of the local optima); both on the scatter canvas, centroids drawn",
        f"  titles         : '{panels[0][2]}' | '{panels[1][2]}'",
        f"  counts         : best {best_count} of {cfg.n_starts} starts; local optima {n_local} of {cfg.n_starts}, "
        f"merged in the right title ({len(starts.partitions) - 1} distinct local partitions: {local_values}); the "
        "right panel draws the first",
    ]
    return figure_two_outcomes(data, panels)


def multiple_starts_grid(data, starts, labels, n: int, K: int, cfg: Config, lines: list):
    """
    The 2 x 3 layout: the first start of each distinct partition (best first), then the next
    starts in order up to n_panels, drawn in start order with the objective above each.
    """
    chosen = [first for _, _, _, first in starts.partitions][:cfg.n_panels]
    for s in range(len(starts.runs)):
        if len(chosen) >= cfg.n_panels:
            break
        if s not in chosen:
            chosen.append(s)
    panels = [(s, *renumbered_run(data, starts.runs[s], K), objective_value(starts.runs[s].wcss, n, cfg))
              for s in sorted(chosen)]
    lines.append(f"  layout         : grid, starts {sorted(chosen)} (start order; {OBJECTIVE_SYMBOLS[cfg.objective]} "
                 "above each): " + ", ".join(f"s = {s}: {v:.4f}" + (" (best)" if same_partition(lab, labels)
                                                                    else " (local optimum)")
                                             for s, lab, _, v in panels))
    return figure_multiple_starts(data, panels, K, cfg)


# ----------------------------------------------------------------------
# The animation (figure="animation")
# ----------------------------------------------------------------------
ANIM_CAPTIONS = {
    "data": "Data",
    "init": "Step 1: assign each penguin to a random cluster",
    "a": "Step 2(a): move each centroid to the mean of its cluster",
    "b": "Step 2(b): assign each penguin to the nearest centroid",
    "converged": "Converged: no penguin changes cluster",
}
CARD_TEXT = "another random start"
RING_KWARGS = dict(s=60, facecolors="none", edgecolors="black", linewidths=1.3, zorder=6)
ITERATION_GAP_CM = 0.05                 # line 2 ("iteration t"): at the plot area's left edge, this far below line 1
TRACE_MARGINS_CM = {"gap": 1.9, "width": 7.0, "right": 0.4}   # the trace panel, right of the scatter canvas


# ----------------------------------------------------------------------
# The phases of a run
# ----------------------------------------------------------------------
@dataclass
class Phase:
    kind: str                     # "data", "init", "a", "b" or "converged"
    labels: np.ndarray = None     # cluster of each penguin (final numbering), None: grey
    centroids: np.ndarray = None  # K x 2 (final numbering), None: not drawn
    iteration: int = 0
    changed: np.ndarray = None    # (b): the penguins whose cluster changes
    mse: float = None             # (a), (b): J(C, xbar) / n after the half-step


def run_phases(Z: np.ndarray, run, K: int) -> list:
    """
    The phases of one K-means run (penguins/src/clustering.py history), labels and centroids renumbered with the final
    partition's numbering (ORDER_COLUMNS, as kmeans_steps). The last (b) of a converged run is "converged".
    """
    perm = relabel_by_centroids(Z, run.labels, K, ORDER_COLUMNS)

    def renumber(centroids):
        out = np.empty_like(centroids)
        out[perm] = centroids
        return out

    phases = [Phase("data")]
    t = 0
    for what, labels, centroids in run.history:
        lab = perm[labels]
        if what == "init":
            phases.append(Phase("init", lab))
            continue
        centroids = renumber(centroids)
        mse = float(((Z - centroids[lab]) ** 2).sum()) / len(Z)
        if what == "centroids":
            t += 1
            phases.append(Phase("a", lab, centroids, t, mse=mse))
        else:
            changed = lab != phases[-1].labels
            kind = "converged" if not changed.any() else "b"
            phases.append(Phase(kind, lab, centroids, t, changed, mse))
    return phases


def animation_timeline(runs: list, cfg: Config) -> list:
    """
    One dict per video frame: run (index in runs), phase (index in runs[run], -1 on the card), labels, centroids,
    alpha (centroid opacity), rings (mask or None), caption (list of lines), trace (number of trace points drawn),
    card (the title card).
    """
    n = lambda seconds: max(1, int(round(seconds * cfg.anim_fps)))
    smooth = cfg.anim_style == "smooth"
    frames = []
    for r, phases in enumerate(runs):
        if r > 0:
            frames += [dict(run=r, phase=-1, card=True)] * n(cfg.anim_card_s)
        n_trace, previous_centroids = 0, None
        for j, ph in enumerate(phases):
            caption = [ANIM_CAPTIONS[ph.kind]] + ([f"iteration {ph.iteration}"] if ph.kind in ("a", "b") else [])
            base = dict(run=r, phase=j, card=False, labels=ph.labels, centroids=ph.centroids, alpha=1.0, rings=None,
                        caption=caption, trace=n_trace)
            if ph.kind == "a":
                if smooth:                                      # glide (or fade in), then the hold
                    steps = n(cfg.anim_glide_s)
                    for i in range(1, steps + 1):
                        e = ease(i / steps)
                        if previous_centroids is None:
                            frames.append({**base, "alpha": e})
                        else:
                            frames.append({**base, "centroids": previous_centroids + e * (ph.centroids - previous_centroids)})
                n_trace += 1                                    # the 'a' point once the centroids have stopped
                frames += [{**base, "trace": n_trace}] * n(cfg.anim_hold_s)
                previous_centroids = ph.centroids
            elif ph.kind == "b":
                n_trace += 1
                rings = ph.changed if ph.changed.any() else None
                if smooth:
                    frames += [{**base, "trace": n_trace, "rings": rings}] * n(cfg.anim_ring_s)
                    frames += [{**base, "trace": n_trace}] * n(cfg.anim_hold_s)
                else:
                    frames += [{**base, "trace": n_trace, "rings": rings}] * n(cfg.anim_hold_s)
            elif ph.kind == "converged":
                n_trace += 1
                frames += [{**base, "trace": n_trace}] * n(cfg.anim_final_hold_s)
            else:                                               # data, init
                frames += [base] * n(cfg.anim_hold_s)
    return frames


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def build_animation(Z: np.ndarray, runs: list, frames: list, cfg: Config):
    """(figure, update(i)): the canvas of kmeans_steps (plus the trace panel); update draws frame i."""
    K = cfg.K
    if cfg.anim_show_trace:                                          # the scatter canvas, widened to the right
        m, t = SCATTER_MARGINS_CM, TRACE_MARGINS_CM
        width = m["left"] + SCATTER_SIDE_CM + m["right"] + t["gap"] + t["width"] + t["right"]
        height = m["bottom"] + SCATTER_SIDE_CM + m["top"]
        fig = new_figure_cm(width, height)
        ax = add_panel(fig, width, height, m["left"], m["bottom"], SCATTER_SIDE_CM, SCATTER_SIDE_CM)
    else:
        fig, ax = scatter_canvas()
        width, height = fig.get_size_inches() / CM
    draw_points(ax, Z)                                          # the points, recoloured frame by frame
    points = ax.collections[-1]
    draw_centroids(ax, np.zeros((K, 2)))                        # one square per centroid, moved frame by frame
    centroid_marks = ax.collections[-K:]
    rings = ax.scatter(np.empty(0), np.empty(0), **RING_KWARGS)
    set_std_axes(ax)
    voronoi_lines = []
    caption = fig.text(CAPTION_XY_CM[0] / width, 1 - CAPTION_XY_CM[1] / height, "", ha="left", va="top",
                       fontsize=cfg.anim_caption_fontsize)
    line_cm = cfg.anim_caption_fontsize / 72 * 2.54 * 1.2                # one line of the caption, in cm
    iteration = fig.text(SCATTER_MARGINS_CM["left"] / width,
                         1 - (CAPTION_XY_CM[1] + line_cm + ITERATION_GAP_CM) / height, "", ha="left", va="top",
                         fontsize=cfg.anim_caption_fontsize)
    card = ax.text(0.5, 0.5, CARD_TEXT, transform=ax.transAxes, ha="center", va="center", fontsize=16,
                   visible=False)
    grey = np.array(to_rgba(PC_POINT_COLOR))
    palette = np.array([to_rgba(c) for c in CLUSTER_COLORS])

    trace = None
    if cfg.anim_show_trace:
        m, t = SCATTER_MARGINS_CM, TRACE_MARGINS_CM
        left = m["left"] + SCATTER_SIDE_CM + m["right"] + t["gap"]
        tax = add_panel(fig, width, height, left, m["bottom"], t["width"], SCATTER_SIDE_CM)
        n_max = max(sum(ph.kind in ("a", "b", "converged") for ph in phases) for phases in runs)
        tax.set_xticks(np.arange(1, n_max + 1, 2))                 # one tick per iteration, at its (a) point
        tax.set_xticklabels([str(t) for t in range(1, (n_max + 1) // 2 + 1)])
        tax.set_xticks(np.arange(2, n_max + 1, 2), minor=True)      # the (b) points
        tax.set_xlim(0.5, n_max + 0.5)
        top = max(ph.mse for phases in runs for ph in phases if ph.mse is not None)
        tax.set_ylim(0, np.ceil(top * 1.08 * 2) / 2)
        tax.set_xlabel("iteration")
        tax.set_ylabel("MSE")
        line, = tax.plot([], [], color="black", lw=1.5, zorder=3)
        dots_a, = tax.plot([], [], "o", color="black", ms=6, zorder=4)
        dots_b, = tax.plot([], [], "s", color="white", mec="black", mew=1.2, ms=6, zorder=4)
        values = [np.array([ph.mse for ph in phases if ph.mse is not None]) for phases in runs]
        trace = (line, dots_a, dots_b, values)

    def update(i: int):
        f = frames[i]
        card.set_visible(f["card"])
        points.set_visible(not f["card"])
        for line in voronoi_lines:
            line.remove()
        voronoi_lines.clear()
        if f["card"]:
            caption.set_text("")
            iteration.set_text("")
            rings.set_offsets(np.empty((0, 2)))
            for mark in centroid_marks:
                mark.set_visible(False)
            if trace:
                for artist in trace[:3]:
                    artist.set_data([], [])
            return []
        caption.set_text(f["caption"][0])
        iteration.set_text(f["caption"][1] if len(f["caption"]) > 1 else "")
        labels = f["labels"]
        points.set_facecolor(np.tile(grey, (len(Z), 1)) if labels is None else palette[labels])
        centroids = f["centroids"]
        for k, mark in enumerate(centroid_marks):
            mark.set_visible(centroids is not None)
            if centroids is not None:
                mark.set_offsets(centroids[k:k + 1])
                mark.set_alpha(f["alpha"])
        if centroids is not None and cfg.show_voronoi:
            before = len(ax.lines)
            draw_voronoi(ax, centroids)
            voronoi_lines.extend(ax.lines[before:])
        rings.set_offsets(Z[f["rings"]] if f["rings"] is not None else np.empty((0, 2)))
        if trace:
            line, dots_a, dots_b, values = trace
            y = values[f["run"]][:f["trace"]]
            x = np.arange(1, len(y) + 1)
            line.set_data(x, y)
            dots_a.set_data(x[0::2], y[0::2])
            dots_b.set_data(x[1::2], y[1::2])
        return []

    return fig, update


def animation_stem(cfg: Config) -> str:
    stem = f"{PREFIX}_anim" + ("_two_starts" if len(cfg.anim_starts) > 1 else "")
    stem += "_discrete" if cfg.anim_style == "discrete" else ""
    stem += "_trace" if cfg.anim_show_trace else ""
    stem += "_voronoi" if cfg.show_voronoi else ""
    return stem


def make_animation(data, n_dropped: int, cfg: Config) -> None:
    """The entry figure="animation": the GIF, its still (the last frame) and its report."""
    if cfg.anim_style not in ("smooth", "discrete"):
        raise SystemExit(f"anim_style must be 'smooth' or 'discrete', not {cfg.anim_style!r}")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    Z, K = data.Z, cfg.K
    stem = animation_stem(cfg)
    run_objects = [kmeans(Z, K, np.random.default_rng(start_seed(cfg.random_seed, K, s))) for s in cfg.anim_starts]
    runs = [run_phases(Z, run, K) for run in run_objects]
    frames = animation_timeline(runs, cfg)

    log = Report()
    log.rule(f"Lecture 11: K-means animation ({stem}, L11_penguin_kmeans.py)")
    log(f"  data           : penguins_raw.csv, cleaned (load_penguins), n = {data.n} ({n_dropped} more dropped); "
        "bill length (x) and flipper length (y), standardised (1/n)")
    log(f"  settings       : K = {K}, starts {list(cfg.anim_starts)}, random_seed {cfg.random_seed}, style {cfg.anim_style}, "
        f"show_trace {cfg.anim_show_trace}, show_voronoi {cfg.show_voronoi}, loop {cfg.anim_loop}")
    log(f"  timing         : {cfg.anim_fps} frames/s; hold {cfg.anim_hold_s:g} s, final hold {cfg.anim_final_hold_s:g} s"
        + (f", glide {cfg.anim_glide_s:g} s (cubic ease-in-out), ring {cfg.anim_ring_s:g} s" if cfg.anim_style == "smooth" else "")
        + (f", title card {cfg.anim_card_s:g} s" if len(cfg.anim_starts) > 1 else ""))
    for s, run, phases in zip(cfg.anim_starts, run_objects, runs):
        log(f"  run, start {s:<3} : seed {start_seed(cfg.random_seed, K, s)}, {run.n_iter} iterations "
            f"(converged {run.converged}), empty clusters re-seeded {run.empty_events}, final MSE "
            f"{run.wcss / data.n:.4f}; numbering of its final partition")
        for ph in phases:
            sizes = np.bincount(ph.labels, minlength=K).tolist() if ph.labels is not None else "-"
            what = {"data": "data", "init": "step 1", "a": f"{ph.iteration}(a)", "b": f"{ph.iteration}(b)",
                    "converged": f"{ph.iteration}(b) converged"}[ph.kind]
            extra = ""
            if ph.kind in ("b", "converged"):
                extra = f", {int(ph.changed.sum())} penguins change cluster"
            if ph.mse is not None:
                extra += f", MSE {ph.mse:.4f}"
            log(f"    {what:<16}: cluster sizes {sizes}{extra}")

    fig, update = build_animation(Z, runs, frames, cfg)
    if cfg.minimal:
        strip_text(fig)                     # the per-frame texts are removed too; update() then sets them unseen
    w_px, h_px = (int(v) for v in fig.get_size_inches() * cfg.anim_dpi)
    movie = animation.FuncAnimation(fig, update, frames=len(frames), blit=False)
    suffix = "_minimal" if cfg.minimal else ""
    gif = cfg.out_dir / f"{stem}{suffix}.gif"
    movie.save(gif, writer=LoopingPillowWriter(fps=cfg.anim_fps, loop=cfg.anim_loop), dpi=cfg.anim_dpi)
    plt.close(fig)
    with Image.open(gif) as im:
        stored = im.n_frames
    size_mb = gif.stat().st_size / 1e6
    log(f"  {gif.name:<36}: {len(frames)} frames at {cfg.anim_fps} frames/s = {len(frames) / cfg.anim_fps:.2f} s "
        f"({stored} stored in the GIF: Pillow merges identical consecutive frames), {size_mb:.2f} MB, "
        f"{w_px} x {h_px} px at {cfg.anim_dpi} dpi ({fig.get_size_inches()[0] / CM:.1f} x "
        f"{fig.get_size_inches()[1] / CM:.1f} cm), {'loops' if cfg.anim_loop else 'plays once'}")
    if size_mb > cfg.anim_max_gif_mb:
        log(f"  WARNING        : the GIF is larger than {cfg.anim_max_gif_mb:g} MB: lower dpi or fps")
    if cfg.anim_also_mp4:
        if shutil.which("ffmpeg") and animation.FFMpegWriter.isAvailable():
            fig, update = build_animation(Z, runs, frames, cfg)
            if cfg.minimal:
                strip_text(fig)
            writer = animation.FFMpegWriter(fps=cfg.anim_fps, codec="libx264",
                                            extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"])
            mp4 = cfg.out_dir / f"{stem}{suffix}.mp4"
            animation.FuncAnimation(fig, update, frames=len(frames), blit=False).save(mp4, writer=writer,
                                                                                    dpi=cfg.anim_dpi)
            plt.close(fig)
            log(f"  {mp4.name:<36}: {mp4.stat().st_size / 1e6:.2f} MB, H.264 (-preset veryfast)")
        else:
            log("  mp4            : not made, ffmpeg is not installed")

    fig, update = build_animation(Z, runs, frames, cfg)                   # the still: the last frame
    update(len(frames) - 1)
    warnings = save_pdf(fig, cfg.out_dir, f"{stem}_still", minimal=cfg.minimal)
    plt.close(fig)
    log(f"  {stem}_still{'_minimal' if cfg.minimal else ''}.pdf: the last frame; figure warnings: "
        + ("; ".join(warnings) if warnings else "none"))
    log.write(cfg.out_dir / f"{stem}{'_minimal' if cfg.minimal else ''}.txt")


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    data, n_dropped = load_data()
    n = data.n
    cache = {}

    def best(K, raw=False):
        if (K, raw) not in cache:
            cache[(K, raw)] = best_kmeans(data.X if raw else data.Z, K, cfg.n_starts, cfg.random_seed, raw)
        return cache[(K, raw)]

    for overrides in figure_set:
        settings = dict(overrides)
        figure = settings.pop("figure")
        c = replace(cfg, **settings)
        if figure == "animation":                  # the GIF of slide 27: its own report, no best-of starts needed
            make_animation(data, n_dropped, c)
            continue
        K = c.K
        suffix = "_minimal" if c.minimal else ""
        lines = [f"=== L11 penguin K-means: {PREFIX}_{figure}{suffix} ===", *data_lines(data, n_dropped)]
        warnings = []
        starts, labels, centroids = best(K)
        wcss = within_cluster_ss(data.Z, labels, K)
        if figure == "std_points":
            fig = figure_std_points(data)
            stem = f"{PREFIX}_std_points"
            warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
            plt.close(fig)
        elif figure in ("partitions", "partitions_pair"):
            # The random partition: the random assignment (step 1) of the steps run, numbered as its layer 01-init
            # (taken from step_layers itself, so the two can never differ); the best partition: that of the
            # reconstruction figure and of the last steps layer.
            s = choose_steps_start(starts, c)
            random_labels = step_layers(data.Z, starts.runs[s], K)[1][1]
            lines += [
                f"  random         : the random assignment of start s = {s} (seed {start_seed(c.random_seed, K, s)}), "
                "the run of kmeans_steps, numbered as its layer 01-init",
                f"  best           : the best of {c.n_starts} starts, K = {K} (the partition of reconstruction and "
                "of the last steps layer)",
                *partition_numbers(data, random_labels, K, "random"),
                *partition_numbers(data, labels, K, "best"),
            ]
            if figure == "partitions":
                stem = f"{PREFIX}_partitions"
                k = c.pairs_cluster - 1
                members = np.flatnonzero(labels == k)
                rng = np.random.default_rng([c.random_seed, K, c.pairs_cluster, c.pairs_m])
                pairs = np.sort(rng.choice(members, size=c.pairs_m, replace=False))
                n_seg = c.pairs_m * (c.pairs_m - 1) // 2
                lines += [
                    f"  pairs          : cluster C_{c.pairs_cluster} ({CLUSTER_COLOR_NAMES[k]}, {len(members)} "
                    f"penguins), m = {c.pairs_m} drawn with np.random.default_rng([{c.random_seed}, {K}, "
                    f"{c.pairs_cluster}, {c.pairs_m}]).choice (no replacement), joined by all {n_seg} pairwise "
                    f"segments ({PC_ERROR_COLOR}, under the points), black point edges",
                    *[f"    row {data.rows[i]:3d} (index {i:3d}), {data.species[i]:9s}: standardised "
                      f"({data.Z[i, 0]:+.4f}, {data.Z[i, 1]:+.4f}) = ({data.X[i, 0]:.1f}, {data.X[i, 1]:.1f}) mm"
                      for i in pairs],
                    f"    the {n_seg} squared distances sum to "
                    f"{((data.Z[pairs][:, None] - data.Z[pairs][None]) ** 2).sum() / 2:.4f} (each pair once)",
                    "  layers         : 3, one canvas and one set of axes (the scatter canvas of std_points)",
                ]
                for name, pts in (("a-random", None), ("b-best", None), ("c-pairs", pairs)):
                    lab = random_labels if name == "a-random" else labels
                    fig = figure_partition(data, lab, pts)
                    warnings += save_pdf(fig, c.out_dir, f"{stem}-{name}", minimal=c.minimal)
                    plt.close(fig)
                    lines.append(f"    {stem}-{name}{suffix}")
            else:
                stem = f"{PREFIX}_partitions_pair"
                titles = ("A random partition", "A good partition")
                fig = figure_two_outcomes(data, [(random_labels, None, titles[0]), (labels, None, titles[1])])
                lines.append(f"  layout         : pair, left the random partition, right the best; titles "
                             f"'{titles[0]}' | '{titles[1]}' (full version only)")
                warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
                plt.close(fig)
        elif figure in ("steps", "w_trace"):
            s = choose_steps_start(starts, c)
            run = starts.runs[s]
            changing = run.n_iter - (1 if run.converged else 0)
            lines += [
                f"  run            : K = {K}, start s = {s} (seed {start_seed(c.random_seed, K, s)}), "
                f"{'chosen by the rule' if c.steps_start is None else 'Config.steps_start'}: the first start of "
                f"the best partition with at least {c.steps_min_iterations} iterations",
                f"  iterations     : {run.n_iter} (a) + (b) passes, {changing} of which change the assignments, the "
                f"last one confirming; converged {run.converged}; empty clusters re-seeded {run.empty_events}",
                f"  final          : WCSS {run.wcss:.6f} = best of {c.n_starts} starts "
                f"({'PASS' if np.isclose(run.wcss, starts.runs[starts.best_index].wcss) else 'FAIL'}); same "
                f"partition as the best: {'PASS' if same_partition(run.labels, labels) else 'FAIL'}",
                f"  numbering      : the final partition's (centroid flipper length, then bill length), applied "
                "to every layer",
            ]
            trace = trace_values(data.Z, run)
            values = [J for _, J in trace]
            monotone = all(b <= a + 1e-12 for a, b in zip(values, values[1:]))
            lines += [f"  objective      : J(C, xbar) after each half-step, as {c.objective} "
                      f"({OBJECTIVE_SYMBOLS[c.objective]}): " + ", ".join(
                          f"{name} {objective_value(J, n, c):.4f}" for name, J in trace),
                      f"  monotone       : never increases: {'PASS' if monotone else 'FAIL'}; the last two equal "
                      f"(flat end): {'PASS' if np.isclose(values[-1], values[-2]) else 'FAIL'}"]
            if figure == "steps":
                layers = step_layers(data.Z, run, K)
                lines.append(f"  layers         : {len(layers)}, one canvas and one set of axes"
                             + ("; Voronoi boundaries on" if c.show_voronoi else ""))
                for i, (name, lab, layer_centroids) in enumerate(layers):
                    stem = f"{PREFIX}_steps-{i:02d}-{name}"
                    if c.show_voronoi:
                        stem += "-voronoi"
                    fig = figure_step(data, lab, layer_centroids, c)
                    warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
                    plt.close(fig)
                    sizes = np.bincount(lab, minlength=K).tolist() if lab is not None else "-"
                    lines.append(f"    {stem}{suffix}: cluster sizes {sizes}")
                stem = f"{PREFIX}_steps" + ("-voronoi" if c.show_voronoi else "")
            else:
                fig = figure_w_trace(trace, n, c)
                stem = f"{PREFIX}_w_trace"
                warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
                plt.close(fig)
        elif figure == "multiple_starts":
            stem = f"{PREFIX}_multiple_starts" + ("" if c.layout == "pair" else "-grid")
            lines += partitions_lines(starts, n, c, K)
            if len(starts.partitions) == 1:
                lines.append(f"  K = {K}: every start reaches the same optimum; other K:")
                for K2 in c.local_optima_ks:
                    lines += partitions_lines(best(K2)[0], n, c, K2)
            if c.layout == "pair":
                fig = multiple_starts_pair(data, starts, n, K, c, lines)
            else:
                fig = multiple_starts_grid(data, starts, labels, n, K, c, lines)
            warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
            plt.close(fig)
        elif figure == "reconstruction":
            stem = f"{PREFIX}_reconstruction"
            per_point = ((data.Z - centroids[labels]) ** 2).sum(axis=1)
            mse = {K2: within_cluster_ss(data.Z, best(K2)[1], K2) / n for K2 in c.elbow_ks}
            sk = {K2: KMeans(n_clusters=K2, n_init=c.n_starts, random_state=c.random_seed).fit(data.Z).inertia_ / n
                  for K2 in c.elbow_ks}
            pca = fit_pca(data.Z)
            pca_mse = float(((data.Z - pca.reconstruct(pca.scores[:, :1], 1)) ** 2).sum(axis=1).mean())
            r = float(np.corrcoef(data.X.T)[0, 1])
            below = [K2 for K2 in c.elbow_ks if mse[K2] < pca_mse]
            w_pairs = isl_w(data.Z, labels, K)
            lines += [
                f"  figure         : K = {K}, the best of {c.n_starts} starts; each penguin joined to its centroid "
                f"(segments in {PC_ERROR_COLOR}, the PCA reconstruction-error red)",
                *centroid_lines(centroids, data, True),
                f"  MSE_{K}          : (1/n) sum_k sum_(i in C_k) ||x_i - xbar_k||^2 = {per_point.mean():.6f} "
                f"(standardised units)",
                "  MSE_K, best of the starts (ours) and sklearn KMeans(n_init = n_starts), K = 1..10:",
                *[f"    K = {K2:2d}: {mse[K2]:.6f}   sklearn {sk[K2]:.6f}   "
                  f"({'equal' if np.isclose(mse[K2], sk[K2], rtol=1e-9, atol=0) else 'ours ' + ('higher' if mse[K2] > sk[K2] else 'lower') + f' by {mse[K2] - sk[K2]:.2e}'})"
                  for K2 in c.elbow_ks],
                f"  MSE_1          : equals tr(S_X) = 2 for standardised data (two features of variance 1), "
                f"|MSE_1 - 2| < 1e-12: {'PASS' if abs(mse[1] - 2.0) < 1e-12 else 'FAIL'}",
                f"  PCA, q = 1     : reconstruction MSE on the same standardised data {pca_mse:.6f}; lambda_2 = "
                f"{pca.eigenvalues[1]:.6f}; 1 - r = {1 - r:.6f} (r = {r:.6f}); equal within 1e-12: "
                f"{'PASS' if abs(pca_mse - pca.eigenvalues[1]) < 1e-12 and abs(pca_mse - (1 - r)) < 1e-12 else 'FAIL'}",
                f"  comparison     : the smallest K with MSE_K below the PCA q = 1 MSE is K = "
                f"{below[0] if below else 'none in 1..10'} (MSE_{below[0] if below else ''} = "
                f"{mse[below[0]]:.4f} < {pca_mse:.4f}); K = 3 gives {mse[3]:.4f}, K = 4 {mse[4]:.4f}"
                if below else "  comparison     : no K in the range is below the PCA q = 1 MSE",
                f"  ISL 12.18      : sum_k W(C_k) from the pairs (1/|C_k|) sum_(i,i') ||x_i - x_i'||^2 = "
                f"{w_pairs:.8f}; 2 sum_k sum_i ||x_i - xbar_k||^2 = {2 * wcss:.8f}; relative difference < 1e-12: "
                f"{'PASS' if abs(w_pairs - 2 * wcss) <= 1e-12 * w_pairs else 'FAIL'}; per cluster: "
                + ", ".join(f"C_{k + 1} {isl_w(data.Z[labels == k], np.zeros((labels == k).sum(), int), 1):.4f} vs "
                            f"{2 * within_cluster_ss(data.Z[labels == k], np.zeros((labels == k).sum(), int), 1):.4f}"
                            for k in range(K)),
                *sklearn_lines(data.Z, labels, wcss, K, c),
            ]
            fig = figure_reconstruction(data, labels, centroids)
            warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
            plt.close(fig)
        elif figure in ("elbow", "elbow-pca"):
            stem = f"{PREFIX}_{figure}"
            # The true minimum found for each K: the lower WCSS of our best of n_starts and scikit-learn's.
            ours = {K2: within_cluster_ss(data.Z, best(K2)[1], K2) for K2 in c.elbow_ks}
            theirs = {K2: float(KMeans(n_clusters=K2, n_init=c.n_starts, random_state=c.random_seed)
                                .fit(data.Z).inertia_) for K2 in c.elbow_ks}
            source = {K2: "ours" if ours[K2] <= theirs[K2] * (1 + 1e-12) else "sklearn" for K2 in c.elbow_ks}
            wcss_min = {K2: min(ours[K2], theirs[K2]) for K2 in c.elbow_ks}
            values = [objective_value(wcss_min[K2], n, c) for K2 in c.elbow_ks]
            decreasing = all(b < a for a, b in zip(values, values[1:]))
            pca = fit_pca(data.Z)
            pca_value = objective_value(pca.eigenvalues[1] * n, n, c) if figure == "elbow-pca" else None
            lines += [f"  plotted        : {OBJECTIVE_SYMBOLS[c.objective]}_K = the lower of our best of {c.n_starts} "
                      f"starts and sklearn KMeans(n_clusters=K, n_init={c.n_starts}, random_state={c.random_seed}) "
                      "(equal within a relative 1e-12: ours):",
                      *[f"    K = {K2:2d}: {objective_value(wcss_min[K2], n, c):.6f}  from {source[K2]:7s} (ours "
                        f"{objective_value(ours[K2], n, c):.6f}, sklearn {objective_value(theirs[K2], n, c):.6f})"
                        for K2 in c.elbow_ks],
                      f"  decreasing     : strictly, K = 1..{max(c.elbow_ks)}: {'PASS' if decreasing else 'FAIL'}"]
            if pca_value is not None:
                lines.append(f"  PCA line       : q = 1 reconstruction error on the same data, lambda_2 = "
                             f"{pca.eigenvalues[1]:.6f} (as {OBJECTIVE_SYMBOLS[c.objective]}: {pca_value:.4f})")
            fig = figure_elbow(c.elbow_ks, values, pca_value, c)
            warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
            plt.close(fig)
        elif figure == "raw_vs_std":
            stem = f"{PREFIX}_raw_vs_std"
            raw_starts, raw_labels, raw_centroids = best(K, raw=True)
            raw_wcss = within_cluster_ss(data.X, raw_labels, K)
            lines += [
                f"  raw (left)     : K-means K = {K} on the raw features (mm), best of {c.n_starts} starts (seeds "
                f"[{c.random_seed}, {K}, s, 1]); WCSS {raw_wcss:.4f} mm^2; {len(raw_starts.partitions)} distinct "
                "partition(s)",
                *centroid_lines(raw_centroids, data, False),
                *sklearn_lines(data.X, raw_labels, raw_wcss, K, c),
                f"  standardised (right): the partition of the other figures, centroids mapped back to mm",
                *centroid_lines(centroids, data, True),
                f"  agreement      : the two partitions put {int(np.sum(raw_labels == labels))} of {n} penguins in "
                "the cluster with the same number (numbering by centroid, see the docstring)",
                *crosstab_lines(data.species, raw_labels, K, "species x cluster, raw (mm):"),
                *crosstab_lines(data.species, labels, K, "species x cluster, standardised:"),
            ]
            fig = figure_raw_vs_std(data, raw_labels, raw_centroids, labels, data.to_mm(centroids))
            warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
            plt.close(fig)
        else:
            raise ValueError(f"unknown figure {figure!r}")
        lines.append(f"  colours        : clusters C_1..C_{K} " + ", ".join(
            f"{CLUSTER_COLOR_NAMES[k]} {CLUSTER_COLORS[k]}" for k in range(K)) + "; points without a cluster dark "
            "grey #555555; " + ("no centroids drawn" if figure.startswith("partitions")
                                else "centroids squares with a black edge"))
        lines.append(f"  figure         : PDF{', minimal' if c.minimal else ''}")
        lines.append("  figure warnings: " + ("; ".join(warnings) if warnings else "none"))
        log = Report()
        log("\n".join(lines))
        c.out_dir.mkdir(parents=True, exist_ok=True)
        log.write(c.out_dir / f"{stem}{suffix}.txt")
    plt.show()


if __name__ == "__main__":
    main()
