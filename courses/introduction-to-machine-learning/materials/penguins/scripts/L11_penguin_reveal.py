"""
Lecture 11 (Clustering), slide 38: the reveal. The penguins were clustered
without their species; now the species are shown next to the clusters, and
counted against them.

Slide figure (the default FIGURE_SET makes it, with its family; _minimal:
no text, same canvas as the full version; results/, PDF, with a report):
    L11_penguin_reveal3-c-species_minimal  slide 38: three panels side by side,
                                        each 7 cm square, axes -3..3
                                        standardised: panel 1 the K-means
                                        clusters (K = 3, standardised data,
                                        the partition of
                                        L11_penguin_kmeans.py, centroids as
                                        squares), panel 2 the K = 3 cut of
                                        hierarchical clustering, complete
                                        linkage, Euclidean distance (exactly
                                        the clusters of
                                        L11_penguin_hierarchical_cut-k3), no
                                        centroids, panel 3 the penguins
                                        coloured by species (species palette)
                                        with the species markers (circle,
                                        square, triangle: common/plot_style.py
                                        SPECIES_MARKERS, sizes matched to the
                                        same drawn area); full version titled
                                        "K-means", "Hierarchical (complete)",
                                        "Species"
The family's layers a-kmeans (panel 1 only) and b-hierarchical (panels 1
and 2) are written too but not placed; empty slots stay blank (axes
hidden), so the three layers overlay. Legends: C_1 C_2 C_3 above panels 1
and 2, the species above panel 3; the panel titles sit above the legends
(dropped, with all text, in _minimal). The family has its own report
(L11_penguin_reveal3_minimal.txt): the label checks against
reveal-clusters and cut-k3, the cluster sizes, the misassigned counts of
the four methods (with the percentages of slide 38: 15 = 4.4 % for K-means,
23 = 6.7 % for complete linkage) and the K-means / complete disagreements.

Not on the slides (commented FIGURE_SET entries; minimal = False
gives the full versions):
    L11_penguin_reveal-clusters   left the K-means clusters, right an empty
                                  panel (its axes hidden)
    L11_penguin_reveal-species    the same, and right the penguins coloured
                                  by species, in the legend too
The two are layers of one build (same canvas, same axes), with their own
report L11_penguin_reveal[_minimal].txt (the cross-tables in Markdown). The
species is used here only, after the fit, to colour and to count.

Table: results/L11_penguin_reveal_crosstables.csv, written on every run
(method, species, the counts in C_1, C_2, C_3, total; also without the reveal
family), and the same tables in Markdown in the reveal
report, for four methods, all on the 342 penguins with K = 3:
K-means on the standardised data, K-means on the raw data (mm), and the
K = 3 cuts of hierarchical clustering with complete and with single linkage
(standardised data, Euclidean distance). Clusters numbered by centroid
flipper length, then bill length (penguins/src/cluster_figures.py), so the column
C_k of one method is not "the same" cluster as C_k of another. No adjusted
Rand index (not in the lecture).

Data and method: penguins/src/cluster_figures.py load_data() and best_kmeans()
(the same function and seeds as L11_penguin_kmeans.py, so the partition is
the same), hierarchical_cut() (as L11_penguin_hierarchical.py).

Layout: two square panels of 7 cm, axes -3..3 standardised, equal aspect,
legends above the panels; reveal3: three such panels, the same margins and
gap, the top margin raised to fit the titles above the legends.

Config.families picks the families an entry makes: "reveal3" (its three
layers and its report; the default) and "reveal" (its two layers and its
report). The cross-table CSV is written whatever the families.

Randomness: the K-means starts only (random_seed = 5122026, see
penguins/src/cluster_figures.py).

Notation: C_k the k-th cluster; species are the penguins' labels, never used
by the clustering.

Run: python materials/penguins/scripts/L11_penguin_reveal.py (about 2 s).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from scipy.cluster.hierarchy import fcluster, linkage

# Make materials/ importable (for common/ and penguins/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from penguins.src.clustering import crosstab  # noqa: E402
from common.data_io import Report  # noqa: E402
from common.plot_style import (  # noqa: E402
    CLUSTER_COLOR_NAMES, CLUSTER_COLORS, SPECIES_COLORS, SPECIES_MARKERS, apply_style, new_figure_cm, save_pdf,
)
from penguins.src.cluster_figures import (  # noqa: E402
    POINT_KWARGS, add_panel, best_kmeans, draw_centroids, draw_points, hierarchical_cut, hierarchical_labels,
    load_data, set_std_axes,
)
from penguins.src.data import RESULTS_DIR, SPECIES  # noqa: E402

PREFIX = "L11_penguin_reveal"


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    K: int = 3
    n_starts: int = 100                  # K-means starts (as L11_penguin_kmeans.py)
    random_seed: int = 5122026
    show_centroids: bool = True          # the K-means centroids on the clusters panel
    minimal: bool = True                 # True: no text at all; <stem>_minimal.pdf (the slides); False: full versions
    families: tuple = ("reveal3",)       # which figure families (with their reports) this entry makes: "reveal",
                                         # "reveal3" (the cross-table CSV is written in any case)
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One run per entry, each overriding CONFIG. The default makes exactly the figure of the Lecture 11 slides:
# reveal3-c-species_minimal (slide 38; the family also writes its layers a and b, not placed).
FIGURE_SET = [
    dict(),
    # Not on the slides:
    # dict(families=("reveal",)),                                    # the two-panel reveal, _minimal
    # dict(families=("reveal", "reveal3"), minimal=False),           # the full versions (with text)
]

LAYERS = ("clusters", "species")
PANEL_CM = 7.0
MARGINS_CM = {"left": 2.0, "right": 0.3, "bottom": 1.7, "top": 1.3, "gap": 1.9}
LAYERS3 = ("a-kmeans", "b-hierarchical", "c-species")      # reveal3: layer i shows panels 1..i+1
TITLES3 = ("K-means", "Hierarchical (complete)", "Species")
TOP3_CM = 2.0                                              # reveal3 top margin: title above the legend
TITLE_PAD_PT = 22                                          # title above the axes, clear of the legend


def marker_area(marker: str) -> float:
    """Area of a matplotlib marker per unit of scatter size s (circle 0.785, square 1, triangle 0.5)."""
    style = MarkerStyle(marker)
    poly = style.get_path().transformed(style.get_transform()).to_polygons()[0]
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def species_marker_sizes(circle_size: float) -> dict:
    """Scatter size s of each species marker with the same drawn area as a circle of size circle_size."""
    target = circle_size * marker_area("o")
    return {name: target / marker_area(SPECIES_MARKERS[name]) for name in SPECIES}


def cluster_legend(ax, K: int) -> None:
    """C_1 .. C_K above the panel (cluster colours)."""
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=CLUSTER_COLORS[k], mec="white", mew=0.4)
               for k in range(K)]
    ax.legend(handles, [f"$C_{k + 1}$" for k in range(K)], loc="lower left", bbox_to_anchor=(0.0, 1.0),
              ncol=K, frameon=False, fontsize=13, handletextpad=0.1, columnspacing=1.0, borderaxespad=0.2)


def draw_species(ax, data) -> None:
    """The penguins coloured by species, with the species markers (same drawn area), and the legend above."""
    sizes = species_marker_sizes(POINT_KWARGS["s"])
    for name in SPECIES:
        mask = data.species == name
        style = {**POINT_KWARGS, "s": sizes[name]}
        ax.scatter(data.Z[mask, 0], data.Z[mask, 1], color=SPECIES_COLORS[name], marker=SPECIES_MARKERS[name],
                   label=name, **style)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=13,
              handlelength=0.8, handletextpad=0.1, columnspacing=0.6, borderaxespad=0.2, borderpad=0.0,
              markerscale=1.5)


def figure_reveal(data, labels, centroids, layer: str, cfg: Config):
    m = MARGINS_CM
    width = m["left"] + 2 * PANEL_CM + m["gap"] + m["right"]
    height = m["bottom"] + PANEL_CM + m["top"]
    fig = new_figure_cm(width, height)
    ax = add_panel(fig, width, height, m["left"], m["bottom"], PANEL_CM, PANEL_CM)
    draw_points(ax, data.Z, labels)
    if cfg.show_centroids:
        draw_centroids(ax, centroids)
    set_std_axes(ax)
    cluster_legend(ax, cfg.K)
    ax2 = add_panel(fig, width, height, m["left"] + PANEL_CM + m["gap"], m["bottom"], PANEL_CM, PANEL_CM)
    set_std_axes(ax2)
    if layer == "species":
        draw_species(ax2, data)
    else:
        ax2.set_visible(False)
    return fig


def figure_reveal3(data, km_labels, centroids, hc_labels, layer: str, cfg: Config):
    """Three panels side by side (K-means, complete-linkage cut, species); layer i draws panels 1..i+1 and
    hides the others, so every layer has the same canvas and panel positions."""
    m = {**MARGINS_CM, "top": TOP3_CM}
    width = m["left"] + 3 * PANEL_CM + 2 * m["gap"] + m["right"]
    height = m["bottom"] + PANEL_CM + m["top"]
    fig = new_figure_cm(width, height)
    shown = LAYERS3.index(layer) + 1
    for i, title in enumerate(TITLES3):
        ax = add_panel(fig, width, height, m["left"] + i * (PANEL_CM + m["gap"]), m["bottom"], PANEL_CM, PANEL_CM)
        set_std_axes(ax)
        if i >= shown:
            ax.set_visible(False)                 # empty slot: blank, filled by a later layer
            continue
        if i == 0:                                # K-means, as the left panel of reveal-clusters
            draw_points(ax, data.Z, km_labels)
            if cfg.show_centroids:
                draw_centroids(ax, centroids)
            cluster_legend(ax, cfg.K)
        elif i == 1:                              # complete-linkage cut at K, no centroids
            draw_points(ax, data.Z, hc_labels)
            cluster_legend(ax, cfg.K)
        else:                                     # species, as the right panel of reveal-species
            draw_species(ax, data)
        ax.set_title(title, loc="left", fontsize=14, pad=TITLE_PAD_PT)
    return fig


def misassigned(t: np.ndarray) -> tuple:
    """From a species x cluster table t: (penguins not of the majority species of their cluster,
    penguins outside the cluster that holds most of their species)."""
    return int(t.sum() - t.max(axis=0).sum()), int(t.sum() - t.max(axis=1).sum())


def reveal3_report(data, km_labels, hc_labels, methods: dict, c: Config, warnings: list) -> list:
    """The reveal3 report lines: checks of the panel labels against the other scripts, sizes, misassigned
    counts and the K-means / complete disagreements."""
    K = c.K
    suffix = "_minimal" if c.minimal else ""
    # Panel 2 against cut-k3: L11_penguin_hierarchical.py builds linkage(Z, "complete") and calls
    # hierarchical_labels(); the raw scipy fcluster labels show the renumbering applied by both.
    L = linkage(data.Z, "complete")
    cut_k3 = hierarchical_labels(data.Z, L, K)
    raw = fcluster(L, K, criterion="maxclust") - 1
    renumber = {int(r): int(cut_k3[raw == r][0]) for r in np.unique(raw)}
    _, km_again, _ = best_kmeans(data.Z, K, c.n_starts, c.random_seed)
    sizes = lambda lab: "/".join(str(int((lab == k).sum())) for k in range(K))
    # Clusters matched across methods by their majority species.
    major = lambda lab: [SPECIES[int(np.argmax(crosstab(data.species, lab, SPECIES, K)[:, k]))] for k in range(K)]
    km_major, hc_major = major(km_labels), major(hc_labels)
    match = {k: hc_major.index(s) for k, s in enumerate(km_major)} if sorted(km_major) == sorted(hc_major) else None
    lines = [f"=== L11 penguin clustering, the reveal in three panels: {PREFIX}3{suffix} ===",
             f"  data           : as {PREFIX} (n = {data.n}); species used only in panel 3 and the counts",
             f"  layers         : " + ", ".join(f"{PREFIX}3-{x}" for x in LAYERS3)
             + " (same canvas; layer i draws panels 1..i, the others hidden)",
             f"  panel 1        : K-means K = {K}, standardised, best of {c.n_starts} starts, seed {c.random_seed}"
             + (", centroids drawn" if c.show_centroids else "") + f"; title '{TITLES3[0]}'",
             f"  panel 2        : hierarchical, complete linkage, Euclidean, standardised, cut at K = {K} "
             f"(fcluster maxclust); no centroids; title '{TITLES3[1]}'",
             f"  panel 3        : species, as the right panel of {PREFIX}-species; title '{TITLES3[2]}'",
             f"  canvas         : panels {PANEL_CM:g} cm, margins left {MARGINS_CM['left']:g}, right "
             f"{MARGINS_CM['right']:g}, bottom {MARGINS_CM['bottom']:g}, top {TOP3_CM:g}, gap {MARGINS_CM['gap']:g} "
             f"cm: {MARGINS_CM['left'] + 3 * PANEL_CM + 2 * MARGINS_CM['gap'] + MARGINS_CM['right']:g} x "
             f"{MARGINS_CM['bottom'] + PANEL_CM + TOP3_CM:g} cm",
             "  checks:",
             f"    panel 1 = {PREFIX}-clusters labels (best_kmeans recomputed, arrays compared): "
             + ("PASS" if np.array_equal(km_labels, km_again) else "FAIL") + "; renumbering: none (both from "
             "best_kmeans, numbered by centroid flipper length, then bill length)",
             "    panel 2 = L11_penguin_hierarchical_cut-k3 labels (hierarchical_labels of linkage(Z, 'complete'), "
             "arrays compared): " + ("PASS" if np.array_equal(hc_labels, cut_k3) else "FAIL")
             + "; renumbering: none between the two (same function); both map scipy's fcluster numbers to C_k by "
             "centroid: " + ", ".join(f"fcluster {r + 1} -> C_{k + 1}" for r, k in renumber.items()),
             f"    sizes          : K-means {sizes(km_labels)} (expected 151/64/127: "
             + ("PASS" if sizes(km_labels) == "151/64/127" else "FAIL") + f"), complete {sizes(hc_labels)} "
             "(expected 151/57/134: " + ("PASS" if sizes(hc_labels) == "151/57/134" else "FAIL") + ")",
             "  misassigned penguins (from the cross-tables; n = 342):",
             "    | method | not the majority species of their cluster | outside the cluster holding most of "
             "their species |",
             "    |---|---|---|"]
    for method, lab in methods.items():
        a, b = misassigned(crosstab(data.species, lab, SPECIES, K))
        lines.append(f"    | {method} | {a} ({100 * a / data.n:.1f} %) | {b} ({100 * b / data.n:.1f} %) |")
    lines.append("    (the first column is n minus the sum of the column maxima, the second n minus the sum of the row "
                 "maxima, each also as a percentage of n; they differ only for single linkage, where every species "
                 "sits mostly in C_2; slide 38 quotes the first column)")
    if match is None:
        lines.append("  K-means vs complete: the majority species do not match one to one; no disagreement count")
    else:
        mapped = np.array([match[k] for k in km_labels])
        lines.append("  K-means vs complete: clusters matched by majority species ("
                     + ", ".join(f"K-means C_{k + 1} = complete C_{j + 1} ({km_major[k]})" for k, j in match.items())
                     + f"); penguins in different clusters: {int((mapped != hc_labels).sum())}")
        t = np.zeros((K, K), dtype=int)
        np.add.at(t, (km_labels, hc_labels), 1)
        lines.append("    K-means (rows) x complete (columns): " + "; ".join(
            f"C_{k + 1}: " + " ".join(str(v) for v in t[k]) for k in range(K)))
    lines.append(f"  figure         : PDF{', minimal' if c.minimal else ''}")
    lines.append("  figure warnings: " + ("; ".join(warnings) if warnings else "none"))
    return lines


def table_rows(method: str, species, labels, K: int) -> list:
    t = crosstab(species, labels, SPECIES, K)
    return [dict(method=method, species=s, **{f"C_{k + 1}": int(t[r, k]) for k in range(K)}, total=int(t[r].sum()))
            for r, s in enumerate(SPECIES)]


def markdown(rows: list, K: int) -> list:
    cols = [f"C_{k + 1}" for k in range(K)]
    out = ["| species | " + " | ".join(cols) + " | total |", "|---|" + "---|" * (K + 1)]
    out += [f"| {r['species']} | " + " | ".join(str(r[c]) for c in cols) + f" | {r['total']} |" for r in rows]
    out.append("| total | " + " | ".join(str(sum(r[c] for r in rows)) for c in cols)
               + f" | {sum(r['total'] for r in rows)} |")
    return out


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    data, n_dropped = load_data()
    for overrides in figure_set:
        c = replace(cfg, **overrides)
        K = c.K
        suffix = "_minimal" if c.minimal else ""
        _, labels, centroids = best_kmeans(data.Z, K, c.n_starts, c.random_seed)
        _, raw_labels, _ = best_kmeans(data.X, K, c.n_starts, c.random_seed, raw=True)
        methods = {
            "K-means, standardised": labels,
            "K-means, raw (mm)": raw_labels,
            "hierarchical, complete linkage, standardised": hierarchical_cut(data.Z, "complete", K),
            "hierarchical, single linkage, standardised": hierarchical_cut(data.Z, "single", K),
        }
        # The cross-tables of the four methods: the CSV on every run (it records the counts behind the misassigned
        # penguins of slide 38), the Markdown in the reveal report.
        tables = {method: table_rows(method, data.species, lab, K) for method, lab in methods.items()}
        rows = [r for method_rows in tables.values() for r in method_rows]
        c.out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = c.out_dir / f"{PREFIX}_crosstables.csv"           # the same table with or without minimal
        pd.DataFrame(rows).to_csv(csv_path, index=False, lineterminator="\n")
        if "reveal3" in c.families:
            warnings3 = []
            hc_labels = methods["hierarchical, complete linkage, standardised"]
            for layer in LAYERS3:
                fig = figure_reveal3(data, labels, centroids, hc_labels, layer, c)
                warnings3 += save_pdf(fig, c.out_dir, f"{PREFIX}3-{layer}", minimal=c.minimal)
                plt.close(fig)
            log = Report()
            log("\n".join(reveal3_report(data, labels, hc_labels, methods, c, warnings3)))
            log.write(c.out_dir / f"{PREFIX}3{suffix}.txt")
        if "reveal" not in c.families:
            continue
        warnings = []
        for layer in LAYERS:
            fig = figure_reveal(data, labels, centroids, layer, c)
            warnings += save_pdf(fig, c.out_dir, f"{PREFIX}-{layer}", minimal=c.minimal)
            plt.close(fig)
        lines = [f"=== L11 penguin clustering, the reveal: {PREFIX}{suffix} ===",
                 f"  data           : penguins_raw.csv, cleaned (load_penguins), n = {data.n} ({n_dropped} more "
                 "dropped); bill length (x) and flipper length (y); species used only here, after the fits",
                 f"  layers         : {', '.join(f'{PREFIX}-{x}' for x in LAYERS)} (same canvas and axes)",
                 f"  clusters panel : K-means K = {K}, standardised (1/n), best of {c.n_starts} starts, seeds "
                 f"[{c.random_seed}, {K}, s] (= L11_penguin_kmeans.py); colours " + ", ".join(
                     f"C_{k + 1} {CLUSTER_COLOR_NAMES[k]} {CLUSTER_COLORS[k]}" for k in range(K))
                 + ("; centroids drawn" if c.show_centroids else ""),
                 "  species panel  : " + ", ".join(
                     f"{s} {SPECIES_COLORS[s]} marker '{SPECIES_MARKERS[s]}' s = {v:.2f}"
                     for s, v in species_marker_sizes(POINT_KWARGS["s"]).items())
                 + f" (common/plot_style.py SPECIES_MARKERS; sizes give each marker the drawn area of the circle of "
                 f"s = {POINT_KWARGS['s']}: {POINT_KWARGS['s'] * marker_area('o'):.2f} pt^2)",
                 "  cross-tables   : species x cluster (clusters numbered by centroid flipper length, then bill "
                 "length, within each method):"]
        for method, method_rows in tables.items():
            lines += [f"  {method}:", *[f"    {line}" for line in markdown(method_rows, K)]]
            t = np.array([[r[f"C_{k + 1}"] for k in range(K)] for r in method_rows])
            lines.append(f"    largest species in each cluster: " + ", ".join(
                f"C_{k + 1} {SPECIES[int(np.argmax(t[:, k]))]} ({t[:, k].max()} of {t[:, k].sum()})"
                for k in range(K) if t[:, k].sum()))
        lines.append(f"  table          : {csv_path.name} ({len(rows)} rows: method, species, "
                     + ", ".join(f"C_{k + 1}" for k in range(K)) + ", total)")
        lines.append(f"  figure         : PDF{', minimal' if c.minimal else ''}")
        lines.append("  figure warnings: " + ("; ".join(warnings) if warnings else "none"))
        log = Report()
        log("\n".join(lines))
        log.write(c.out_dir / f"{PREFIX}{suffix}.txt")
    plt.show()


if __name__ == "__main__":
    main()
