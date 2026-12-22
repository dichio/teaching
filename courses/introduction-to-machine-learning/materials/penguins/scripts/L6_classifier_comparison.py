"""
Lecture 6, slide 34 (and Lecture 7, slide 6), real data: Adelie vs.
Chinstrap on bill length and bill depth, decision regions of a global,
linear classifier (logistic regression, LDA) next to a local one (k-NN
with fixed k).

Slide figures (the default FIGURE_SET makes exactly these; minimal;
results/, PDF, with a report each):
    L6_compare_knn-k1_Adelie-Chinstrap_bl-bd_trainall_minimal.pdf   L6 s34, L7 s6
    L6_compare_knn-k5_Adelie-Chinstrap_bl-bd_trainall_minimal.pdf   L6 s34, L7 s6
Logistic regression, LDA and k-NN with k = 15 are listed in FIGURE_SET,
commented out (on no slide).

The data: all Adelie (151) and Chinstrap (68) penguins of the cleaned
snapshot (penguins/src/data.py), real class proportions. Methods
(penguins/src/models.py, fit_classifier()):
    "logistic"  unpenalised logistic regression (linear boundary);
    "lda"       Gaussian classes with one shared covariance (linear
                boundary), empirical priors;
    "knn"       k-nearest neighbours on standardised features (training
                means and standard deviations, divided by n), Euclidean,
                uniform weights, P(class c | x) = share of class c among the
                k neighbours. k is FIXED (FIGURE_SET), NOT tuned (choosing
                k is Lecture 7). Ties are impossible for odd k with K = 2.
One figure per FIGURE_SET entry: the training penguins (filled), the
predicted class shaded over the whole plot area and the decision boundary
as a black line, optionally the test penguins (hollow, with a split).

Layout: exactly the canvas, plot area, axis limits and ticks of the L5
explorer (penguins/src/plotting.py: new_lecture_figure(),
set_feature_axes()), so these figures overlay the L5 ones; minimal = True
(default, as in L5) keeps only the spines, ticks and numbers; otherwise
axis labels and the class legend above the axes. map_mode as in the L5
explorer: "regions" (flat tints, default here), "confidence" or
"posterior_blend" (src/plotting.py map_colouring()); for k-NN the
posterior is a share of k neighbours, so the confidence map has k + 1
levels.

Output (results/; the PDF gitignored, the report tracked):
L6_compare_<method>_<classes>_<features>_<split>[_<map>][_minimal].pdf and
.txt with the same stem (settings, fitted parameters or k and the
standardisation, train and test error rates and confusion matrices, the
majority-class baseline; k is not tuned), <method> being "logistic", "lda"
or "knn-k<k>".

Randomness: only the train/test split (split_train_test(), stratified,
seeded by random_seed); with train_fraction = 1.0 (default) there is none.

Notation: classes c = 0, 1 (Adelie, Chinstrap), K = 2, k = number of
neighbours; the features are x_1, x_2 on the axes (docs/notations.md). The
class-label symbol is not fixed in docs/notations.md: the figures name the species.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# Make materials/ importable (for common/ and penguins/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import apply_style, save_pdf  # noqa: E402
from penguins.src.data import (  # noqa: E402
    CLASS_COL, RESULTS_DIR, load_penguins, select_classes, split_train_test,
)
from penguins.src.models import (  # noqa: E402
    METHOD_NAMES, error_rate, fit_classifier, format_confusion_matrix, format_parameters,
)
from penguins.src.plotting import (  # noqa: E402
    PLOT_SIDE_CM, canvas_size_cm, check_map_mode, class_colors, draw_regions_2d, feature_axis_limits,
    feature_label, feature_symbols, grid_2d, legend_above, map_colouring, map_mode_suffix,
    new_lecture_figure, scatter_2d, set_feature_axes,
)


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    classes: list = field(default_factory=lambda: ["Adelie", "Chinstrap"])
    features: list = field(default_factory=lambda: ["bill_length_mm", "bill_depth_mm"])
    train_fraction: float = 1.0       # in (0, 1]; 1.0 = fit on all the data, no test set
    random_seed: int = 22102026       # drives the train/test split only
    show_test: bool = False           # test penguins, hollow (only with train_fraction < 1)
    map_mode: str = "regions"         # "regions", "confidence" or "posterior_blend" (as in L5)
    blend_strength: float = 0.6       # posterior_blend only
    minimal: bool = True              # no axis labels, no legend (ticks and numbers stay)
    n_grid_2d: int = 400              # mesh points per axis
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry: the method and, for k-NN, its fixed k (not tuned).
FIGURE_SET = [
    dict(method="knn", k=1),          # L6 s34, L7 s6
    dict(method="knn", k=5),          # L6 s34, L7 s6
    # Not on the slides:
    # dict(method="logistic"),
    # dict(method="lda"),
    # dict(method="knn", k=15),
]

FEATURE_CODES = {"bill_length_mm": "bl", "bill_depth_mm": "bd",
                 "flipper_length_mm": "fl", "body_mass_g": "bm"}


def method_code(spec: dict) -> str:
    return f"knn-k{spec['k']}" if spec["method"] == "knn" else spec["method"]


def build_stem(spec: dict, cfg: Config) -> str:
    """e.g. L6_compare_knn-k5_Adelie-Chinstrap_bl-bd_trainall_minimal."""
    parts = ["L6_compare", method_code(spec), "-".join(cfg.classes),
             "-".join(FEATURE_CODES[col] for col in cfg.features),
             "trainall" if cfg.train_fraction == 1.0 else f"train{cfg.train_fraction:g}-seed{cfg.random_seed}"]
    if cfg.show_test and cfg.train_fraction < 1.0:
        parts.append("test")
    parts += map_mode_suffix(cfg.map_mode, cfg.blend_strength)
    if cfg.minimal:
        parts.append("minimal")
    return "_".join(parts)


def plot(ax, fitted, train_df, test_df, cfg: Config, colors) -> None:
    """Regions and boundary over the L5 axis limits, the penguins, labels and legend."""
    xlim, ylim = feature_axis_limits(cfg.features)
    xx, yy, grid = grid_2d(xlim, ylim, cfg.n_grid_2d)
    confidence, rgb = map_colouring(cfg.map_mode, fitted.predict_proba(grid), colors, cfg.blend_strength)
    draw_regions_2d(ax, xx, yy, fitted.decision_scores(grid), colors, confidence=confidence, rgb=rgb)
    scatter_2d(ax, train_df, cfg.features, colors)
    if cfg.show_test and test_df is not None:
        scatter_2d(ax, test_df, cfg.features, colors, test=True)
    set_feature_axes(ax, cfg.features)
    if not cfg.minimal:
        symbols = feature_symbols(2)
        ax.set_xlabel(feature_label(cfg.features[0], symbols[0]))
        ax.set_ylabel(feature_label(cfg.features[1], symbols[1]))
        legend_above(ax, [Line2D([], [], marker="o", ls="", color=c, markersize=7) for c in colors],
                     cfg.classes)


def format_report(spec: dict, cfg: Config, fitted, train_df, test_df) -> str:
    width, height = canvas_size_cm(cfg.minimal)
    lines = [
        f"=== L6 classifier comparison: {METHOD_NAMES[spec['method']]}"
        + (f", k = {spec['k']}" if spec["method"] == "knn" else "") + " ===",
        "  classes        : " + ", ".join(f"{name} (c = {c})" for c, name in enumerate(cfg.classes))
        + " (real proportions)",
        "  features       : " + ", ".join(f"{s} = {col}" for s, col in zip(feature_symbols(2), cfg.features)),
        "  k              : " + (f"{spec['k']}, fixed, NOT tuned (choosing k is Lecture 7)"
                                 if spec["method"] == "knn" else "no k (global method); in Lecture 6 k is never tuned"),
        f"  train_fraction : {cfg.train_fraction:g}",
        f"  random_seed    : {cfg.random_seed}" + ("  (not used: no split)" if cfg.train_fraction == 1.0 else ""),
        f"  n train / test : {len(train_df)} / {0 if test_df is None else len(test_df)}",
        f"  map_mode       : {cfg.map_mode}" + (f" (strength {cfg.blend_strength:g})"
                                                 if cfg.map_mode == "posterior_blend" else ""),
        f"  minimal        : {'on (no axis labels, no legend)' if cfg.minimal else 'off'}",
        f"  figure         : PDF, {width:g} x {height:g} cm canvas, plot area {PLOT_SIDE_CM:g} x "
        f"{PLOT_SIDE_CM:g} cm (the L5 explorer layout)",
        "  --- fitted model ---",
        *format_parameters(fitted),
        "  --- errors ---",
    ]
    majority = int(np.argmax(np.bincount(train_df[CLASS_COL], minlength=len(cfg.classes))))
    for name, part in [("train", train_df), ("test", test_df)]:
        if part is None:
            lines.append(f"  {name}: no test set (train_fraction = 1.0)")
            continue
        true = part[CLASS_COL].to_numpy()
        predicted = fitted.predict(part[cfg.features].to_numpy(dtype=float))
        lines.append(f"  {name} (n = {len(part)}): error rate {error_rate(true, predicted):.4f}"
                     f"   [baseline, always {cfg.classes[majority]}: "
                     f"{error_rate(true, np.full(len(true), majority)):.4f}]")
        lines += format_confusion_matrix(cfg.classes, true, predicted)
    if spec["method"] == "knn" and spec["k"] == 1:
        lines.append("  note: with k = 1 each training penguin is its own nearest neighbour, so the "
                     "training error is 0 (unless two penguins of different species share a point)")
    return "\n".join(lines)


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    check_map_mode(cfg.map_mode, cfg.blend_strength)
    apply_style()
    data_df = select_classes(load_penguins(), cfg.classes)
    train_df, test_df = split_train_test(data_df, cfg.train_fraction, cfg.random_seed)
    colors = class_colors(cfg.classes)
    for spec in figure_set:
        fitted = fit_classifier(spec["method"], train_df, cfg.classes, cfg.features,
                                n_neighbors=spec.get("k"))
        stem = build_stem(spec, cfg)
        fig, ax = new_lecture_figure(cfg.minimal)
        plot(ax, fitted, train_df, test_df, cfg, colors)
        save_pdf(fig, cfg.out_dir, stem)
        log = Report()
        log(format_report(spec, cfg, fitted, train_df, test_df))
        log.write(cfg.out_dir / f"{stem}.txt")
    plt.show()


if __name__ == "__main__":
    main()
