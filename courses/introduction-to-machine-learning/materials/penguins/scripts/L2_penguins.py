"""
Lecture 2, slides 15 and 37-43 (and Lecture 3, slide 4): classification on
real data, Chinstrap vs. other penguins from bill length and bill depth: the
data, a logistic regression (linear boundary) and k-NN (flexible boundary),
first on training data, then with the test penguins, and the train and test
error rate of k-NN against flexibility 1/k.

Data: data/penguins_chinstrap_{train,test}.csv (written by
make_penguins_chinstrap.py: a class-balanced Chinstrap-vs-other subset of the
Palmer Penguins, 20 training and 116 test penguins), columns
bill_length_mm, bill_depth_mm, is_chinstrap, species.

Models (scikit-learn, fitted on the 20 training penguins): logistic
regression; k-NN with k = 1 and k = 5. The background is the predicted
class (flat two-colour domains, not a probability gradient) with the
decision boundary P(Chinstrap | x) = 0.5 as a black line. Every figure has
the same axes (5 % beyond the training and test points), so the figures
overlay; points coloured by their true class, training filled, test hollow.

Figures (results/, PDF, 12 x 8 cm, no axis labels, title or legend: the
slides carry them). The default FIGURE_SET makes exactly the slide figures:
    L2_scatter_only.pdf       L2 slides 15, 37-39; L3 slide 4
    L2_logistic.pdf           L2 slide 40
    L2_knn-k5.pdf             L2 slide 41
    L2_logistic_test.pdf, L2_knn-k5_test.pdf, L2_knn-k1_test.pdf
                              L2 slides 42-43 (with the test penguins)
    L2_flexibility_sweep.pdf  L2 slide 43: train (black) and test (grey)
                              error of k-NN against 1/k, logistic regression
                              as dashed reference lines
Reports: L2_<name>.txt next to each model figure (accuracy, error rate,
precision, recall, F1, confusion matrix, train and test) and
L2_flexibility_sweep.csv (k, 1/k, train and test error).

The figures use matplotlib's default font sizes (10 pt), as on the slides:
apply_style() is not called here, since the course sizes would change them.

Run: python materials/penguins/scripts/L2_penguins.py (from any working
directory). No randomness: the split is fixed by the data files, k-NN and
logistic regression are deterministic.

Notation: X = (x_1, x_2) bill length and depth, Y = 1 for Chinstrap (as on
the slides); 1/k the flexibility of k-NN.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Make materials/ importable (for common/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import new_figure, save_figure, tight_layout  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
OUT_DIR = Path(__file__).resolve().parent.parent / "results"

X_COLS = ["bill_length_mm", "bill_depth_mm"]
Y_COL = "is_chinstrap"
FIGSIZE_CM = (12.0, 8.0)

# Scatter styling: color encodes the TRUE class (so misclassifications are
# visible against the shaded background), fill vs. hollow encodes the split.
LABEL_COLORS = {0: "#8B5E3C", 1: "#bf5cca"}
LABEL_NAMES = {0: "other", 1: "Chinstrap"}
TRAIN_MARKER_KWARGS = dict(s=45, edgecolor="white", linewidth=0.8, zorder=3)
TEST_MARKER_KWARGS = dict(s=45, facecolor="none", linewidth=1, zorder=4)

# Background shading is a flat two-color map of predicted CLASS (not a
# probability gradient): each grid point is colored by its predicted label,
# using the same two colors as the point scatter, at low alpha so points
# stay readable on top.
DOMAIN_CMAP = ListedColormap([LABEL_COLORS[0], LABEL_COLORS[1]])
DOMAIN_SHADING_ALPHA = 0.25


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    # Layers of one figure (FIGURE_SET entries override them): the model,
    # None (points only), {"kind": "logistic"} or {"kind": "knn", "k": <int>},
    # and whether the test penguins are drawn (hollow).
    model: dict = None
    show_test: bool = False
    # k of the k-NN flexibility sweep: with 20 training penguins (10 per
    # class), 1..19 runs from the most flexible (k = 1) to clearly underfit.
    knn_sweep_k_values: list = field(default_factory=lambda: list(range(1, 20)))
    make_sweep: bool = True
    data_dir: Path = DATA_DIR
    out_dir: Path = OUT_DIR


CONFIG = Config()

# Figures made by main(): each entry overrides CONFIG for one figure (the
# comment gives the output name and the slides). Default: the slide figures.
FIGURE_SET = [
    dict(model=None),                                       # L2_scatter_only: L2 15, 37-39; L3 4
    dict(model={"kind": "logistic"}),                       # L2_logistic: L2 40
    dict(model={"kind": "knn", "k": 5}),                    # L2_knn-k5: L2 41
    dict(model={"kind": "logistic"}, show_test=True),       # L2_logistic_test: L2 42-43
    dict(model={"kind": "knn", "k": 5}, show_test=True),    # L2_knn-k5_test: L2 42-43
    dict(model={"kind": "knn", "k": 1}, show_test=True),    # L2_knn-k1_test: L2 42-43
]


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
def load_data(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the train/test CSVs written by make_penguins_chinstrap.py."""
    train_df = pd.read_csv(data_dir / "penguins_chinstrap_train.csv")
    test_df = pd.read_csv(data_dir / "penguins_chinstrap_test.csv")
    return train_df, test_df


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def _classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy, precision, recall, F1, and the 2x2 confusion matrix."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
    }


# ----------------------------------------------------------------------
# Fitting
# ----------------------------------------------------------------------
def fit_logistic(X_train, y_train, X_test=None, y_test=None) -> dict:
    """
    Logistic regression (linear decision boundary in bill_length/bill_depth).

    Returns a dict with the fitted model, a predict_proba-based callable
    (for the background shading), and train (and test, if given)
    classification metrics.
    """
    model = LogisticRegression().fit(X_train, y_train)
    predict_proba = lambda X: model.predict_proba(X)[:, 1]

    report = {
        "kind": "logistic",
        "label": "logistic",
        "model": model,
        "predict_proba": predict_proba,
        "train": _classification_metrics(y_train, model.predict(X_train)),
    }
    if X_test is not None and y_test is not None:
        report["test"] = _classification_metrics(y_test, model.predict(X_test))
    return report


def fit_knn(X_train, y_train, k: int, X_test=None, y_test=None) -> dict:
    """
    k-nearest-neighbors classifier — a flexible, non-linear counterpart to
    logistic regression, whose decision boundary can wiggle to fit local
    structure in the training data (more so at small k).
    """
    model = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    predict_proba = lambda X: model.predict_proba(X)[:, 1]

    report = {
        "kind": "knn",
        "label": f"k-NN (k={k})",
        "k": k,
        "model": model,
        "predict_proba": predict_proba,
        "train": _classification_metrics(y_train, model.predict(X_train)),
    }
    if X_test is not None and y_test is not None:
        report["test"] = _classification_metrics(y_test, model.predict(X_test))
    return report


def fit_model(model_spec: dict, X_train, y_train, X_test=None, y_test=None) -> dict:
    """Dispatch to fit_logistic()/fit_knn() based on model_spec["kind"]."""
    if model_spec["kind"] == "logistic":
        return fit_logistic(X_train, y_train, X_test, y_test)
    elif model_spec["kind"] == "knn":
        return fit_knn(X_train, y_train, model_spec["k"], X_test, y_test)
    raise ValueError(f"Unknown model kind: {model_spec['kind']!r}")


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def _format_confusion_matrix(cm: np.ndarray) -> list:
    """Render a 2x2 confusion matrix as aligned, labeled text lines."""
    tn, fp, fn, tp = cm.ravel()
    return [
        "  confusion matrix (rows=true, cols=predicted):",
        f"    {'':>12}{'pred 0':>8}{'pred 1':>8}",
        f"    {'true 0':>12}{tn:>8}{fp:>8}",
        f"    {'true 1':>12}{fn:>8}{tp:>8}",
    ]


def format_report(fit: dict) -> str:
    """Render one model's train (and test) metrics as an aligned text block."""
    lines = [f"=== {fit['label']} fit ==="]

    for split in ("train", "test"):
        if split not in fit:
            continue
        m = fit[split]
        lines.append(f"  --- {split} ---")
        lines.append(f"  {'accuracy':<10}: {m['accuracy']:.4f}")
        lines.append(f"  {'error rate':<10}: {1.0 - m['accuracy']:.4f}")
        lines.append(f"  {'precision':<10}: {m['precision']:.4f}")
        lines.append(f"  {'recall':<10}: {m['recall']:.4f}")
        lines.append(f"  {'f1':<10}: {m['f1']:.4f}")
        lines.extend(_format_confusion_matrix(m["confusion_matrix"]))

    return "\n".join(lines)


# ----------------------------------------------------------------------
# Filename scheme
# ----------------------------------------------------------------------
def build_basename(show_test: bool, model_spec) -> str:
    """
    Build a descriptive filename (without extension), prefixed with "L2_"
    (this script's lecture): L2_scatter_only / L2_logistic / L2_knn-k<k>,
    with a "_test" suffix appended when show_test is on, e.g.
    L2_scatter_only, L2_logistic_test, L2_knn-k1, L2_knn-k3_test.
    """
    if model_spec is None:
        base = "L2_scatter_only"
    elif model_spec["kind"] == "logistic":
        base = "L2_logistic"
    elif model_spec["kind"] == "knn":
        base = f"L2_knn-k{model_spec['k']}"
    else:
        raise ValueError(f"Unknown model kind: {model_spec['kind']!r}")

    if show_test:
        base += "_test"
    return base


# ----------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------
def _scatter_points(ax, df: pd.DataFrame, kwargs: dict, label_suffix: str) -> None:
    """Scatter one split's points, one color per true class."""
    for label, color in LABEL_COLORS.items():
        sub = df[df[Y_COL] == label]
        point_kwargs = dict(kwargs)
        # TRAIN_MARKER_KWARGS relies on facecolor defaulting to `color`;
        # TEST_MARKER_KWARGS hardcodes facecolor="none", so only set
        # edgecolor here for test and facecolor for train.
        if "facecolor" in point_kwargs:
            point_kwargs["edgecolor"] = color
        else:
            point_kwargs["facecolor"] = color
        ax.scatter(
            sub["bill_length_mm"], sub["bill_depth_mm"],
            label=f"{LABEL_NAMES[label]} ({label_suffix})", **point_kwargs,
        )


def _axis_limits(train_df: pd.DataFrame, test_df: pd.DataFrame = None) -> tuple:
    """
    Fixed (xlim, ylim), padded 5% beyond the train ∪ test data range.

    Computed from train ∪ test regardless of show_test, so that every plot
    produced from the same data — scatter-only or any model, with or
    without test points drawn — ends up with exactly the same axis range.
    """
    plot_df = pd.concat([train_df, test_df]) if test_df is not None else train_df
    x_min, x_max = plot_df["bill_length_mm"].min(), plot_df["bill_length_mm"].max()
    y_min, y_max = plot_df["bill_depth_mm"].min(), plot_df["bill_depth_mm"].max()
    x_pad, y_pad = 0.05 * (x_max - x_min), 0.05 * (y_max - y_min)
    return (x_min - x_pad, x_max + x_pad), (y_min - y_pad, y_max + y_pad)


def make_plot(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame = None,
    model_spec: dict = None,
    show_test: bool = False,
    out_dir: Path = OUT_DIR,
):
    """
    Produce one bill_depth_mm-vs-bill_length_mm plot from the train data.

    - model_spec=None: scatter of points only, no background/report.
    - model_spec={"kind": "logistic"} or {"kind": "knn", "k": <int>}: fit
      that one model on the train data, shade the background with its
      predicted CLASS over a mesh grid (a flat two-color domain map, not a
      probability gradient), and draw the p=0.5 decision boundary as a
      solid contour line.
    - show_test: overlay the test points too (hollow markers vs. train's
      filled markers).

    Every plot's axes are pinned to the same fixed range (see
    _axis_limits()), so all figures from one run/dataset line up exactly —
    only the flexibility-sweep figure is exempt (it plots error rate, not
    bill measurements, so a shared range doesn't apply there).

    The figure and its accompanying report (.txt, same basename) are saved
    into out_dir. Returns the fit dict (None if model_spec was None).
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train = train_df[X_COLS].to_numpy()
    y_train = train_df[Y_COL].to_numpy()
    # Test metrics are computed whenever test data was loaded, independent
    # of whether the test points are actually drawn (mirrors runner/scripts/L2_runner_fits.py).
    X_test = test_df[X_COLS].to_numpy() if test_df is not None else None
    y_test = test_df[Y_COL].to_numpy() if test_df is not None else None

    fig, ax = new_figure(*FIGSIZE_CM)
    xlim, ylim = _axis_limits(train_df, test_df)

    fit = None
    if model_spec is not None:
        fit = fit_model(model_spec, X_train, y_train, X_test, y_test)

        # Mesh grid covers the fixed axis range, so the shaded background
        # fills the plot exactly, however show_test cuts the visible points.
        grid_x = np.linspace(*xlim, 200)
        grid_y = np.linspace(*ylim, 200)
        XX, YY = np.meshgrid(grid_x, grid_y)
        grid_points = np.column_stack([XX.ravel(), YY.ravel()])

        proba = fit["predict_proba"](grid_points).reshape(XX.shape)
        # Flat classified domains: each grid point shaded by its predicted
        # class (threshold at p=0.5), not by the probability value itself.
        predicted_class = (proba >= 0.5).astype(int)
        ax.contourf(
            XX, YY, predicted_class, levels=[-0.5, 0.5, 1.5], cmap=DOMAIN_CMAP,
            alpha=DOMAIN_SHADING_ALPHA, zorder=0,
        )
        ax.contour(XX, YY, proba, levels=[0.5], colors="black", linewidths=1.5, zorder=1)

    _scatter_points(ax, train_df, TRAIN_MARKER_KWARGS, "train")
    if show_test and test_df is not None:
        _scatter_points(ax, test_df, TEST_MARKER_KWARGS, "test")

    # No axis labels, title, or legend on the figure itself — it's meant to
    # be read alongside the printed/saved report below, which carries all
    # the detail (what's plotted, and the model's parameters and metrics)
    # that a legend would otherwise have to encode. Only the spines (already
    # trimmed to top/right by new_figure()) stay on the plot.
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    tight_layout(fig)

    basename = build_basename(show_test, model_spec)
    fig_path = out_dir / f"{basename}.pdf"
    save_figure(fig, fig_path)
    print(f"Saved figure to {fig_path}")

    print(f"=== {basename} ===")
    print(f"  {'model':<10}: {'scatter only (no model)' if model_spec is None else fit['label']}")
    print(f"  {'show_test':<10}: {show_test}")
    print()

    if fit is not None:
        log = Report()      # printed, and written next to the figure
        log.blocks([format_report(fit)])
        log.write(out_dir / f"{basename}.txt")

    return fit


# ----------------------------------------------------------------------
# Flexibility sweep (k-NN)
# ----------------------------------------------------------------------
def flexibility_sweep_knn(train_df: pd.DataFrame, test_df: pd.DataFrame, k_values, out_dir: Path = OUT_DIR):
    """
    Sweep k-NN flexibility over k_values on the existing train/test split
    (no new resampling — just re-fitting on the same train_df/test_df
    already loaded by main()), recording train/test error rate at each k
    via the existing fit_knn() (error rate = 1 - accuracy, reusing the
    accuracy fit_knn() already computes rather than recomputing it).

    Also fits logistic regression once via the existing fit_logistic():
    since it has no k, its train/test error rate are single reference
    values rather than part of the sweep.

    Saves the sweep table as a CSV (L2_flexibility_sweep.csv) into out_dir,
    prints a short console summary, and returns
    (sweep_df, logistic_train_error, logistic_test_error). sweep_df has
    columns k, inv_k (= 1/k, the actual plotting x-value), train_error,
    test_error.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train = train_df[X_COLS].to_numpy()
    y_train = train_df[Y_COL].to_numpy()
    X_test = test_df[X_COLS].to_numpy()
    y_test = test_df[Y_COL].to_numpy()

    rows = []
    for k in k_values:
        fit = fit_knn(X_train, y_train, k, X_test, y_test)
        rows.append({
            "k": k,
            "inv_k": 1.0 / k,
            "train_error": 1.0 - fit["train"]["accuracy"],
            "test_error": 1.0 - fit["test"]["accuracy"],
        })
    sweep_df = pd.DataFrame(rows)

    logistic_fit = fit_logistic(X_train, y_train, X_test, y_test)
    logistic_train_error = 1.0 - logistic_fit["train"]["accuracy"]
    logistic_test_error = 1.0 - logistic_fit["test"]["accuracy"]

    csv_path = out_dir / "L2_flexibility_sweep.csv"
    sweep_df.to_csv(csv_path, index=False)
    print(f"Saved sweep table to {csv_path}")

    best_row = sweep_df.loc[sweep_df["test_error"].idxmin()]
    print("=== flexibility sweep summary (k-NN) ===")
    print(f"  {'best k':<20}: {int(best_row['k'])}  (minimizes test error)")
    print(f"  {'train error':<20}: {best_row['train_error']:.4f}")
    print(f"  {'test error':<20}: {best_row['test_error']:.4f}")
    print(f"  {'logistic train error':<20}: {logistic_train_error:.4f}")
    print(f"  {'logistic test error':<20}: {logistic_test_error:.4f}")
    print()

    return sweep_df, logistic_train_error, logistic_test_error


def plot_flexibility_sweep_knn(
    sweep_df: pd.DataFrame, logistic_train_error: float, logistic_test_error: float, out_dir: Path = OUT_DIR
):
    """
    Plot train/test error rate vs. 1/k, with logistic regression's train/
    test error overlaid as horizontal dashed reference lines, and the
    empirical best k (lowest test error) marked and annotated.

    x-axis is 1/k, not k directly, so flexibility increases left-to-right
    without needing an axis inversion (small k -> large 1/k -> more
    flexible -> right side of the plot) — this matches the direction
    already used in runner/scripts/L2_runner_fits.py's (inverted) plot_flexibility_sweep(),
    so the two figures read consistently if shown back-to-back on a slide.
    Points are NOT evenly spaced in 1/k, since k is integer-valued; that's
    expected, not a bug.

    No axis labels, title, legend, best-k marker line, or annotation on the
    figure itself — same stripped-down convention as make_plot(): all detail
    (best k, its error rates, logistic's reference error rates) is in the
    printed/saved report instead. Train error is black, test error #929292.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    train_color = "black"
    test_color = "#929292"

    fig, ax = new_figure(*FIGSIZE_CM)

    ax.plot(sweep_df["inv_k"], sweep_df["train_error"], color=train_color, marker="o", ms=4, lw=1)
    ax.plot(sweep_df["inv_k"], sweep_df["test_error"], color=test_color, marker="o", ms=4, lw=1)

    # Logistic regression doesn't depend on k, so its error is a flat reference line.
    ax.axhline(logistic_train_error, color=train_color, ls="--", lw=1)
    ax.axhline(logistic_test_error, color=test_color, ls="--", lw=1)

    tight_layout(fig)

    fig_path = out_dir / "L2_flexibility_sweep.pdf"
    save_figure(fig, fig_path, dpi=150)
    print(f"Saved figure to {fig_path}")

    return fig


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    """One figure (and report) per FIGURE_SET entry, then the k-NN flexibility sweep on the same split."""
    train_df, test_df = load_data(cfg.data_dir)
    for overrides in figure_set:
        c = replace(cfg, **overrides)
        make_plot(train_df, test_df, model_spec=c.model, show_test=c.show_test, out_dir=c.out_dir)
    if cfg.make_sweep:
        sweep_df, logistic_train_error, logistic_test_error = flexibility_sweep_knn(
            train_df, test_df, cfg.knn_sweep_k_values, out_dir=cfg.out_dir)
        plot_flexibility_sweep_knn(sweep_df, logistic_train_error, logistic_test_error, out_dir=cfg.out_dir)


if __name__ == "__main__":
    main()
