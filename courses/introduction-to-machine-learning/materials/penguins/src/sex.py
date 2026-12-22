"""
Shared module (Lecture 9): the code shared by the penguin sex scripts,
penguins/scripts/L9_sex_basis.py (Part I, basis functions) and
L9_sex_ridge.py (Part II, penalised logistic regression).

The task: P(male | x) from x = (bill length, body mass), the three species
pooled (penguins/src/data.py load_sex_data(): n = 333, male = 1). The
species is never an input (except in the one comparison number of
L9_sex_ridge.py, which says so).

Pieces:
    SexSetup           the seed, the folds and the map settings shared by
                       the two scripts;
    sex_folds()        the ONE 5-fold assignment, kfold_indices(n, 5,
                       default_rng([random_seed, 9, 2])) (plain, not
                       stratified, as in Lecture 8), the same for every
                       model and knob value;
    stream_lines()     that stream against the other Lecture 9 streams;
    poly_spec(), gauss_spec(), SexModel, fit_sex_model()
                       a logistic model on a basis: standardise the inputs
                       (training mean and sd, ddof = 0), build the basis
                       (polynomial: every monomial of total degree 1..d;
                       Gaussian: an m x m grid of centres over the range of
                       the standardised training data, width = the grid
                       spacing), standardise the polynomial columns
                       (training statistics), then
                       common.basis.penalised_logistic_fit(): minimises
                       -log L + lambda ||beta||^2 (the SUM of the
                       cross-entropy; intercept not penalised; lambda = 0:
                       no penalty). Every statistic comes from the data the
                       model is fitted on, so inside CV from the training
                       folds only;
    cross_entropy()    mean cross-entropy from the log-odds (stable);
    ClassScores, class_knob_scores()
                       training and K-fold CV cross-entropy (mean, SE),
                       error rates, the minimum and the one-SE choice, the
                       convergence of every fit, for one model per knob
                       value on the same folds;
    region_islands()   connected regions of a decision map that contain no
                       penguin (islands in empty corners);
    map_mask(), draw_mask()
                       the mask layer: the map points farther than
                       mask_radius (standardised units) from every penguin,
                       covered in white; the boundary is not drawn there;
    new_map_figure(), draw_map_background(), draw_boundary(),
    draw_penguins(), map_legend(), new_curve_figure()
                       the figures: the square 10 cm plot area of the
                       penguins layout (penguins/src/plotting.py
                       new_lecture_figure(), as L6_classifier_comparison.py;
                       always the full canvas, so the minimal versions,
                       without text, overlay the full ones), the axes of
                       set_feature_axes() (data range of all penguins + 5 %);
                       light RdBu backgrounds (the central 70 % of the map,
                       blended 50 % with white; P(male | x), or the log-odds
                       clipped at +- eta_clip), the boundary P = 1/2 (eta =
                       0) in black, the penguins with a marker per species
                       (SPECIES_MARKERS) and a colour per sex (SEX_COLORS)
                       or per species (SPECIES_COLORS).

Notation (settled for Lecture 9): x = (x_1, x_2) the features, phi_j the
basis functions, M their number, beta the coefficients, eta(x) = beta_0 +
beta^T phi(x) the log-odds, lambda the penalty, d the degree, m the number
of Gaussian centres per axis.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy import ndimage
from scipy.spatial import cKDTree

from common.basis import gaussian_basis, grid_centres, penalised_logistic_fit, polynomial_basis
from common.fitting import Standardiser, fit_standardiser, kfold_indices, one_se_choice, seed_state
from common.plot_style import (
    BOUNDARY_COLOR, BOUNDARY_LW, L6_FIGSIZE_CM, L6_LEGEND_KWARGS, L6_MARGINS_CM, SEX_COLORS, SPECIES_COLORS,
    SPECIES_MARKERS, new_figure_margins_cm,
)
from penguins.src.data import SEX_FEATURES
from penguins.src.plotting import PLOT_SIDE_CM, feature_axis_limits, feature_label, grid_2d, legend_above, \
    new_lecture_figure, set_feature_axes

SEX_STREAM = (9, 2)              # the folds: default_rng([random_seed, 9, 2])
SPECIES_ORDER = ("Adelie", "Chinstrap", "Gentoo")
CURVE_LEGEND_KWARGS = {**L6_LEGEND_KWARGS, "fontsize": 9}
CURVE_TICK_FONTSIZE = 8          # tick labels of the error curves (as the runner L9 curves)
MAP_MARGINS_CM = {"left": 2.3, "right": 0.4, "bottom": 1.6, "top": 0.4}    # maps without a legend (tight canvas)
MAP_LEGEND_MARGINS_CM = {**MAP_MARGINS_CM, "right": 2.0, "top": 2.6}      # maps with the legend above the axes
PENGUIN_KWARGS = dict(s=45, edgecolors="white", linewidths=0.8, zorder=4)


@dataclass(frozen=True)
class SexSetup:
    """Settings shared by the two Lecture 9 penguins scripts (each report prints them)."""
    random_seed: int = 19112026                  # the lecture date
    n_folds: int = 5                             # K
    features: tuple = SEX_FEATURES               # x_1 bill length (mm), x_2 body mass (g)
    n_grid: int = 300                            # map mesh points per axis
    background_strength: float = 0.5             # the RdBu colours blended with white: 0 = white, 1 = full colour
    rdbu_span: float = 0.7                       # the central part of RdBu used (its dark ends would hide the points)
    eta_clip: float = 6.0                        # log-odds maps: eta clipped at +- this
    max_iter: int = 20_000                       # lbfgs iterations of every logistic fit
    mask_radius: float = 0.8                     # mask layer: map points farther than this from every penguin
                                                 # (0.8 after a look at 0.4, 0.6, 0.8, 1.0: 17.5 % of the map;
                                                 # 0.4 masked gaps inside the data cloud and cut the boundary)
                                                 # (Euclidean, both features standardised over all the penguins)
    mask_alpha: float = 0.85                     # opacity of the white mask


def sex_folds(n: int, setup: SexSetup) -> list:
    """The folds: kfold_indices(n, K, default_rng([random_seed, 9, 2])), plain (not stratified)."""
    return kfold_indices(n, setup.n_folds, np.random.default_rng([setup.random_seed, *SEX_STREAM]))


def stream_lines(setup: SexSetup) -> list:
    """The fold stream against the other Lecture 9 streams (age data and folds, the basis checks), by state."""
    s = setup.random_seed
    others = {"runner_age.csv": [s, 9], "folds of the age data": [s, 9, 1],
              **{f"L9_check_basis check {c}": [s, 9, 2, c] for c in range(1, 9)}}
    ours = seed_state([s, *SEX_STREAM])
    hits = [name for name, seed in others.items() if seed_state(seed) == ours]
    return [f"  random stream of the folds [{s}, {SEX_STREAM[0]}, {SEX_STREAM[1]}] against the other Lecture 9 streams "
            f"({', '.join(others)}): " + ("PASS (no coincidence)" if not hits else "FAIL: the same generator as "
                                          + ", ".join(hits))]


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class BasisSpec:
    """A basis family and its knob: kind "poly" (degree d) or "gauss" (m x m centres); standardise its columns?"""
    kind: str
    knob: int
    standardise_basis: bool

    @property
    def tag(self) -> str:
        return f"{'d' if self.kind == 'poly' else 'm'}{self.knob}"

    @property
    def label(self) -> str:
        return (f"polynomial, degree {self.knob}" if self.kind == "poly"
                else f"Gaussian, {self.knob} x {self.knob} centres")


def poly_spec(degree: int) -> BasisSpec:
    return BasisSpec("poly", int(degree), standardise_basis=True)


def gauss_spec(m: int) -> BasisSpec:
    return BasisSpec("gauss", int(m), standardise_basis=False)


@dataclass(frozen=True)
class SexModel:
    """A fitted logistic model on a basis, with the standardisations and the basis it was fitted with."""
    spec: BasisSpec
    input_scaler: Standardiser
    basis_scaler: Standardiser
    centres: np.ndarray            # Gaussian centres (standardised units), None for polynomials
    width: float                   # Gaussian width (standardised units), None for polynomials
    fit: object                    # common.basis.LogisticFit

    def raw_basis(self, Z: np.ndarray) -> np.ndarray:
        if self.spec.kind == "poly":
            return polynomial_basis(Z, self.spec.knob)
        return gaussian_basis(Z, self.centres, self.width)

    def design(self, X: np.ndarray) -> np.ndarray:
        """The (n, M) basis matrix at the points X (original units), as the fit saw it."""
        design = self.raw_basis(self.input_scaler.transform(X))
        return design if self.basis_scaler is None else self.basis_scaler.transform(design)

    def log_odds(self, X: np.ndarray) -> np.ndarray:
        return self.fit.log_odds(self.design(X))

    def proba(self, X: np.ndarray) -> np.ndarray:
        """P(male | x)."""
        return self.fit.predict_proba(self.design(X))

    @property
    def n_basis(self) -> int:
        return len(self.fit.coefficients)


def gauss_layout(Z: np.ndarray, m: int) -> tuple:
    """(centres, width, spacings): an m x m grid over the range of the standardised points Z, width = mean spacing."""
    lo, hi = Z.min(axis=0), Z.max(axis=0)
    spacings = (hi - lo) / (m - 1)
    return grid_centres(lo, hi, m, p=2), float(np.mean(spacings)), spacings


def fit_sex_model(X: np.ndarray, labels: np.ndarray, spec: BasisSpec, penalty: float, setup: SexSetup) -> SexModel:
    """Standardise X, build the basis of spec (on these points), standardise its columns if spec says so, fit."""
    input_scaler = fit_standardiser(X)
    Z = input_scaler.transform(X)
    centres = width = None
    if spec.kind == "poly":
        design = polynomial_basis(Z, spec.knob)
    elif spec.kind == "gauss":
        centres, width, _ = gauss_layout(Z, spec.knob)
        design = gaussian_basis(Z, centres, width)
    else:
        raise ValueError(f"unknown basis kind {spec.kind!r}.")
    basis_scaler = fit_standardiser(design) if spec.standardise_basis else None
    if basis_scaler is not None:
        design = basis_scaler.transform(design)
    fit = penalised_logistic_fit(design, labels, penalty, max_iter=setup.max_iter)
    return SexModel(spec=spec, input_scaler=input_scaler, basis_scaler=basis_scaler, centres=centres, width=width,
                    fit=fit)


def cross_entropy(log_odds: np.ndarray, labels: np.ndarray) -> float:
    """Mean cross-entropy -[y log p + (1 - y) log(1 - p)], p = sigmoid(eta), computed from eta (no overflow)."""
    eta = np.asarray(log_odds, dtype=float)
    return float(np.mean(np.logaddexp(0.0, eta) - labels * eta))


def error_rate(log_odds: np.ndarray, labels: np.ndarray) -> float:
    """Share of points on the wrong side of P = 1/2 (eta = 0; eta = 0 exactly counts as male)."""
    return float(np.mean((np.asarray(log_odds) >= 0).astype(int) != labels))


@dataclass(frozen=True)
class ClassScores:
    """Training and CV scores of one model per knob value, on the same folds."""
    train_ce: np.ndarray
    train_err: np.ndarray
    fold_ce: np.ndarray            # (K, n_values) validation mean cross-entropy per fold
    fold_err: np.ndarray           # (K, n_values) validation error rate per fold
    cv_ce: np.ndarray              # mean over the folds
    cv_ce_se: np.ndarray           # sd over the folds (ddof = 1) / sqrt(K)
    cv_err: np.ndarray
    cv_err_se: np.ndarray
    converged: np.ndarray          # (n_values,) the fit on all the data converged
    fold_not_converged: np.ndarray  # (n_values,) number of fold fits that did not converge
    max_beta: np.ndarray           # (n_values,) max |beta_j| of the fit on all the data
    n_basis: np.ndarray
    best: int                      # minimum CV cross-entropy (ties: the first)
    one_se: int                    # one-SE choice (the simplest within one SE of the minimum)
    models: list = field(repr=False)   # the fits on all the data

    @property
    def threshold(self) -> float:
        return float(self.cv_ce[self.best] + self.cv_ce_se[self.best])


def class_knob_scores(fitters: list, X: np.ndarray, labels: np.ndarray, folds: list, simplicity_order) -> ClassScores:
    """
    Scores of the models fitters[i](X_train, labels_train) -> SexModel, one
    per knob value: training cross-entropy and error rate (fit on all the
    data), and K-fold CV of both (mean and SE over the folds), on folds;
    the minimum of the CV cross-entropy and the one-SE choice
    (common.fitting.one_se_choice; simplicity_order[i] = rank of value i,
    0 = simplest).
    """
    n, k = len(labels), len(folds)
    models = [fitter(X, labels) for fitter in fitters]
    fold_ce, fold_err = np.zeros((k, len(fitters))), np.zeros((k, len(fitters)))
    fold_not_converged = np.zeros(len(fitters), dtype=int)
    for j, val in enumerate(folds):
        train = np.setdiff1d(np.arange(n), val)
        for i, fitter in enumerate(fitters):
            model = fitter(X[train], labels[train])
            eta = model.log_odds(X[val])
            fold_ce[j, i], fold_err[j, i] = cross_entropy(eta, labels[val]), error_rate(eta, labels[val])
            fold_not_converged[i] += not model.fit.converged
    cv_ce, cv_err = fold_ce.mean(axis=0), fold_err.mean(axis=0)
    cv_ce_se, cv_err_se = fold_ce.std(axis=0, ddof=1) / np.sqrt(k), fold_err.std(axis=0, ddof=1) / np.sqrt(k)
    return ClassScores(
        train_ce=np.array([cross_entropy(m.log_odds(X), labels) for m in models]),
        train_err=np.array([error_rate(m.log_odds(X), labels) for m in models]),
        fold_ce=fold_ce, fold_err=fold_err, cv_ce=cv_ce, cv_ce_se=cv_ce_se, cv_err=cv_err, cv_err_se=cv_err_se,
        converged=np.array([m.fit.converged for m in models]), fold_not_converged=fold_not_converged,
        max_beta=np.array([np.abs(m.fit.coefficients).max() for m in models]),
        n_basis=np.array([m.n_basis for m in models]), best=int(np.argmin(cv_ce)),
        one_se=one_se_choice(cv_ce, cv_ce_se, simplicity_order), models=models)


def score_table_lines(scores: ClassScores, names: list) -> list:
    """The report table: one line per model."""
    lines = [f"  {'model':>14}  {'M':>3}  {'train err':>9}  {'train CE':>8}  {'CV CE':>9}  {'SE':>7}  {'CV err':>7}  "
             f"{'SE':>6}  {'max |beta|':>10}  converged (all data; fold fits not converged)"]
    for i, name in enumerate(names):
        mark = ("  <- minimum CV CE" if i == scores.best else "") + ("  <- one-SE choice" if i == scores.one_se else "")
        lines.append(f"  {name:>14}  {scores.n_basis[i]:3d}  {scores.train_err[i]:9.4f}  {scores.train_ce[i]:8.4f}  "
                     f"{scores.cv_ce[i]:9.4f}  {scores.cv_ce_se[i]:7.4f}  {scores.cv_err[i]:7.4f}  "
                     f"{scores.cv_err_se[i]:6.4f}  {scores.max_beta[i]:10.4g}  {'yes' if scores.converged[i] else 'NO'}"
                     f" ({scores.fold_not_converged[i]} of {scores.fold_ce.shape[0]})" + mark)
    return lines


# ----------------------------------------------------------------------
# Maps
# ----------------------------------------------------------------------
def map_grid(setup: SexSetup) -> tuple:
    """(xx, yy, points): the mesh over the axis limits of the two features (original units)."""
    xlim, ylim = feature_axis_limits(setup.features)
    return grid_2d(xlim, ylim, setup.n_grid)


def region_islands(model: SexModel, X: np.ndarray, setup: SexSetup) -> dict:
    """
    The connected regions (4-neighbour, scipy.ndimage.label) of the
    predicted class on the map mesh: how many there are per class, and how
    many contain no penguin (islands in empty corners), with the share of
    the plot area they cover.
    """
    xx, yy, points = map_grid(setup)
    male = (model.log_odds(points) >= 0).reshape(xx.shape)
    xlim, ylim = feature_axis_limits(setup.features)
    col = np.clip(np.round((X[:, 0] - xlim[0]) / (xlim[1] - xlim[0]) * (setup.n_grid - 1)).astype(int), 0,
                  setup.n_grid - 1)
    row = np.clip(np.round((X[:, 1] - ylim[0]) / (ylim[1] - ylim[0]) * (setup.n_grid - 1)).astype(int), 0,
                  setup.n_grid - 1)
    result = {}
    for name, mask in (("male", male), ("female", ~male)):
        labelled, count = ndimage.label(mask)
        occupied = set(labelled[row, col].tolist()) - {0}
        empty = [r for r in range(1, count + 1) if r not in occupied]
        result[name] = dict(regions=count, empty=len(empty),
                            empty_area=float(np.isin(labelled, empty).mean()) if empty else 0.0)
    return result


def island_text(islands: dict) -> str:
    return "; ".join(f"{name}: {v['regions']} region(s), {v['empty']} without any penguin"
                     + (f" ({100 * v['empty_area']:.1f} % of the plot area)" if v["empty"] else "")
                     for name, v in islands.items())


def new_map_figure(setup: SexSetup, legend: bool = False):
    """
    (fig, ax): the 10 cm square plot area, feature axes and labels, on a tight canvas (MAP_MARGINS_CM: room for the
    tick numbers and axis labels only). With legend=True the canvas gets the extra room the legend needs above and
    beside the axes (MAP_LEGEND_MARGINS_CM); the plot area keeps the same left and bottom margins, so every map
    overlays exactly.
    """
    m = MAP_LEGEND_MARGINS_CM if legend else MAP_MARGINS_CM
    fig, ax = new_figure_margins_cm(PLOT_SIDE_CM + m["left"] + m["right"], PLOT_SIDE_CM + m["bottom"] + m["top"], m)
    set_feature_axes(ax, setup.features)
    ax.set_xlabel(feature_label(setup.features[0], "x_1"))
    ax.set_ylabel(feature_label(setup.features[1], "x_2"))
    return fig, ax


def light_rdbu(values: np.ndarray, strength: float, span: float) -> np.ndarray:
    """
    RGB of matplotlib's RdBu at values in [0, 1] (0 red = female, 1 blue =
    male, 0.5 white), using only the central span of the colour map (0.7:
    from 0.15 to 0.85, without its dark ends), blended with white.
    """
    position = 0.5 + span * (np.clip(values, 0.0, 1.0) - 0.5)
    rgb = plt.get_cmap("RdBu")(position)[..., :3]
    return 1.0 - strength * (1.0 - rgb)


def draw_map_background(ax, values: np.ndarray, setup: SexSetup) -> None:
    """values in [0, 1] on the map mesh (row-major, n_grid^2) as a light RdBu image over the axis limits."""
    xlim, ylim = feature_axis_limits(setup.features)
    image = light_rdbu(values.reshape(setup.n_grid, setup.n_grid), setup.background_strength, setup.rdbu_span)
    ax.imshow(image, origin="lower", aspect="auto", extent=(*xlim, *ylim), interpolation="bilinear", zorder=0)


def map_mask(X: np.ndarray, setup: SexSetup) -> np.ndarray:
    """
    (n_grid^2,) True at the map points whose distance to the nearest
    penguin exceeds mask_radius, in standardised units (each feature
    centred and scaled with the mean and sd, ddof = 0, of all the penguins
    X): the regions where the map says nothing the data support.
    """
    _, _, points = map_grid(setup)
    scaler = fit_standardiser(X)
    distance, _ = cKDTree(scaler.transform(X)).query(scaler.transform(points))
    return distance > setup.mask_radius


def draw_mask(ax, mask: np.ndarray, setup: SexSetup) -> None:
    """A white overlay (opacity mask_alpha) on the masked map points, above the background, below the boundary."""
    xlim, ylim = feature_axis_limits(setup.features)
    image = np.ones((setup.n_grid, setup.n_grid, 4))
    image[..., 3] = setup.mask_alpha * mask.reshape(setup.n_grid, setup.n_grid)
    ax.imshow(image, origin="lower", aspect="auto", extent=(*xlim, *ylim), interpolation="nearest", zorder=1)


def draw_boundary(ax, log_odds: np.ndarray, setup: SexSetup, mask: np.ndarray = None) -> None:
    """
    The boundary P(male | x) = 1/2, i.e. eta(x) = 0, in black (nothing if it
    does not cross the map); with mask, not drawn on the masked points.
    """
    xx, yy, _ = map_grid(setup)
    eta = log_odds.reshape(xx.shape)
    if mask is not None:
        eta = np.ma.masked_array(eta, mask.reshape(xx.shape))
    if eta.min() < 0 < eta.max():
        ax.contour(xx, yy, eta, levels=[0.0], colors=BOUNDARY_COLOR, linewidths=BOUNDARY_LW, zorder=2)


def draw_penguins(ax, X: np.ndarray, labels: np.ndarray, species: np.ndarray, colour_by: str = "sex") -> None:
    """The penguins: a marker per species, a colour per sex (colour_by="sex") or per species ("species")."""
    for name in SPECIES_ORDER:
        for sex, value in (("female", 0), ("male", 1)):
            keep = (species == name) & (labels == value)
            color = SEX_COLORS[sex] if colour_by == "sex" else SPECIES_COLORS[name]
            ax.scatter(X[keep, 0], X[keep, 1], marker=SPECIES_MARKERS[name], color=color, **PENGUIN_KWARGS)


def map_legend(ax, colour_by: str = "sex", boundary: bool = False) -> None:
    """Legend above the axes: the sexes (or species) and the species markers, optionally the boundary."""
    handles, labels = [], []
    if colour_by == "sex":
        for sex in ("female", "male"):
            handles.append(Line2D([], [], marker="o", ls="", color=SEX_COLORS[sex], markersize=7))
            labels.append(sex)
        for name in SPECIES_ORDER:
            handles.append(Line2D([], [], marker=SPECIES_MARKERS[name], ls="", color="#555555", markersize=7))
            labels.append(name)
    else:
        for name in SPECIES_ORDER:
            handles.append(Line2D([], [], marker=SPECIES_MARKERS[name], ls="", color=SPECIES_COLORS[name],
                                  markersize=7))
            labels.append(name)
    if boundary:
        handles.append(Line2D([], [], color=BOUNDARY_COLOR, lw=BOUNDARY_LW))
        labels.append(r"$P$ = 1/2")
    legend_above(ax, handles, labels, ncol=3 if len(handles) > 4 else None)


def new_curve_figure(figsize_cm: tuple = L6_FIGSIZE_CM):
    """(fig, ax): the canvas (default 12 x 8 cm) with the L6 margins (the error curves), tick labels 8 pt."""
    fig, ax = new_figure_margins_cm(*figsize_cm, L6_MARGINS_CM)
    ax.tick_params(labelsize=CURVE_TICK_FONTSIZE)
    return fig, ax
