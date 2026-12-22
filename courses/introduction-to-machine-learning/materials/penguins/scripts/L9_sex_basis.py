"""
Lecture 9, slides 17-20 (basis functions, classification example; slide
19's figure is reused on Lecture 10, slide 5): the sex of a penguin from
its bill length and body mass, the three species pooled, with logistic
regression on a polynomial or a Gaussian basis (no penalty), and 5-fold
cross-validation against the degree.

Slide figures (the default FIGURE_SET makes exactly these, minimal = True:
<stem>_minimal.pdf in results/, with one report; the labels and the table
are added on the slides):
    L9_sex_data-sex                         L9 slide 17
    L9_sex_logodds-poly1-mask               L9 slides 18, 20
    L9_sex_logodds-poly2-mask               L9 slides 19, 20; L10 slide 5
    L9_sex_poly-d3-proba-boundary-mask      L9 slide 20 (d = 3, the CV choice)
    L9_sex_poly-d6-proba-boundary-mask      L9 slide 20
Not on the slides (commented out in FIGURE_SET): the species
data figures and the legends, the Gaussian log-odds and maps, the other
polynomial maps, the CV curves, and the variants listed below.

Figures (all families). Every family is built in layers on the same canvas
and axes, so its PDFs overlay; the names list the layers.
    L9_sex_data-<layers>              the penguins, a marker per species;
                                      layer species (species colours) or
                                      sex (sex colours), legend
    L9_sex_logodds-<basis>-<layers>   the "coastline": the log-odds surface
                                      eta(x) as a light RdBu heatmap
                                      (clipped at +- 6), its zero contour
                                      (the boundary) in black, the penguins
                                      on top; for logodds_models (poly 1,
                                      poly 2, gauss 3)
    L9_sex_poly-d<d>-<layers>         decision maps of the polynomial fits,
                                      d = 1, 2, the CV choice (3), 6
                                      (layers proba: light P(male | x)
                                      background; boundary: P = 1/2)
    L9_sex_poly_cv-<layers>           training and CV mean cross-entropy
                                      +- SE against d = 1..6, cv_plot_max_degree
                                      (d = 1..10 are fitted and reported; layers
                                      train, cv, best; onese off by
                                      default, the one-SE choice reported)
    L9_sex_gauss-m<m>-<layers>        decision maps of the Gaussian fits,
                                      m x m centres, m = 3 (chosen) and 6
                                      (flexible) (layers proba, boundary,
                                      centres)
Every map and log-odds figure also has the layers mask (on by default:
white at opacity 0.85 over the map points farther than mask_radius = 0.8,
in standardised units, from every penguin; no boundary there) and legend
(off by default). Other variants (unmasked, 12 x 12 Gaussians, d = 10,
the one-SE layer) are listed in FIGURE_SET, commented out.

Data: penguins/data/penguins_raw.csv through src/data.py load_sex_data():
the three species, rows with a missing sex or feature dropped (n = 333),
features x_1 = bill length (mm), x_2 = body mass (g), label male = 1. The
species is NOT an input (it only sets the markers).

Method (penguins/src/sex.py, common/basis.py). Inputs standardised with
the training mean and sd (ddof = 0); basis on the standardised inputs:
    polynomial  every monomial x_1^a x_2^b with 1 <= a + b <= d, M =
                (d + 1)(d + 2)/2 - 1 columns (65 at d = 10), the columns
                standardised too (training statistics);
    Gaussian    an m x m grid of centres over the range of the
                standardised training data, width s = the grid spacing (the
                mean of the two axes' spacings), M = m^2 columns.
Logistic regression with an intercept and NO penalty (lambda = 0,
scikit-learn penalty=None via common.basis.penalised_logistic_fit, lbfgs,
max_iter 20000): maximum likelihood. A fit that does not converge (e.g. a
separable basis) is reported and kept, never silently penalised.
Cross-validation: 5 folds, ONE plain (not stratified) assignment,
kfold_indices(333, 5, default_rng([random_seed, 9, 2])), the same for every
model; every standardisation and the Gaussian centres come from the
training folds. Loss: mean cross-entropy (drawn); the error rate is
reported, not drawn. One-SE rule: the lowest degree within one SE of the
minimum.

Colours (common/plot_style.py): maps in light RdBu (female side red, male
side blue, white at P = 1/2 / eta = 0), the boundary black, one boundary
per map; penguins coloured by sex (SEX_COLORS), marker by species
(SPECIES_MARKERS); the data figure has a species layer in SPECIES_COLORS;
error curves as in the runner L9 scripts (training black, CV grey +- SE,
one-SE band light grey, black star at the minimum, open star at the one-SE
choice; a triangle on the top edge would mark a value above the axis, none at d = 1..6).

Layout: maps on the penguins layout (src/plotting.py new_lecture_figure():
10 cm square plot area, full margins, as L6_classifier_comparison.py),
axes = the data range of all penguins + 5 % (set_feature_axes()); error
curves 10 x 6.7 cm (cv_figsize_cm) with the L6 margins. minimal = True writes
<stem>_minimal.pdf without any text (tick numbers kept), same canvas.

Output (results/): the PDFs (gitignored), L9_sex_basis.txt (counts,
folds, every table, convergence, separability, islands, overlay check) and
L9_sex_basis.csv (the CV tables; tracked). No randomness beyond the folds.

Notation (settled for Lecture 9): x = (x_1, x_2), phi_j the basis
functions, M their number, beta the coefficients, eta(x) = beta_0 +
beta^T phi(x) the log-odds, d the degree, m the centres per axis, n = 333,
K = 5 folds. Code: features, labels, degree, n_centres.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, MultipleLocator

# Make materials/ importable (for common/ and penguins/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import OverlayCheck, apply_style, draw_error_curves, save_pdf  # noqa: E402
from penguins.src.data import RESULTS_DIR, load_sex_data  # noqa: E402
from penguins.src.models import linearly_separable  # noqa: E402
from penguins.src.sex import (  # noqa: E402
    CURVE_LEGEND_KWARGS, SEX_STREAM, SPECIES_ORDER, SexSetup, class_knob_scores, draw_boundary, draw_map_background,
    draw_mask, draw_penguins, map_mask, fit_sex_model, gauss_layout, gauss_spec, island_text, map_grid, map_legend, new_curve_figure,
    new_map_figure, poly_spec, region_islands, score_table_lines, sex_folds, stream_lines,
)

STEM = "L9_sex"


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    setup: SexSetup = SexSetup()                 # seed, folds, map settings (shared with L9_sex_ridge.py)
    # The polynomial maps: (role, degree); "cv" = the degree with the minimum CV cross-entropy.
    poly_maps: tuple = (("baseline", 1), ("rigid", 2), ("chosen", "cv"), ("flexible", 6))
    cv_degrees: tuple = tuple(range(1, 11))      # d = 1..10: fitted, scored and reported
    cv_plot_max_degree: int = 6                  # the CV-curve figure draws d = 1..this (the fits above are reported only)
    gauss_grids: tuple = (3, 6, 12)              # m: m x m Gaussian centres, all scored (maps: FIGURE_SET)
    gauss_map_grids: tuple = (3, 6)              # the grids with a map; their roles (chosen / flexible) from CV
    logodds_models: tuple = (("poly", 1), ("poly", 2), ("gauss", 3))
    cv_figsize_cm: tuple = (10.0, 6.7)           # canvas of the CV-curve figure (L6 margins; the L6 size is 12 x 8)
    cv_limits: tuple = (0.0, 1.6)                # cross-entropy axis (a value above would be a triangle on the top edge)
    cv_tick_step: float = 0.4
    mark_one_se_choice: bool = True
    minimal: bool = True                        # True: no text; <stem>_minimal.pdf (the slide figures)
    keep_tick_labels: bool = True                # minimal keeps the tick numbers (as the L6 penguins figures)
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry. Default: exactly the slide figures (minimal = True).
# Map layers: proba, boundary, centres (Gaussian), mask (white over the points far from every penguin), legend.
# degree "cv" = the CV choice (d = 3).
FIGURE_SET = [
    dict(family="data", layers=("sex",)),                                         # L9 slide 17
    dict(family="logodds", model=("poly", 1), layers=("mask",)),                  # L9 slides 18, 20
    dict(family="logodds", model=("poly", 2), layers=("mask",)),                  # L9 slides 19, 20; L10 slide 5
    dict(family="poly", degree="cv", layers=("proba", "boundary", "mask")),       # L9 slide 20
    dict(family="poly", degree=6, layers=("proba", "boundary", "mask")),          # L9 slide 20
    # Not on the slides:
    # dict(family="data", layers=("species",)),
    # dict(family="data", layers=("species", "legend")),
    # dict(family="data", layers=("sex", "legend")),
    # dict(family="logodds", model=("gauss", 3), layers=("mask",)),
    # *[dict(family="poly", degree=d, layers=("boundary", "mask")) for d in (1, 2, "cv", 6)],
    # *[dict(family="poly", degree=d, layers=("proba", "boundary", "mask")) for d in (1, 2)],
    # dict(family="poly_cv", layers=("train",)),
    # dict(family="poly_cv", layers=("train", "cv")),
    # dict(family="poly_cv", layers=("train", "cv", "best")),
    # *[dict(family="gauss", m=m, layers=layers) for m in (3, 6)
    #   for layers in (("boundary", "mask"), ("proba", "boundary", "mask"), ("proba", "boundary", "centres", "mask"))],
    # dict(family="poly_cv", layers=("train", "cv", "best", "onese")),               # the one-SE band and choice
    # dict(family="logodds", model=("poly", 2), layers=()),                           # unmasked
    # dict(family="poly", degree="cv", layers=("proba", "boundary")),                 # unmasked
    # dict(family="poly", degree="cv", layers=("proba", "boundary", "mask", "legend")),
    # dict(family="poly", degree=10, layers=("proba", "boundary", "mask")),
    # dict(family="gauss", m=12, layers=("proba", "boundary", "mask")),
    # dict(family="gauss", m=12, layers=("proba", "boundary", "centres")),           # unmasked
    # dict(family="logodds", model=("gauss", 6), layers=("mask",)),
]


def spec_of(kind: str, knob: int):
    return poly_spec(knob) if kind == "poly" else gauss_spec(knob)


def fitter(spec, cfg: Config):
    """fitter(X, labels) -> the unpenalised logistic fit on this basis."""
    return lambda X, labels: fit_sex_model(X, labels, spec, 0.0, cfg.setup)


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
OVERLAY = OverlayCheck()             # axes of every saved figure, by family (reset in main())
WARNINGS = []
SAVED = []


def save(fig, family: str, stem: str, cfg: Config) -> None:
    OVERLAY.record(family, stem, fig)
    WARNINGS.extend(save_pdf(fig, cfg.out_dir, stem, minimal=cfg.minimal, keep_tick_labels=cfg.keep_tick_labels))
    SAVED.append(stem)


def plot_data(X, labels, species, layers: tuple, cfg: Config) -> None:
    """The penguins: species colours (layer species) or sex colours (layer sex), markers by species; legend."""
    colour_by = "sex" if "sex" in layers else "species"
    fig, ax = new_map_figure(cfg.setup, legend="legend" in layers)
    draw_penguins(ax, X, labels, species, colour_by)
    if "legend" in layers:
        map_legend(ax, colour_by)
    save(fig, "map", f"{STEM}_data-" + "-".join(layers), cfg)


def layer_suffix(layers: tuple) -> str:
    return "".join(f"-{layer}" for layer in layers)


def plot_logodds(X, labels, species, model, tag: str, layers: tuple, cfg: Config) -> None:
    """
    eta(x) clipped at +- eta_clip as a light RdBu heatmap, its zero contour in black, the penguins on top; layers
    mask (white over the points far from every penguin, no boundary there) and legend.
    """
    setup = cfg.setup
    _, _, points = map_grid(setup)
    eta = model.log_odds(points)
    mask = map_mask(X, setup) if "mask" in layers else None
    fig, ax = new_map_figure(setup, legend="legend" in layers)
    draw_map_background(ax, (np.clip(eta, -setup.eta_clip, setup.eta_clip) + setup.eta_clip) / (2 * setup.eta_clip),
                        setup)
    if mask is not None:
        draw_mask(ax, mask, setup)
    draw_boundary(ax, eta, setup, mask)
    draw_penguins(ax, X, labels, species, "sex")
    if "legend" in layers:
        map_legend(ax, "sex", boundary=True)
    save(fig, "map", f"{STEM}_logodds-{tag}{layer_suffix(layers)}", cfg)


def plot_map(X, labels, species, model, family: str, tag: str, layers: tuple, cfg: Config) -> None:
    """
    A decision map: layers proba (light P(male | x) background), boundary (P = 1/2), centres (Gaussian, crosses),
    mask (white over the points far from every penguin, no boundary there), legend.
    """
    setup = cfg.setup
    _, _, points = map_grid(setup)
    eta = model.log_odds(points)
    mask = map_mask(X, setup) if "mask" in layers else None
    fig, ax = new_map_figure(setup, legend="legend" in layers)
    if "proba" in layers:
        draw_map_background(ax, model.proba(points), setup)
    if mask is not None:
        draw_mask(ax, mask, setup)
    if "boundary" in layers:
        draw_boundary(ax, eta, setup, mask)
    draw_penguins(ax, X, labels, species, "sex")
    if "centres" in layers and model.centres is not None:
        centres = model.centres * model.input_scaler.sd + model.input_scaler.mean        # back to mm and g
        ax.scatter(centres[:, 0], centres[:, 1], marker="x", s=18, color="#929292", linewidths=0.9, zorder=5,
                   clip_on=False)
    if "legend" in layers:
        map_legend(ax, "sex", boundary="boundary" in layers)
    save(fig, "map", f"{STEM}_{family}-{tag}{layer_suffix(layers)}", cfg)


def plotted_degrees(degrees, cfg: Config) -> list:
    """The degrees the CV-curve figure draws: those up to cfg.cv_plot_max_degree (a prefix of the fitted ones)."""
    return [d for d in degrees if d <= cfg.cv_plot_max_degree]


def plot_poly_cv(scores, degrees, layers: tuple, cfg: Config) -> None:
    """Training and CV mean cross-entropy +- SE against the degree (flexibility to the right)."""
    fig, ax = new_curve_figure(cfg.cv_figsize_cm)
    lo, hi = cfg.cv_limits
    shown = plotted_degrees(degrees, cfg)                       # d = 1..cv_plot_max_degree; the rest is only reported
    n_shown = len(shown)
    if scores.best >= n_shown or (cfg.mark_one_se_choice and scores.one_se >= n_shown):
        raise ValueError(f"the minimum CV (d = {degrees[scores.best]}) or the one-SE choice (d = "
                         f"{degrees[scores.one_se]}) lies beyond cv_plot_max_degree = {cfg.cv_plot_max_degree}.")
    handles, labels = draw_error_curves(ax, shown, scores.train_ce[:n_shown], scores.cv_ce[:n_shown],
                                        scores.cv_ce_se[:n_shown], layers, best_index=scores.best,
                                        one_se_index=scores.one_se if cfg.mark_one_se_choice else None, y_top=hi)
    ax.set_xlim(shown[0] - 0.6, shown[-1] + 0.6)
    ax.xaxis.set_major_locator(FixedLocator(list(shown)))
    ax.set_xlabel("polynomial degree $d$")
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(MultipleLocator(cfg.cv_tick_step))
    ax.set_ylabel("cross-entropy", labelpad=2)         # "mean" dropped: the longer label is taller than the 10 x 6.7 cm plot
    ax.legend(handles, labels, loc="upper left", ncols=2, columnspacing=1.0, **CURVE_LEGEND_KWARGS)
    save(fig, "poly_cv", f"{STEM}_poly_cv-" + "-".join(layers), cfg)


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def count_lines(labels, species) -> list:
    lines = [f"  {'species':>10}  {'female':>6}  {'male':>5}  {'total':>5}"]
    for name in SPECIES_ORDER:
        f, m = int(np.sum((species == name) & (labels == 0))), int(np.sum((species == name) & (labels == 1)))
        lines.append(f"  {name:>10}  {f:6d}  {m:5d}  {f + m:5d}")
    lines.append(f"  {'all':>10}  {int(np.sum(labels == 0)):6d}  {int(np.sum(labels == 1)):5d}  {len(labels):5d}")
    return lines


def model_lines(X, labels, scores, names, cfg: Config) -> list:
    """Separability of each basis (on all the data) and the islands of each fit's map."""
    lines = []
    for name, model in zip(names, scores.models):
        separable = linearly_separable(model.design(X), labels == 1)
        lines.append(f"  {name:>14}: classes separable by this basis (a linear program on the {model.n_basis} "
                     f"columns): {'YES (the maximum-likelihood coefficients do not exist)' if separable else 'no'}; "
                     f"map regions: {island_text(region_islands(model, X, cfg.setup))}")
    return lines


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    plt.rcParams["figure.max_open_warning"] = 0       # about 30 figures stay open for plt.show()
    OVERLAY.families.clear()
    WARNINGS.clear()
    SAVED.clear()
    setup = cfg.setup
    X, labels, species = load_sex_data(setup.features)
    folds = sex_folds(len(labels), setup)
    notes = []

    degrees = list(cfg.cv_degrees)
    poly = class_knob_scores([fitter(poly_spec(d), cfg) for d in degrees], X, labels, folds, degrees)
    grids = list(cfg.gauss_grids)
    gauss = class_knob_scores([fitter(gauss_spec(m), cfg) for m in grids], X, labels, folds, grids)
    cv_degree = degrees[poly.best]
    model_of = {("poly", d): m for d, m in zip(degrees, poly.models)}
    model_of.update({("gauss", m): model for m, model in zip(grids, gauss.models)})

    def get_model(kind, knob):
        if (kind, knob) not in model_of:
            model_of[(kind, knob)] = fitter(spec_of(kind, knob), cfg)(X, labels)
        return model_of[(kind, knob)]

    for spec in figure_set:
        family = spec["family"]
        if family == "data":
            plot_data(X, labels, species, spec["layers"], cfg)
        elif family == "logodds":
            kind, knob = spec["model"]
            plot_logodds(X, labels, species, get_model(kind, knob), f"{kind}{knob}", spec.get("layers", ()), cfg)
        elif family == "poly":
            degree = cv_degree if spec["degree"] == "cv" else spec["degree"]
            plot_map(X, labels, species, get_model("poly", degree), "poly", f"d{degree}", spec["layers"], cfg)
        elif family == "poly_cv":
            plot_poly_cv(poly, degrees, spec["layers"], cfg)
        elif family == "gauss":
            plot_map(X, labels, species, get_model("gauss", spec["m"]), "gauss", f"m{spec['m']}", spec["layers"], cfg)
        else:
            raise ValueError(f"unknown figure family {family!r}.")

    log = Report()
    log.rule("L9_sex_basis: basis functions for the sex of a penguin (Lecture 9, slides 17-20)")
    log(f"  data           : penguins_raw.csv via load_sex_data(): the three species, rows with a missing sex or "
        f"feature dropped, n = {len(labels)}; features x_1 = {setup.features[0]}, x_2 = {setup.features[1]}; "
        f"male = 1; the species is not an input")
    log("\n".join(count_lines(labels, species)))
    log(f"  random_seed    : {setup.random_seed}; folds kfold_indices({len(labels)}, {setup.n_folds}, default_rng("
        f"[{setup.random_seed}, {SEX_STREAM[0]}, {SEX_STREAM[1]}])), plain (not stratified), sizes "
        f"{[len(f) for f in folds]}")
    log("  share of males per fold: " + ", ".join(f"{labels[f].mean():.3f}" for f in folds)
        + f" (all: {labels.mean():.3f})")
    log("\n".join(stream_lines(setup)))
    log(f"  fits           : logistic regression, intercept, NO penalty (lambda = 0), lbfgs, max_iter "
        f"{setup.max_iter}; inputs standardised (training statistics), polynomial columns standardised too")
    log(f"  loss           : mean cross-entropy (CE, drawn); error rate (reported); CV = mean over the {setup.n_folds} "
        f"folds, SE = sd / sqrt({setup.n_folds})")
    log()
    log.rule("1. Polynomial bases, d = 1..10", "-")
    log("  maps (role: degree): " + ", ".join(f"{role}: d = {cv_degree if d == 'cv' else d}"
                                              + (" (the CV choice)" if d == "cv" else "") for role, d in cfg.poly_maps))
    names = [f"d = {d}" for d in degrees]
    log("\n".join(score_table_lines(poly, names)))
    within = [degrees[i] for i in np.flatnonzero(poly.cv_ce <= poly.threshold)]
    log(f"  minimum CV CE: d = {degrees[poly.best]} ({poly.cv_ce[poly.best]:.4f}, SE {poly.cv_ce_se[poly.best]:.4f}); "
        f"one-SE threshold {poly.threshold:.4f}, within it d = {', '.join(map(str, within))}; one-SE choice d = "
        f"{degrees[poly.one_se]}; minimum CV error rate at d = {degrees[int(np.argmin(poly.cv_err))]} "
        f"({poly.cv_err.min():.4f})")
    n_shown = len(plotted_degrees(degrees, cfg))
    above = [f"d = {d} ({v:.3g})" for d, v in zip(degrees[:n_shown], poly.cv_ce[:n_shown]) if v > cfg.cv_limits[1]]
    top = poly.cv_ce[:n_shown] + poly.cv_ce_se[:n_shown]            # the top of every drawn SE bar
    over_bar = [f"d = {d} (top {v:.4f})" for d, v in zip(degrees[:n_shown], top) if v > cfg.cv_limits[1]]
    log(f"  CV-curve figure: d = {degrees[0]}..{degrees[n_shown - 1]} drawn (cv_plot_max_degree = "
        f"{cfg.cv_plot_max_degree}; d = {degrees[n_shown]}..{degrees[-1]} fitted and reported only); CE axis "
        f"{cfg.cv_limits[0]:g} to {cfg.cv_limits[1]:g}: " + (
        f"{len(above)} CV value(s) above it, drawn as triangles: {', '.join(above)}" if above else
        "every drawn CV value inside, no triangle")
        + ("; SE bar(s) reaching above the axis (cut at its top edge): " + ", ".join(over_bar) if over_bar else
           "; every SE bar inside"))
    log("\n".join(model_lines(X, labels, poly, names, cfg)))
    if poly.best in (0, len(degrees) - 1):
        notes.append(f"polynomials: the CV minimum is at the edge of the grid (d = {degrees[poly.best]})")
    if not poly.converged.all() or poly.fold_not_converged.any():
        notes.append("polynomials: some unpenalised fits did not converge (see the table); kept, not penalised")
    log()
    log.rule("2. Gaussian bases, m x m centres", "-")
    for m, model in zip(grids, gauss.models):
        _, width, spacings = gauss_layout(model.input_scaler.transform(X), m)
        log(f"  m = {m}: M = {m * m} centres; spacing {spacings[0]:.3f} (x_1) and {spacings[1]:.3f} (x_2) "
            f"standardised units, width s = their mean {width:.3f}")
    names_g = [f"m = {m}" for m in grids]
    log("\n".join(score_table_lines(gauss, names_g)))
    log("\n".join(model_lines(X, labels, gauss, names_g, cfg)))
    mapped = [grids.index(m) for m in cfg.gauss_map_grids]
    best_mapped = min(mapped, key=lambda i: gauss.cv_ce[i])
    log("  maps (roles from CV among the mapped grids): " + ", ".join(
        f"m = {grids[i]}: {'chosen' if i == best_mapped else 'flexible'} (CV CE {gauss.cv_ce[i]:.4f})" for i in mapped)
        + "; m = 12 on no default figure (it separates the sexes)")
    if not gauss.converged.all() or gauss.fold_not_converged.any():
        notes.append("Gaussians: some unpenalised fits did not converge (see the table); kept, not penalised")
    log()
    log.rule("3. Mask and log-odds maps (the coastline)", "-")
    mask = map_mask(X, setup)
    log(f"  mask: map points farther than {setup.mask_radius:g} (standardised units, all penguins) from every "
        f"penguin, white at opacity {setup.mask_alpha:g}, no boundary there: {100 * mask.mean():.1f} % of the map")
    for kind, knob in cfg.logodds_models:
        model = get_model(kind, knob)
        _, _, points = map_grid(setup)
        eta = model.log_odds(points)
        log(f"  {spec_of(kind, knob).label}: eta over the unmasked map from {eta[~mask].min():.3g} to "
            f"{eta[~mask].max():.3g}; {100 * np.mean(np.abs(eta[~mask]) > setup.eta_clip):.1f} % of the unmasked map "
            f"beyond +- {setup.eta_clip:g} (clipped; over the whole map {100 * np.mean(np.abs(eta) > setup.eta_clip):.1f} %)")
    for name, scores, values in (("polynomials", poly, names), ("Gaussians", gauss, names_g)):
        for value, model in zip(values, scores.models):
            islands = region_islands(model, X, setup)
            empty = sum(v["empty"] for v in islands.values())
            if empty:
                notes.append(f"{name}, {value}: {empty} map region(s) without any penguin (islands)")
    log()
    log.rule("4. Figures", "-")
    log(f"  {len(SAVED)} PDF(s)" + (" (minimal)" if cfg.minimal else "") + ":")
    for stem in SAVED:
        log(f"    {stem}{'_minimal' if cfg.minimal else ''}.pdf")
    log("  overlay check (one axes rectangle and the same limits per family):")
    log("\n".join(OVERLAY.lines(show=("map",))))
    log("  clipping warnings: " + ("; ".join(WARNINGS) if WARNINGS else "none"))
    log()
    log.rule("5. To look at", "-")
    log("\n".join(f"  - {note}" for note in notes) if notes else "  nothing flagged")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / f"{STEM}_basis.txt")
    rows = []
    for family, scores, knobs in (("polynomial", poly, degrees), ("gaussian", gauss, grids)):
        for i, knob in enumerate(knobs):
            rows.append(dict(family=family, knob=knob, n_basis=scores.n_basis[i], train_ce=scores.train_ce[i],
                             train_err=scores.train_err[i], cv_ce=scores.cv_ce[i], cv_ce_se=scores.cv_ce_se[i],
                             cv_err=scores.cv_err[i], cv_err_se=scores.cv_err_se[i], max_abs_beta=scores.max_beta[i],
                             converged=bool(scores.converged[i]),
                             fold_fits_not_converged=int(scores.fold_not_converged[i])))
    # 6 significant digits: the last digits depend on the BLAS/LAPACK under numpy.
    pd.DataFrame(rows).to_csv(cfg.out_dir / f"{STEM}_basis.csv", index=False, float_format="%.6g")
    print(f"Saved table to {cfg.out_dir / (STEM + '_basis.csv')}")
    if not OVERLAY.ok():
        sys.exit("overlay check failed: see the report")
    plt.show()


if __name__ == "__main__":
    main()
