"""
Lecture 9, slide 31 (regularisation, classification example): penalised
logistic regression of the sex of a penguin on a polynomial basis of
degree 10 of bill length and body mass (M = 65 basis functions): the maps
at four penalties, training and 5-fold CV cross-entropy against the
penalty, the coefficient path and the log-odds at lambda_hat.

Slide figures (the default FIGURE_SET makes exactly these, minimal = True:
<stem>_minimal.pdf in results/, with one report; the lambda labels are
added on the slide):
    L9_sex_ridge_map-lam0-proba-boundary-mask     L9 slide 31: lambda = 0
    L9_sex_ridge_map-lamhat-proba-boundary-mask   L9 slide 31: lambda_hat
                                                  = 0.562
    L9_sex_ridge_map-large-proba-boundary-mask    L9 slide 31: lambda = 100
    L9_sex_ridge_path                             L9 slide 31
Not on the slides (commented out in FIGURE_SET): the maps at
small_penalty, the boundary-only maps, the CV curves and the log-odds.

Figures (all families). Each family is built on one canvas and axes, so its
PDFs overlay (the maps also overlay those of L9_sex_basis.py).
    L9_sex_ridge_map-<lam>-<layers>   decision maps at lambda = 0 ("lam0"),
                                      small_penalty ("small"), lambda_hat
                                      ("lamhat", the CV minimum of the
                                      cross-entropy) and large_penalty
                                      ("large"); layers proba (light
                                      P(male | x) background), boundary
    L9_sex_ridge_cv-<layers>          training and CV mean cross-entropy
                                      +- SE against lambda (log axis,
                                      reversed: flexibility grows to the
                                      right), lambda = 0 as diamonds at a
                                      tick "0" past the smallest lambda;
                                      layers train, cv, best, onese
    L9_sex_ridge_path                 the 65 coefficients beta_j(lambda),
                                      brown line at lambda_hat, the lambda
                                      = 0 coefficients as dots at the "0"
                                      tick
    L9_sex_ridge_logodds              eta(x) at lambda_hat (as the
                                      L9_sex_logodds figures)
Every map and log-odds figure also has the layers mask (on by default:
white over the map points far from every penguin, no boundary there) and
legend (off by default). The CV curves show no one-SE layer by default
(the one-SE choice is in the report). The lambda = 0 fit does not converge
(no maximum-likelihood fit: the report says so). Other variants are listed
in FIGURE_SET, commented out.

Data and folds: those of L9_sex_basis.py (penguins/src/sex.py: n = 333,
x_1 bill length, x_2 body mass, male = 1; kfold_indices(333, 5,
default_rng([19112026, 9, 2]))).

Method: inputs standardised, the polynomial basis of degree 10 (65
columns), the columns standardised (training statistics), logistic
regression minimising -log L + lambda ||beta||^2 (ISL convention: the SUM
of the cross-entropy over the points; intercept not penalised), i.e.
scikit-learn's C = 1 / (2 lambda) (common/basis.py; checked by
runner/checks/L9_check_basis.py). Penalty grid np.logspace(-6, 4, 41),
down to 1e-6 so that the CV curve rises on the flexible side, plus lambda
= 0 (no penalty) computed apart. lambda_hat = the grid value with the
minimum CV cross-entropy; one-SE rule: the largest lambda within one SE.

Comparison number (report only, for the slide text): plain linear logistic
regression, no basis and no penalty, on bill length, body mass AND the
species (two dummy columns, Adelie the reference), same folds.

Colours and layout: as L9_sex_basis.py (maps on the penguins layout, light
RdBu, black boundary; error curves 12 x 8 cm). Coefficient path: thin grey
lines. minimal = True: <stem>_minimal.pdf without text (tick numbers kept).

Output (results/): the PDFs (gitignored), L9_sex_ridge.txt and
L9_sex_ridge.csv (the CV table; tracked). No randomness beyond the folds.

Notation: lambda the penalty (penalty in code), beta the coefficients,
eta the log-odds, M = 65, d = 10.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

# Make materials/ importable (for common/ and penguins/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.basis import penalised_logistic_fit  # noqa: E402
from common.data_io import Report  # noqa: E402
from common.plot_style import (  # noqa: E402
    ROLE_COLORS, OverlayCheck, apply_style, draw_error_curves, draw_zero_penalty_points, penalty_axis, save_pdf,
    zero_penalty_position,
)
from penguins.src.data import RESULTS_DIR, load_sex_data  # noqa: E402
from penguins.src.sex import (  # noqa: E402
    CURVE_LEGEND_KWARGS, SPECIES_ORDER, SexSetup, class_knob_scores, cross_entropy, draw_boundary,
    draw_map_background, draw_mask, draw_penguins, map_mask, error_rate, fit_sex_model, island_text, map_grid, map_legend, new_curve_figure,
    new_map_figure, poly_spec, region_islands, sex_folds,
)

STEM = "L9_sex_ridge"


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    setup: SexSetup = SexSetup()                 # seed, folds, map settings (shared with L9_sex_basis.py)
    ridge_degree: int = 10                       # M = 65 basis functions
    penalties: np.ndarray = field(default_factory=lambda: np.logspace(-6, 4, 41))    # the lambda grid
    small_penalty: float = 1e-4                  # the "small" map
    large_penalty: float = 100.0                 # the "large" map
    zero_offset_decades: float = 1.5             # lambda = 0 drawn this many decades past the smallest lambda
    cv_limits: tuple = (0.0, 1.6)                # cross-entropy axis (values above: triangles on the top edge)
    cv_tick_step: float = 0.4
    path_limits: tuple = (-15.0, 15.0)           # beta axis of the path (larger coefficients leave the axis)
    mark_one_se_choice: bool = True
    minimal: bool = True                        # True: no text; <stem>_minimal.pdf
    keep_tick_labels: bool = True
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry. Default: exactly the slide figures. Map penalties: "zero", "small", "cv", "large".
# Map layers: proba, boundary, mask, legend.
FIGURE_SET = [
    dict(family="map", penalty="zero", layers=("proba", "boundary", "mask")),     # L9 slide 31
    dict(family="map", penalty="cv", layers=("proba", "boundary", "mask")),       # L9 slide 31
    dict(family="map", penalty="large", layers=("proba", "boundary", "mask")),    # L9 slide 31
    dict(family="path"),                                                          # L9 slide 31
    # Not on the slides:
    # dict(family="map", penalty="small", layers=("proba", "boundary", "mask")),
    # *[dict(family="map", penalty=name, layers=("boundary", "mask")) for name in ("zero", "small", "cv", "large")],
    # dict(family="cv", layers=("train",)),
    # dict(family="cv", layers=("train", "cv")),
    # dict(family="cv", layers=("train", "cv", "best")),
    # dict(family="logodds", layers=("mask",)),
    # dict(family="cv", layers=("train", "cv", "best", "onese")),             # the one-SE band and choice
    # dict(family="map", penalty="cv", layers=("proba", "boundary")),         # unmasked
    # dict(family="map", penalty="cv", layers=("proba", "boundary", "mask", "legend")),
    # dict(family="logodds", layers=()),                                      # unmasked
]
PENALTY_TAGS = {"zero": "lam0", "small": "small", "cv": "lamhat", "large": "large"}


def ridge_fitter(penalty: float, cfg: Config):
    return lambda X, labels: fit_sex_model(X, labels, poly_spec(cfg.ridge_degree), penalty, cfg.setup)


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
OVERLAY = OverlayCheck()
WARNINGS = []
SAVED = []


def save(fig, family: str, stem: str, cfg: Config) -> None:
    OVERLAY.record(family, stem, fig)
    WARNINGS.extend(save_pdf(fig, cfg.out_dir, stem, minimal=cfg.minimal, keep_tick_labels=cfg.keep_tick_labels))
    SAVED.append(stem)


def layer_suffix(layers: tuple) -> str:
    return "".join(f"-{layer}" for layer in layers)


def plot_map(X, labels, species, model, tag: str, layers: tuple, cfg: Config) -> None:
    """A decision map: layers proba, boundary, mask (white far from every penguin, no boundary there), legend."""
    setup = cfg.setup
    _, _, points = map_grid(setup)
    mask = map_mask(X, setup) if "mask" in layers else None
    fig, ax = new_map_figure(setup, legend="legend" in layers)
    if "proba" in layers:
        draw_map_background(ax, model.proba(points), setup)
    if mask is not None:
        draw_mask(ax, mask, setup)
    if "boundary" in layers:
        draw_boundary(ax, model.log_odds(points), setup, mask)
    draw_penguins(ax, X, labels, species, "sex")
    if "legend" in layers:
        map_legend(ax, "sex", boundary="boundary" in layers)
    save(fig, "map", f"{STEM}_map-{tag}{layer_suffix(layers)}", cfg)


def plot_logodds(X, labels, species, model, layers: tuple, cfg: Config) -> None:
    """eta(x) at lambda_hat clipped at +- eta_clip (light RdBu), its zero contour; layers mask, legend."""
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
    save(fig, "map", f"{STEM}_logodds{layer_suffix(layers)}", cfg)


def plot_cv(scores, zero, layers: tuple, cfg: Config) -> None:
    """Training and CV mean cross-entropy +- SE against lambda (reversed log axis), lambda = 0 as diamonds."""
    fig, ax = new_curve_figure()
    lo, hi = cfg.cv_limits
    handles, labels = draw_error_curves(ax, cfg.penalties, scores.train_ce, scores.cv_ce, scores.cv_ce_se, layers,
                                        best_index=scores.best,
                                        one_se_index=scores.one_se if cfg.mark_one_se_choice else None, y_top=hi)
    x_zero = penalty_axis(ax, cfg.penalties, offset_decades=cfg.zero_offset_decades)
    zero_handles, zero_labels = draw_zero_penalty_points(ax, x_zero, zero.train_ce[0], zero.cv_ce[0], zero.cv_ce_se[0],
                                                         layers, hi)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_locator(MultipleLocator(cfg.cv_tick_step))
    ax.set_ylabel("mean cross-entropy", labelpad=2)
    ax.legend(handles + zero_handles, labels + zero_labels, loc="upper left", ncols=2, columnspacing=1.0,
              **CURVE_LEGEND_KWARGS)
    save(fig, "cv", f"{STEM}_cv-" + "-".join(layers), cfg)


def plot_path(coefficients: np.ndarray, zero_coefficients: np.ndarray, penalty_hat: float, cfg: Config) -> None:
    fig, ax = new_curve_figure()
    lo, hi = cfg.path_limits
    span = hi - lo
    for j in range(coefficients.shape[1]):
        ax.plot(cfg.penalties, np.clip(coefficients[:, j], lo - 20 * span, hi + 20 * span), color="#929292", lw=0.7,
                zorder=3)
    x_zero = penalty_axis(ax, cfg.penalties, offset_decades=cfg.zero_offset_decades)
    ax.plot(np.full(len(zero_coefficients), x_zero), zero_coefficients, ls="", marker="o", ms=2.5, color="#929292",
            zorder=3)
    ax.axhline(0.0, color="black", lw=0.5, zorder=1)
    ax.axvline(penalty_hat, color=ROLE_COLORS["chosen"], lw=1.5, zorder=2)
    ax.set_ylim(lo, hi)
    ax.set_ylabel(r"coefficients $\beta_j$")
    ax.legend([Line2D([], [], color=ROLE_COLORS["chosen"], lw=1.5)], [r"$\hat\lambda$"], loc="upper left",
              **CURVE_LEGEND_KWARGS)
    save(fig, "path", f"{STEM}_path", cfg)


# ----------------------------------------------------------------------
# The comparison number: linear logistic regression with the species
# ----------------------------------------------------------------------
def species_comparison(X, labels, species, folds, cfg: Config) -> dict:
    """
    Plain linear logistic regression (no basis, no penalty) on bill length,
    body mass and two species dummies (Chinstrap, Gentoo; Adelie the
    reference), inputs standardised with the training statistics (no effect
    without a penalty), same folds: CV error rate and cross-entropy.
    """
    dummies = np.column_stack([(species == name).astype(float) for name in SPECIES_ORDER[1:]])
    design = np.column_stack([X, dummies])
    fold_ce, fold_err, converged = [], [], []
    for val in folds:
        train = np.setdiff1d(np.arange(len(labels)), val)
        mean, sd = design[train].mean(axis=0), design[train].std(axis=0)
        fit = penalised_logistic_fit((design[train] - mean) / sd, labels[train], 0.0, max_iter=cfg.setup.max_iter)
        eta = fit.log_odds((design[val] - mean) / sd)
        fold_ce.append(cross_entropy(eta, labels[val]))
        fold_err.append(error_rate(eta, labels[val]))
        converged.append(fit.converged)
    k = len(folds)
    return dict(cv_ce=float(np.mean(fold_ce)), cv_ce_se=float(np.std(fold_ce, ddof=1) / np.sqrt(k)),
                cv_err=float(np.mean(fold_err)), cv_err_se=float(np.std(fold_err, ddof=1) / np.sqrt(k)),
                converged=all(converged))


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    plt.rcParams["figure.max_open_warning"] = 0
    OVERLAY.families.clear()
    WARNINGS.clear()
    SAVED.clear()
    setup = cfg.setup
    X, labels, species = load_sex_data(setup.features)
    folds = sex_folds(len(labels), setup)
    penalties = np.asarray(cfg.penalties, dtype=float)
    notes = []

    scores = class_knob_scores([ridge_fitter(lam, cfg) for lam in penalties], X, labels, folds,
                               simplicity_order=np.argsort(np.argsort(-penalties)))
    penalty_hat, penalty_one_se = float(penalties[scores.best]), float(penalties[scores.one_se])
    zero = class_knob_scores([ridge_fitter(0.0, cfg)], X, labels, folds, [0])
    named = {"zero": 0.0, "small": cfg.small_penalty, "cv": penalty_hat, "large": cfg.large_penalty}
    map_scores = class_knob_scores([ridge_fitter(named[name], cfg) for name in named], X, labels, folds,
                                   list(range(len(named))))
    models = dict(zip(named, map_scores.models))
    coefficients = np.array([m.fit.coefficients for m in scores.models])

    for spec in figure_set:
        family = spec["family"]
        if family == "map":
            plot_map(X, labels, species, models[spec["penalty"]], PENALTY_TAGS[spec["penalty"]], spec["layers"], cfg)
        elif family == "cv":
            plot_cv(scores, zero, spec["layers"], cfg)
        elif family == "path":
            plot_path(coefficients, models["zero"].fit.coefficients, penalty_hat, cfg)
        elif family == "logodds":
            plot_logodds(X, labels, species, models["cv"], spec.get("layers", ()), cfg)
        else:
            raise ValueError(f"unknown figure family {family!r}.")

    log = Report()
    log.rule("L9_sex_ridge: penalised logistic regression for the sex of a penguin (Lecture 9, slide 31)")
    log(f"  data and folds : those of L9_sex_basis.py (n = {len(labels)}, folds sizes {[len(f) for f in folds]}, "
        f"default_rng([{setup.random_seed}, 9, 2]))")
    log(f"  basis          : polynomial, degree {cfg.ridge_degree}, M = {scores.n_basis[0]} columns, standardised")
    log(f"  objective      : -log L + lambda ||beta||^2 (sum of the cross-entropy; intercept not penalised); "
        f"scikit-learn C = 1 / (2 lambda)")
    log(f"  penalty grid   : {len(penalties)} values, log-spaced from {penalties.min():g} to {penalties.max():g}, "
        f"plus lambda = 0 apart")
    log()
    log.rule("1. Training and 5-fold CV against lambda", "-")
    log(f"  {'lambda':>9}  {'train CE':>8}  {'train err':>9}  {'CV CE':>8}  {'SE':>7}  {'CV err':>7}  {'SE':>6}  "
        f"{'max |beta|':>10}  converged")
    for i, lam in enumerate(penalties):
        mark = ("  <- minimum CV CE" if i == scores.best else "") + ("  <- one-SE choice" if i == scores.one_se else "")
        log(f"  {lam:9.3g}  {scores.train_ce[i]:8.4f}  {scores.train_err[i]:9.4f}  {scores.cv_ce[i]:8.4f}  "
            f"{scores.cv_ce_se[i]:7.4f}  {scores.cv_err[i]:7.4f}  {scores.cv_err_se[i]:6.4f}  {scores.max_beta[i]:10.4g}"
            f"  {'yes' if scores.converged[i] else 'NO'} ({scores.fold_not_converged[i]} fold fits not)" + mark)
    log(f"  lambda = 0: train CE {zero.train_ce[0]:.4f}, train err {zero.train_err[0]:.4f}, CV CE {zero.cv_ce[0]:.4f} "
        f"(SE {zero.cv_ce_se[0]:.4f}), CV err {zero.cv_err[0]:.4f}, max |beta| {zero.max_beta[0]:.4g}, converged "
        f"{'yes' if zero.converged[0] else 'NO'} ({zero.fold_not_converged[0]} fold fits not)")
    edge = scores.best in (0, len(penalties) - 1)
    log(f"  lambda_hat (minimum CV CE) = {penalty_hat:.4g}: CV CE {scores.cv_ce[scores.best]:.4f} (SE "
        f"{scores.cv_ce_se[scores.best]:.4f}), CV error rate {scores.cv_err[scores.best]:.4f} (SE "
        f"{scores.cv_err_se[scores.best]:.4f})" + ("  [AT THE EDGE of the grid]" if edge else ""))
    within = penalties[scores.cv_ce <= scores.threshold]
    log(f"  one-SE rule: threshold {scores.threshold:.4f}; {len(within)} penalties within one SE (from "
        f"{within.min():.3g} to {within.max():.3g}); the choice (the largest) is lambda = {penalty_one_se:.4g}: CV CE "
        f"{scores.cv_ce[scores.one_se]:.4f}, CV error rate {scores.cv_err[scores.one_se]:.4f} (SE "
        f"{scores.cv_err_se[scores.one_se]:.4f})")
    flexible_end = scores.cv_ce[np.argmin(penalties)]
    log(f"  flexible arm: CV CE at the smallest lambda ({penalties.min():g}) {flexible_end:.4f}, "
        f"{flexible_end / scores.cv_ce[scores.best]:.3g} times the minimum; at lambda = 0 {zero.cv_ce[0]:.4g}")
    above = int(np.sum(scores.cv_ce > cfg.cv_limits[1]))
    log(f"  CE axis {cfg.cv_limits[0]:g} to {cfg.cv_limits[1]:g}: {above} of {len(penalties)} CV values above it"
        + (", lambda = 0 above it too" if zero.cv_ce[0] > cfg.cv_limits[1] else "") + " (triangles on the top edge)")
    if edge:
        notes.append("lambda_hat is at the edge of the penalty grid")
    if flexible_end < 1.2 * scores.cv_ce[scores.best]:
        notes.append("the CV curve barely rises on the flexible side of the grid (no clear left arm)")
    if not scores.converged.all() or scores.fold_not_converged.any() or not zero.converged[0]:
        notes.append("some fits did not converge (see the table)")
    log()
    log.rule("2. The four maps", "-")
    for i, (name, lam) in enumerate(named.items()):
        if name == "zero" and not map_scores.converged[i]:
            log(f"  {PENALTY_TAGS[name]:>6}: no maximum-likelihood fit: optimiser stopped ("
                f"{map_scores.models[i].fit.warning or 'max_iter reached'}); the map shows where it stopped")
        log(f"  {PENALTY_TAGS[name]:>6}: lambda = {lam:.4g}; train err {map_scores.train_err[i]:.4f}, CV err "
            f"{map_scores.cv_err[i]:.4f}, CV CE {map_scores.cv_ce[i]:.4f}, max |beta| {map_scores.max_beta[i]:.4g}, "
            f"converged {'yes' if map_scores.converged[i] else 'NO'}; regions: "
            f"{island_text(region_islands(models[name], X, setup))}")
        if sum(v["empty"] for v in region_islands(models[name], X, setup).values()):
            notes.append(f"map {PENALTY_TAGS[name]} (lambda = {lam:.3g}) has region(s) without any penguin (islands)")
    _, _, points = map_grid(setup)
    eta = models["cv"].log_odds(points)
    mask = map_mask(X, setup)
    log(f"  mask: map points farther than {setup.mask_radius:g} (standardised units) from every penguin, "
        f"{100 * mask.mean():.1f} % of the map, white at opacity {setup.mask_alpha:g}, no boundary there")
    log(f"  log-odds at lambda_hat: over the unmasked map from {eta[~mask].min():.3g} to {eta[~mask].max():.3g}, "
        f"{100 * np.mean(np.abs(eta[~mask]) > setup.eta_clip):.1f} % beyond +- {setup.eta_clip:g} (clipped; over the "
        f"whole map {eta.min():.3g} to {eta.max():.3g}, {100 * np.mean(np.abs(eta) > setup.eta_clip):.1f} %)")
    log()
    log.rule("3. Coefficient path", "-")
    inside = scores.max_beta <= max(abs(cfg.path_limits[0]), abs(cfg.path_limits[1]))
    log(f"  beta axis {cfg.path_limits[0]:g} to {cfg.path_limits[1]:g}; max |beta_j| inside it for {int(inside.sum())} "
        f"of {len(penalties)} penalties" + (f" (lambda >= {penalties[inside].min():.3g})" if inside.any() else "")
        + f"; max |beta| per lambda in the table; at lambda = 0 {zero.max_beta[0]:.4g}")
    log()
    log.rule("4. Comparison (slide text): linear logistic regression with the species", "-")
    comparison = species_comparison(X, labels, species, folds, cfg)
    log(f"  bill length, body mass and the species (2 dummies), no basis, lambda = 0, same folds: CV error rate "
        f"{comparison['cv_err']:.4f} (SE {comparison['cv_err_se']:.4f}), CV CE {comparison['cv_ce']:.4f} (SE "
        f"{comparison['cv_ce_se']:.4f}); converged {'yes' if comparison['converged'] else 'NO'}")
    log(f"  against the degree-10 basis at lambda_hat (species NOT an input): CV error rate "
        f"{scores.cv_err[scores.best]:.4f}, CV CE {scores.cv_ce[scores.best]:.4f}")
    log()
    log.rule("5. Figures", "-")
    log(f"  {len(SAVED)} PDF(s)" + (" (minimal)" if cfg.minimal else "") + ":")
    for stem in SAVED:
        log(f"    {stem}{'_minimal' if cfg.minimal else ''}.pdf")
    log("  overlay check (one axes rectangle and the same limits per family):")
    log("\n".join(OVERLAY.lines(show=("map",))))
    log("  clipping warnings: " + ("; ".join(WARNINGS) if WARNINGS else "none"))
    log()
    log.rule("6. To look at", "-")
    log("\n".join(f"  - {note}" for note in notes) if notes else "  nothing flagged")

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / f"{STEM}.txt")
    table = pd.DataFrame(dict(penalty=np.concatenate([[0.0], penalties]),
                              train_ce=np.concatenate([zero.train_ce, scores.train_ce]),
                              train_err=np.concatenate([zero.train_err, scores.train_err]),
                              cv_ce=np.concatenate([zero.cv_ce, scores.cv_ce]),
                              cv_ce_se=np.concatenate([zero.cv_ce_se, scores.cv_ce_se]),
                              cv_err=np.concatenate([zero.cv_err, scores.cv_err]),
                              cv_err_se=np.concatenate([zero.cv_err_se, scores.cv_err_se]),
                              max_abs_beta=np.concatenate([zero.max_beta, scores.max_beta]),
                              converged=np.concatenate([zero.converged, scores.converged])))
    table["cv_minimum"] = np.concatenate([[False], np.arange(len(penalties)) == scores.best])
    table["one_se_choice"] = np.concatenate([[False], np.arange(len(penalties)) == scores.one_se])
    # 6 significant digits: the last digits depend on the BLAS/LAPACK under numpy.
    table.to_csv(cfg.out_dir / f"{STEM}.csv", index=False, float_format="%.6g")
    print(f"Saved table to {cfg.out_dir / (STEM + '.csv')}")
    if not OVERLAY.ok():
        sys.exit("overlay check failed: see the report")
    plt.show()


if __name__ == "__main__":
    main()
