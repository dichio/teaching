"""
Lecture 9, slide 10 ("Feature Maps & Basis Functions, Example: Logistic
Regression"), the classification illustration of the feature map: a toy
two-class problem in the input space (x_1, x_2) and the same points in the
feature space (phi_1, phi_2) of two Gaussian basis functions, after Bishop &
Bishop, Deep Learning (2024), Fig. 5.15 (PRML, Fig. 4.12). The regression
illustration (slide 9) is the L8 runner showcase (phi(x) = log x).

Slide figure (the default FIGURE_SET makes exactly this one; results/, PDF):
    L9_feature_map-feature-boundary         L9 slide 10, right panel: the
                                            feature space, the points at
                                            (phi_1(x_i), phi_2(x_i)) and the
                                            boundary eta = 0 (marigold), a
                                            straight line; full version (the
                                            axis labels are in the figure)
The figure on the slide has the same canvas (7.3 x 7.1 cm), points and
boundary, but its plot area sits about 1 mm differently (noted in
figures_manifest.csv). The left panel of slide 10,
L9_feature_map-input-basis-linear (the input space with the basis circles
and a straight linear boundary), is a fixed file, materials/assets/L9/; no
script makes it.

Other figures (commented out in FIGURE_SET, "Not on the slides"):
every figure is built in layers on the same canvas and axes, so the PDFs of
a panel overlay exactly; the name lists the layers (in the order basis,
boundary, examples), with _minimal for minimal = True (no axis labels or
text, only the tick marks and their numbers, same canvas):
    L9_feature_map-input                    input space: the points of the
                                            two classes only
    L9_feature_map-input-basis              + layer basis: the two centres
                                            mu_j (grey crosses), the contour
                                            phi_j = contour_level of each
                                            basis function (grey circles)
                                            and their labels phi_1, phi_2
                                            (full version only)
    L9_feature_map-input-boundary           input space: the points and the
                                            boundary eta = 0 alone (marigold,
                                            solid), a closed curve
    L9_feature_map-input-basis-examples     + layer examples: the three
                                            input points A, B, C as hollow
                                            black markers (letters in the
                                            full version only)
    L9_feature_map-input-boundary-examples  the same three points on the
                                            input boundary figure
    L9_feature_map-feature-boundary-examples  the same three points at their
                                            feature coordinates
    and the circles and the boundary together, input-basis-boundary, with
    or without examples.

Data (synthetic, no dataset): n_points inputs uniform on the square
[-1, 1]^2; the label of each is drawn from a logistic model on the same
two basis functions, P(Y = 1 | x) = sigma(kappa * (phi_1(x) + phi_2(x) -
threshold)), so class 1 sits near the centres and class 0 around them,
with a few points on the wrong side (the classes overlap a little, so the
maximum-likelihood fit exists). One generator, default_rng([random_seed,
9, 3]): the inputs first, then the uniforms of the labels; the report
checks that this stream is not one of the other Lecture 9 streams.

Method: the basis phi_j(x) = exp(-||x - mu_j||^2 / (2 s^2)), j = 1, 2
(common/basis.py gaussian_basis, no constant column), and logistic
regression of y on (phi_1, phi_2) with an intercept and no penalty
(common/basis.py penalised_logistic_fit, lambda = 0). The fitted log-odds
eta(x) = beta_0 + beta_1 phi_1(x) + beta_2 phi_2(x) is linear in phi, so
its zero set is a straight line in the feature space and the closed curve
{x : eta(x) = 0} in the input space. The three examples are computed, not
typed: A = mu_1, B = the midpoint of the two centres, C = the corner
(1, -1) of the input square, with their (phi_1, phi_2) and eta in the
report. The report also gives the coefficients, the convergence, the
training error, the radius s sqrt(2 ln 2) of the contour phi_j = 1/2 and
how far the image of the input square stays from the point (1, 1).

Layout: a square plot area of plot_cm x plot_cm (default 5 cm) on a canvas
with fixed margins in cm (MARGINS_CM), the same for every figure and for
the minimal versions, so that every variant overlays exactly (OverlayCheck,
one family per panel). Input axes [-1.05, 1.05] (ticks -1, 0, 1), feature
axes [-0.05, 1.05] (ticks 0, 0.5, 1).
Colours: the classes in PALETTE teal (class 1) and purple (class 0), points
with a white edge (not the sex colours of the penguins L9 figures); basis
contours, centres and labels in SCAFFOLD_KWARGS grey (scaffolding, as in the
L9 basis figures); the boundary in marigold, ROLE_COLORS["baseline"] (the
linear fits, L6 and L8), never black; the examples hollow black diamonds.
No title, no legend (the slide carries them).

Output (results/): the PDFs (byte-stable, gitignored) and the report
L9_feature_map.txt (one for the whole script).

Notation (docs/notations.md): x = (x_1, x_2) the input (bold on the
figure), phi_j the basis functions, mu_j their centres, s their width,
beta the coefficients, eta the log-odds; Bishop writes w for beta and t for
the label.

Run: python materials/slide_graphics/scripts/L9_feature_map.py (from any
working directory; MPLBACKEND=Agg to skip the plot window).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, fields, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import expit

# Make materials/ importable (for common/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.basis import gaussian_basis, penalised_logistic_fit  # noqa: E402
from common.fitting import seed_state  # noqa: E402
from common.data_io import Report  # noqa: E402
from common.plot_style import (  # noqa: E402
    BOUNDARY_LW, PALETTE, ROLE_COLORS, SCAFFOLD_KWARGS, OverlayCheck, apply_style, new_figure_margins_cm, save_pdf,
)

STEM = "L9_feature_map"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"

# Margins (cm) around the square plot area: room for the tick numbers and
# one axis label on the left and at the bottom. The minimal versions keep
# them (same canvas), so they overlay the full figures.
MARGINS_CM = {"left": 2.0, "right": 0.3, "bottom": 1.8, "top": 0.3}

LAYER_ORDER = ("basis", "boundary", "examples")      # the order of the layers in the stem
CLASS_COLORS = {1: PALETTE["teal"], 0: PALETTE["purple"]}
LINEAR_BOUNDARY_COLOR = ROLE_COLORS["baseline"]      # marigold, as the linear fits of L6 and L8 (not plot_style.BOUNDARY_COLOR, black)
SCAFFOLD_GREY = SCAFFOLD_KWARGS["color"]
EXAMPLE_KWARGS = dict(marker="D", s=46, facecolor="none", edgecolor="black", linewidth=1.3, zorder=7)
# Letter next to each example: offset in points and alignment, per panel, chosen to stay inside the axes.
LETTER_PLACE = {
    "input": {"A": (-7, 6, "right", "bottom"), "B": (6, -5, "left", "top"), "C": (-6, 6, "right", "bottom")},
    "feature": {"A": (-6, 7, "right", "bottom"), "B": (7, -3, "left", "top"), "C": (7, 6, "left", "bottom")},
}


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    panel: str = "input"                       # "input" (x_1, x_2) or "feature" (phi_1, phi_2)
    layers: tuple = ()                         # any of basis (input only), boundary, examples
    centres: tuple = ((-0.45, -0.15), (0.30, 0.35))  # mu_1, mu_2 in the input square
    width: float = 0.35                        # s, the same for both basis functions
    n_points: int = 120                        # n
    kappa: float = 12.0                        # steepness of the label model (larger: less overlap)
    threshold: float = 0.45                    # class 1 where phi_1 + phi_2 > threshold (on average)
    contour_level: float = 0.5                 # the drawn contour of each basis function, phi_j = level
    corner: tuple = (1.0, -1.0)                # example C: a corner of the input square, far from both centres
    plot_cm: float = 5.0                       # side of the square plot area, cm
    point_size: float = 22.0                   # marker area (pt^2)
    random_seed: int = 19112026                # the lecture date, as every L9 script
    minimal: bool = False                      # True: no text; <stem>_minimal.pdf, same canvas
    keep_tick_labels: bool = True              # minimal keeps the tick numbers
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# The fields that define the data and the fit: one data set and one fit per run, so a figure may not change them.
MODEL_FIELDS = ("centres", "width", "n_points", "kappa", "threshold", "random_seed", "corner", "contour_level")

# One figure per entry, each overriding CONFIG. Default: exactly the slide figure.
FIGURE_SET = [
    dict(panel="feature", layers=("boundary",)),                       # L9 slide 10, right panel (full version)
    # Not on the slides (each also with minimal=True: <stem>_minimal.pdf):
    # dict(panel="input", layers=()),
    # dict(panel="input", layers=("basis",)),
    # dict(panel="input", layers=("boundary",)),
    # dict(panel="feature", layers=("boundary",), minimal=True),
    # dict(panel="input", layers=("basis", "examples")),
    # dict(panel="input", layers=("boundary", "examples")),
    # dict(panel="feature", layers=("boundary", "examples")),
    # dict(panel="input", layers=("basis", "boundary")),                 # circles and boundary together
    # dict(panel="input", layers=("basis", "boundary", "examples")),
]


def build_stem(cfg: Config) -> str:
    """Output name: the panel then the layers in LAYER_ORDER (save_pdf adds _minimal)."""
    unknown = set(cfg.layers) - set(LAYER_ORDER)
    if unknown or cfg.panel not in ("input", "feature"):
        raise ValueError(f"panel {cfg.panel!r} / layers {cfg.layers}: panel is 'input' or 'feature', layers "
                         f"are among {LAYER_ORDER}.")
    if cfg.panel == "feature" and "basis" in cfg.layers:
        raise ValueError("the layer 'basis' (centres, contours) exists in the input panel only.")
    return f"{STEM}-{cfg.panel}" + "".join(f"-{layer}" for layer in LAYER_ORDER if layer in cfg.layers)


# ----------------------------------------------------------------------
# Data, fit, examples
# ----------------------------------------------------------------------
def draw_data(cfg: Config) -> tuple:
    """(x, y): n inputs uniform on [-1, 1]^2 and their 0 / 1 labels, one generator [seed, 9, 3]."""
    rng = np.random.default_rng([cfg.random_seed, 9, 3])
    x = rng.uniform(-1.0, 1.0, size=(cfg.n_points, 2))
    phi = gaussian_basis(x, np.array(cfg.centres), cfg.width)
    p_one = expit(cfg.kappa * (phi.sum(axis=1) - cfg.threshold))
    y = (rng.uniform(size=cfg.n_points) < p_one).astype(int)
    return x, y


def fit(x: np.ndarray, y: np.ndarray, cfg: Config):
    """Logistic regression of y on (phi_1, phi_2), intercept, no penalty."""
    phi = gaussian_basis(x, np.array(cfg.centres), cfg.width)
    return penalised_logistic_fit(phi, y, penalty=0.0)


def example_inputs(cfg: Config) -> dict:
    """The three examples of the layer 'examples', in the input space: A = mu_1, B = midpoint of the centres, C = corner."""
    centres = np.array(cfg.centres, dtype=float)
    return {"A": centres[0], "B": centres.mean(axis=0), "C": np.array(cfg.corner, dtype=float)}


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def draw_points(ax, coords: np.ndarray, y: np.ndarray, cfg: Config) -> None:
    """The points of both classes (class 0 first, so class 1 is on top)."""
    for label in (0, 1):
        sel = y == label
        ax.scatter(coords[sel, 0], coords[sel, 1], s=cfg.point_size, color=CLASS_COLORS[label],
                   edgecolor="white", linewidth=0.6, zorder=4)


def input_grid(n: int = 801) -> tuple:
    """(g1, g2, flat): a fine grid over the input square, for the contours."""
    grid = np.linspace(-1.0, 1.0, n)
    g1, g2 = np.meshgrid(grid, grid)
    return g1, g2, np.column_stack([g1.ravel(), g2.ravel()])


def draw_basis(ax, cfg: Config) -> None:
    """Layer basis (input panel): centres as crosses, the contour phi_j = level of each, and the labels phi_j."""
    centres = np.array(cfg.centres)
    g1, g2, flat = input_grid()
    phi_grid = gaussian_basis(flat, centres, cfg.width)
    for j in range(centres.shape[0]):
        ax.contour(g1, g2, phi_grid[:, j].reshape(g1.shape), levels=[cfg.contour_level],
                   colors=SCAFFOLD_GREY, linewidths=SCAFFOLD_KWARGS["lw"], zorder=2)
        # label above the circle (lower-left one: phi_1, upper-right one: phi_2); removed in the minimal version
        ax.text(centres[j, 0], centres[j, 1] + contour_radius(cfg) + 0.04, rf"$\phi_{j + 1}$", color=SCAFFOLD_GREY,
                ha="center", va="bottom", zorder=6)
    ax.scatter(centres[:, 0], centres[:, 1], marker="x", s=60, color=SCAFFOLD_GREY, linewidth=1.6, zorder=3)


def draw_boundary(ax, model, cfg: Config) -> None:
    """Layer boundary: eta = 0, a closed curve in the input panel, a straight line in the feature panel."""
    if cfg.panel == "input":
        g1, g2, flat = input_grid()
        eta = model.log_odds(gaussian_basis(flat, np.array(cfg.centres), cfg.width)).reshape(g1.shape)
        ax.contour(g1, g2, eta, levels=[0.0], colors=LINEAR_BOUNDARY_COLOR, linewidths=BOUNDARY_LW, zorder=5)
    else:
        b0, (b1, b2) = model.intercept, model.coefficients
        t = np.linspace(-0.2, 1.2, 2)              # longer than the axes: clipped by them
        if abs(b2) > abs(b1):
            ax.plot(t, -(b0 + b1 * t) / b2, color=LINEAR_BOUNDARY_COLOR, lw=BOUNDARY_LW, zorder=5)
        else:
            ax.plot(-(b0 + b2 * t) / b1, t, color=LINEAR_BOUNDARY_COLOR, lw=BOUNDARY_LW, zorder=5)


def draw_examples(ax, cfg: Config) -> None:
    """Layer examples: A, B, C as hollow black diamonds, at their input or feature coordinates, with letters."""
    for name, point in example_inputs(cfg).items():
        coords = point if cfg.panel == "input" else gaussian_basis(point[None, :], np.array(cfg.centres), cfg.width)[0]
        ax.scatter([coords[0]], [coords[1]], **EXAMPLE_KWARGS)
        dx, dy, ha, va = LETTER_PLACE[cfg.panel][name]
        ax.annotate(name, xy=coords, xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                    fontweight="bold", color="black", zorder=8)          # text: removed in the minimal version


def make_figure(x: np.ndarray, y: np.ndarray, model, cfg: Config):
    fig, ax = new_figure_margins_cm(cfg.plot_cm + MARGINS_CM["left"] + MARGINS_CM["right"],
                                    cfg.plot_cm + MARGINS_CM["bottom"] + MARGINS_CM["top"], MARGINS_CM)
    if "basis" in cfg.layers:
        draw_basis(ax, cfg)
    if "boundary" in cfg.layers:
        draw_boundary(ax, model, cfg)
    if cfg.panel == "input":
        draw_points(ax, x, y, cfg)
        ax.set_xlim(-1.05, 1.05)                # a little room: the points near the edges stay whole
        ax.set_ylim(-1.05, 1.05)
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
    else:
        draw_points(ax, gaussian_basis(x, np.array(cfg.centres), cfg.width), y, cfg)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticklabels(["0", "0.5", "1"])
        ax.set_xlabel(r"$\phi_1(\mathbf{x})$")
        ax.set_ylabel(r"$\phi_2(\mathbf{x})$")
    if "examples" in cfg.layers:
        draw_examples(ax, cfg)
    ax.set_aspect("equal")
    return fig


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def contour_radius(cfg: Config) -> float:
    """Radius of the contour phi_j = level: exp(-r^2 / 2 s^2) = level, r = s sqrt(2 ln(1 / level))."""
    return cfg.width * np.sqrt(2.0 * np.log(1.0 / cfg.contour_level))


def stream_lines(cfg: Config) -> list:
    """This script's stream against the other Lecture 9 streams (age data and folds, sex folds, the basis checks)."""
    s = cfg.random_seed
    others = {"runner_age.csv": [s, 9], "folds of the age data": [s, 9, 1], "folds of the sex data": [s, 9, 2],
              **{f"L9_check_basis check {c}": [s, 9, 2, c] for c in range(1, 12)}}
    ours = seed_state([s, 9, 3])
    hits = [name for name, seed in others.items() if seed_state(seed) == ours]
    return [f"  random stream [{s}, 9, 3] against the other Lecture 9 streams ([{s}, 9] age data, [{s}, 9, 1] its "
            f"folds, [{s}, 9, 2] the sex folds, [{s}, 9, 2, 1..11] the basis checks): "
            + ("PASS (no coincidence)" if not hits else "FAIL: the same generator as " + ", ".join(hits))]


def boundary_components(model, cfg: Config) -> list:
    """The pieces of {x : eta(x) = 0} in the input square: (n_points, closed?, x1 range, x2 range) of each."""
    g1, g2, flat = input_grid()
    eta = model.log_odds(gaussian_basis(flat, np.array(cfg.centres), cfg.width)).reshape(g1.shape)
    fig, ax = plt.subplots()
    pieces = ax.contour(g1, g2, eta, levels=[0.0]).allsegs[0]
    plt.close(fig)
    return [(len(p), bool(np.allclose(p[0], p[-1])), (p[:, 0].min(), p[:, 0].max()), (p[:, 1].min(), p[:, 1].max()))
            for p in pieces]


def image_lines(cfg: Config) -> list:
    """How far the image of the input square under (phi_1, phi_2) stays from the point (1, 1)."""
    _, _, flat = input_grid()
    phi = gaussian_basis(flat, np.array(cfg.centres), cfg.width)
    distance = np.hypot(1.0 - phi[:, 0], 1.0 - phi[:, 1])
    nearest = int(np.argmin(distance))
    return [f"  image of the input square (801 x 801 grid): phi_1 from {phi[:, 0].min():.4f} to {phi[:, 0].max():.4f}, "
            f"phi_2 from {phi[:, 1].min():.4f} to {phi[:, 1].max():.4f}; it does not reach (1, 1): nearest image "
            f"point ({phi[nearest, 0]:.3f}, {phi[nearest, 1]:.3f}) at distance {distance[nearest]:.3f} (from the "
            f"input ({flat[nearest, 0]:.3f}, {flat[nearest, 1]:.3f})), largest phi_1 + phi_2 = "
            f"{phi.sum(axis=1).max():.3f}; (1, 1) would need x = mu_1 and x = mu_2 at once"]


def example_lines(model, cfg: Config) -> list:
    """The table of the three examples: input point, (phi_1, phi_2), eta and the side of the boundary."""
    lines = ["  example  input x_1  input x_2    phi_1    phi_2      eta  side of the boundary"]
    for name, point in example_inputs(cfg).items():
        phi = gaussian_basis(point[None, :], np.array(cfg.centres), cfg.width)
        eta = float(model.log_odds(phi)[0])
        lines.append(f"  {name:>7}  {point[0]:9.3f}  {point[1]:9.3f}  {phi[0, 0]:7.4f}  {phi[0, 1]:7.4f}  {eta:7.3f}  "
                     f"{'class 1 (eta > 0)' if eta > 0 else 'class 0 (eta < 0)'}")
    lines.append("  A = mu_1, B = the midpoint of the two centres, C = the corner of the input square "
                 f"{tuple(cfg.corner)}")
    return lines


def format_report(x, y, model, cfg: Config, saved: list, overlay: OverlayCheck, warnings: list) -> list:
    phi = gaussian_basis(x, np.array(cfg.centres), cfg.width)
    train_error = np.mean((model.predict_proba(phi) > 0.5).astype(int) != y)
    radius = contour_radius(cfg)
    centres = np.array(cfg.centres)
    inside = bool(np.all(np.abs(centres) + radius < 1.0))
    pieces = boundary_components(model, cfg)
    lines = [
        "=" * 70,
        "L9_feature_map: the feature map, a toy classification (Lecture 9, slide 10)",
        "=" * 70,
        f"  data           : n = {cfg.n_points} inputs uniform on [-1, 1]^2; class 1: {int(y.sum())}, class 0: "
        f"{int((1 - y).sum())}",
        f"  label model    : P(Y = 1 | x) = sigma({cfg.kappa:g} (phi_1 + phi_2 - {cfg.threshold:g}))",
        f"  random_seed    : {cfg.random_seed}; one generator default_rng([{cfg.random_seed}, 9, 3]): the inputs, then "
        f"the uniforms of the labels",
        *stream_lines(cfg),
        f"  basis          : phi_j(x) = exp(-||x - mu_j||^2 / (2 s^2)), mu_1 = {cfg.centres[0]}, mu_2 = "
        f"{cfg.centres[1]}, s = {cfg.width:g}",
        f"  contour        : phi_j = {cfg.contour_level:g} is the circle of radius s sqrt(2 ln(1 / {cfg.contour_level:g})) "
        f"= {radius:.4f} around mu_j (s sqrt(2 ln 2) = {cfg.width * np.sqrt(2 * np.log(2)):.4f}); both circles "
        f"{'lie inside' if inside else 'do NOT lie inside'} the input square",
        f"  fit            : logistic regression on (phi_1, phi_2), intercept, lambda = 0: beta_0 = "
        f"{model.intercept:.4f}, beta_1 = {model.coefficients[0]:.4f}, beta_2 = {model.coefficients[1]:.4f}; "
        f"converged: {'yes' if model.converged else 'NO'}",
        f"  training error : {train_error:.4f}",
        f"  boundary       : {len(pieces)} piece(s) of {{x : eta(x) = 0}} in the input square, "
        + "; ".join(f"{'closed' if closed else 'OPEN'} curve of {n} points, x_1 in [{a[0]:.2f}, {a[1]:.2f}], "
                    f"x_2 in [{b[0]:.2f}, {b[1]:.2f}]" for n, closed, a, b in pieces)
        + "; in the feature space it is the straight line beta_0 + beta_1 phi_1 + beta_2 phi_2 = 0",
        *image_lines(cfg),
        "",
        "-" * 70,
        "Examples (layer examples): where the map sends three input points",
        "-" * 70,
        *example_lines(model, cfg),
        "",
        "-" * 70,
        "Figures",
        "-" * 70,
        f"  {len(saved)} PDF(s), plot area {cfg.plot_cm:g} x {cfg.plot_cm:g} cm, margins "
        f"{MARGINS_CM}:",
        *[f"    {name}.pdf" for name in saved],
        "  overlay check (one axes rectangle and the same limits per panel):",
        *overlay.lines(show=("input", "feature")),
        "  clipping warnings: " + ("; ".join(warnings) if warnings else "none"),
    ]
    return lines


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    x, y = draw_data(cfg)
    model = fit(x, y, cfg)
    overlay = OverlayCheck()
    saved, warnings = [], []
    for overrides in figure_set:
        c = replace(cfg, **overrides)
        changed = [f.name for f in fields(Config) if f.name in MODEL_FIELDS and getattr(c, f.name) != getattr(cfg, f.name)]
        if changed:
            raise ValueError(f"a figure may not change the data or the model ({changed}): set it in Config.")
        stem = build_stem(c)
        fig = make_figure(x, y, model, c)
        overlay.record(c.panel, stem + ("_minimal" if c.minimal else ""), fig)
        warnings += save_pdf(fig, c.out_dir, stem, minimal=c.minimal, keep_tick_labels=c.keep_tick_labels)
        saved.append(stem + ("_minimal" if c.minimal else ""))
    log = Report()
    log("\n".join(format_report(x, y, model, cfg, saved, overlay, warnings)))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / f"{STEM}.txt")
    if not overlay.ok():
        sys.exit("overlay check failed: see the report")
    plt.show()


if __name__ == "__main__":
    main()
