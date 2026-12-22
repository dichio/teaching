"""
Lecture 10, slides 16-34, and Lecture 11, slides 5-7 and 9-13 (PCA in two
dimensions): the
textbook 2D case on the penguins, the three species pooled (species is NOT
used: PCA is unsupervised).

Slide figures (the default FIGURE_SET makes exactly these, in results/,
with a report each; all minimal = True, <stem>_minimal.pdf, except pve).
Geometry "bill_flipper" (bill length and flipper length, both in mm,
centred, NOT standardised, equal axes in mm):
    L10_penguin_pca_points                    L10 slides 16-19: the scatter
    L10_penguin_pca_axes                      L10 slides 20-26, 30-31, L11
                                              slides 5, 9, 10, 13: the points and the
                                              mean (black dot); see "Arrows"
    L10_penguin_pca_scores                    L10 slides 30, 32-34, L11
                                              slides 6-7: the
                                              scores (z_1, z_2), the same
                                              cloud rotated (same canvas and
                                              half-span)
    L10_penguin_pca_pve                       L10 slides 33-34, L11 slide 7:
                                              PVE bars of
                                              the two components, full
                                              version (with its text)
    L10_penguin_pca_three_lines               L11 slide 11: the lines at the
                                              angles A, B, C (PC1 + 0, 45, 90
                                              degrees) with the orthogonal
                                              segments
    L10_penguin_pca_variance_vs_angle_marked  L11 slide 11: variance of the
                                              projections (marigold) and mean
                                              squared distance to the line
                                              (red #8C2F3A) against the angle
                                              of the line, A, B, C marked
Flipper length and body mass:
    L10_penguin_pca_raw_vs_standardised       L11 slide 12 (placed twice, one
                                              panel each): PCA on the raw
                                              features (equal axes: a thin
                                              strip) and on the standardised
                                              data, PC1 in each
Arrows: the principal-component arrows (draw_arrow(), annotations) are text
for strip_text(), so the minimal versions have none: axes_minimal is the
points and the mean only, and raw_vs_standardised_minimal has no PC1 arrow.
Every arrow and label on these slides (e_1, e_2, v_1, v_2, z_i, x_hat_i, the
PC1 line, the A/B/C boxes, "PC_1 (mm)") is drawn on the slides over these
figures.

Not on the slides (commented out in FIGURE_SET): the full
(non-minimal) versions of the figures above and pve_minimal;
L10_penguin_pca_frame_nopoint and L10_penguin_pca_frame (an ARBITRARY
orthonormal frame v_1, v_2 at frame_angle_deg through the mean, dashed
lines and arrows of frame_arrow_mm, and with frame one highlighted penguin
x_i, its centred vector and the perpendiculars to the two frame lines with
z_i1, z_i2: the change of basis, drawn on the slides instead);
L10_penguin_pca_projection (+ the PC1 line, orthogonal segments from
n_projection_points penguins, their projections; arrows labelled v_1, v_2,
as in axes); L10_penguin_pca_variance_vs_angle (without
the marks, "PC1" above its angle); geometry "flipper_mass_std" (flipper
length and body mass, standardised; stems
L10_penguin_pca_flipper-mass-std_<figure>); the points coloured by species.
points, axes and projection are layers of one build (same canvas, same
axes); frame_nopoint and frame are two further layers on points. The full
axes figure labels its arrows v_1, v_2; the full scores figure has the
axes "z_1 (PC1, mm)", "z_2 (PC2, mm)", coloured like the arrows of axes;
neither label is on the slides (the slides have their own text).

Data: the cleaned snapshot (penguins/src/data.py load_penguins(): rows with
a missing body measurement dropped, n = 342), the three species pooled.
The script stops with an error if |r| < min_abs_correlation (0.6) for the
geometry's features.

Method: common/pca.py fit_pca (SVD of the centred matrix; eigenvalues =
squared singular values / n: the empirical covariance S = (1/n) X^T X of
the course, ISL and ESL, common/pca.py DEFAULT_DDOF = 0; with
1/(n - 1) every eigenvalue and variance would be larger by the factor
n/(n - 1) = 1.0029, directions, scores and PVE the same);
geometry "bill_flipper" centred only (same unit, mm, so no standardisation
is needed), "flipper_mass_std" standardised (standard deviations with the
same divisor n, so S is the correlation matrix). Sign convention: the
largest-magnitude loading of each v_k positive. Variance against angle:
for the line through the mean with direction u = (cos alpha, sin alpha),
alpha in [0, pi) measured from the x_1 axis, the variance of the
projections u^T S u and the mean squared orthogonal distance, both with the
divisor n (as S), so that they sum exactly to the total variance trace(S)
(ISL 12.2.2: maximal variance = minimal reconstruction error). The check
penguins/checks/L10_check_pca.py tests common/pca.py on these data.
Frame: v_1 = (cos a, sin a), v_2 = (-sin a, cos a) with a = frame_angle_deg
(a rotation of the standard basis, so orthonormal by construction), through
the mean xbar; for the highlighted penguin the scores
z_ik = v_k^T (x_i - xbar), the feet xbar + z_ik v_k, and the reconstruction
xbar + z_i1 v_1 + z_i2 v_2 = x_i (checked in the report, with the angle
between the frame and PC1).
raw_vs_standardised: PCA of flipper length (mm) and body mass (g) on the raw
units (PC1 is then almost exactly the body-mass axis: grams are numerically
much larger than millimetres) and standardised (with p = 2 standardised
features the PCs are always at +-45 degrees; only lambda = 1 +- r changes).

Layout: the scatter figures and the scores share one canvas: a square plot
area of plot_side_cm at fixed margins, equal axes, the mean +- the
geometry's half-span on both axes (scores: 0 +- the half-span). The other
figures have their own fixed canvases. minimal = True writes
<stem>_minimal.pdf without any text, same canvas.

Output: results/<stem>.pdf and <stem>.txt (data, correlation, the PCA of
the figure's features, check against sklearn, the projected subset; for the
frame figures the frame checks and the highlighted penguin; for axes the
covariance printout: S_X, its check against np.cov, r, the eigenpairs,
S_Z = V^T S_X V and (1/n) Z^T Z, the trace; for scores the checks of the
plotted scores: aspect, signs against the arrows of axes, their
covariance, and the worked example of slide 32). Identities that hold up
to round-off are printed as a tolerance and PASS / FAIL, not as the
round-off itself (which depends on the BLAS/LAPACK under numpy; also in the check against
scikit-learn: compare_with_sklearn(..., verdict_only=True)).

Randomness: only the subset of n_projection_points penguins drawn with
segments (np.random.default_rng(random_seed), without replacement).

Notation (docs/notations.md, the Lecture 10 slides): X the n x p data matrix
(p = 2), x_i a penguin, S_X = (1/n) X^T X (X centred) the empirical
covariance matrix, v_k the k-th principal component direction (eigenvector
of S_X; the arrows), lambda_k its eigenvalue, the variance of the k-th
principal component, the new variable z_k = X v_k (scores z_ik; Z = X V),
PVE_k = lambda_k / sum_j lambda_j.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MultipleLocator

# Make materials/ importable (for common/ and penguins/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.pca import DEFAULT_DDOF, compare_with_sklearn, fit_pca, pve_table  # noqa: E402
from common.plot_style import (  # noqa: E402
    PALETTE, PC_COLORS, PC_ERROR_COLOR, PC_KEPT_COLOR, PC_POINT_COLOR, REFERENCE_LINE_KWARGS, SPECIES_COLORS, apply_style, hide_top_right_spines,
    new_figure_cm, new_figure_margins_cm, save_pdf,
)
from penguins.src.data import RESULTS_DIR, SPECIES, load_penguins  # noqa: E402
from penguins.src.plotting import FEATURE_NAMES  # noqa: E402

# The geometries of the scatter, scores, variance and PVE figures: features, standardised or not, the half-span
# of the square axes (in the plotted unit) and the tick step.
GEOMETRIES = {
    "bill_flipper": dict(features=("bill_length_mm", "flipper_length_mm"), standardise=False, half_span=35.0,
                         tick_step=20.0, stem=""),
    "flipper_mass_std": dict(features=("flipper_length_mm", "body_mass_g"), standardise=True, half_span=3.4,
                             tick_step=2.0, stem="flipper-mass-std_"),
}
RAW_VS_STD_FEATURES = ("flipper_length_mm", "body_mass_g")


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    geometry: str = "bill_flipper"       # key of GEOMETRIES (scatter, scores, variance, three lines, PVE)
    min_abs_correlation: float = 0.6     # stop (error) below this |r|
    n_projection_points: int = 40        # penguins drawn with their orthogonal segment
    random_seed: int = 30112026          # drives the subset above only
    colour_by_species: bool = False      # True: points coloured by species (species is never used by the PCA)
    marked_offsets_deg: tuple = (0.0, 45.0, 90.0)   # angles A, B, C, relative to PC1
    frame_angle_deg: float = 30.0        # frame figures: angle of v_1 from the x_1 axis (an arbitrary frame)
    frame_arrow_mm: float = 20.0         # frame figures: length of the v_1, v_2 arrows (plot units)
    frame_point: object = (55.0, 222.0)  # frame: the highlighted penguin, a row index (int) or the
                                         # penguin closest to this point (plot units)
    plot_side_cm: float = 8.0            # square plot area of the scatter figures
    margins_cm: dict = field(default_factory=lambda: {"left": 2.0, "right": 0.4, "bottom": 1.7, "top": 0.4})
    minimal: bool = True                 # True: no text at all (no PC arrows either); <stem>_minimal.pdf
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry, each overriding CONFIG ("figure" is not a Config field). Default: exactly the slide figures.
FIGURE_SET = [
    dict(figure="points"),                               # L10 slides 16-19
    dict(figure="axes"),                                 # L10 slides 20-26, 30-31; L11 slides 5, 9, 10, 13
    dict(figure="scores"),                               # L10 slides 30, 32-34; L11 slides 6-7
    dict(figure="pve", minimal=False),                   # L10 slides 33-34; L11 slide 7 (full version)
    dict(figure="three_lines"),                          # L11 slide 11
    dict(figure="variance_vs_angle_marked"),             # L11 slide 11
    dict(figure="raw_vs_standardised"),                  # L11 slide 12
    # Not on the slides:
    # dict(figure="frame_nopoint"),                      # the change of basis (drawn on the slides instead)
    # dict(figure="frame"),
    # dict(figure="projection"),
    # dict(figure="variance_vs_angle"),
    # dict(figure="pve"),                                # pve_minimal
    # *[dict(figure=f, minimal=False) for f in ("points", "axes", "scores", "three_lines",
    #                                           "variance_vs_angle_marked", "raw_vs_standardised")],
    # Flipper length and body mass, standardised, and species colours:
    # *[dict(figure=f, geometry="flipper_mass_std") for f in ("points", "axes", "projection", "scores",
    #                                                        "variance_vs_angle", "variance_vs_angle_marked",
    #                                                        "three_lines", "pve")],
    # dict(figure="points", colour_by_species=True),
    # dict(figure="axes", colour_by_species=True),
    # dict(figure="scores", colour_by_species=True),
]

SCATTER_FIGURES = ("points", "axes", "projection")
DIRECTION_LABELS = (r"$\mathbf{v}_1$", r"$\mathbf{v}_2$")   # the principal component directions (arrows)
FRAME_FIGURES = ("frame_nopoint", "frame")
FRAME_COLOR = "#2B2B2B"               # the arbitrary frame: neutral dark grey, not a PC colour
FRAME_POINT_COLOR = PALETTE["orange"]  # the highlighted penguin: marigold #F1A226


def build_stem(figure: str, cfg: Config) -> str:
    prefix = "" if figure == "raw_vs_standardised" else GEOMETRIES[cfg.geometry]["stem"]
    return f"L10_penguin_pca_{prefix}{figure}" + ("_species" if cfg.colour_by_species else "")


# ----------------------------------------------------------------------
# Data and PCA
# ----------------------------------------------------------------------
@dataclass
class Fitted:
    """The data of one pair of features, its PCA and the coordinates drawn (original units, or standardised)."""
    features: tuple
    X: np.ndarray            # n x 2, original units
    species: np.ndarray
    r: float
    pca: object              # common.pca.PCAResult
    P: np.ndarray            # n x 2 drawn coordinates: X (centred PCA) or the standardised values
    centre: np.ndarray       # the mean in the drawn coordinates
    standardised: bool


def fit_features(features, standardise: bool, cfg: Config) -> Fitted:
    df = load_penguins(verbose=False)                      # rows with a missing body measurement already dropped
    X = df[list(features)].to_numpy(dtype=float)
    r = float(np.corrcoef(X.T)[0, 1])
    if abs(r) < cfg.min_abs_correlation:
        raise SystemExit(f"{features}: |r| = {abs(r):.3f} < {cfg.min_abs_correlation}: choose another pair.")
    pca = fit_pca(X, standardise=standardise)
    P = (X - pca.mean) / pca.scale if standardise else X
    centre = np.zeros(2) if standardise else pca.mean
    return Fitted(tuple(features), X, df["species"].to_numpy(), r, pca, P, centre, standardise)


def line_variances(P: np.ndarray, alphas: np.ndarray, ddof: int = DEFAULT_DDOF) -> tuple:
    """
    For lines through the mean of the 2D points P at angles alphas: (variance of the projections, mean squared
    orthogonal distance), both with divisor n - ddof (default n, as the covariance of common/pca.py), so that
    they sum to the total variance and the variance at PC1 is exactly lambda_1.
    """
    Pc = P - P.mean(axis=0)
    u = np.stack([np.cos(alphas), np.sin(alphas)], axis=1)
    along = Pc @ u.T
    total = (Pc ** 2).sum() / (len(Pc) - ddof)
    var_along = (along ** 2).sum(axis=0) / (len(Pc) - ddof)
    return var_along, total - var_along


def direction_angle(v: np.ndarray) -> float:
    """Angle in [0, pi) of the line with direction v."""
    return float(np.mod(np.arctan2(v[1], v[0]), np.pi))


def marked_angles(pca, cfg: Config) -> list:
    alpha_pc1 = direction_angle(pca.loadings[0])
    return [float(np.mod(alpha_pc1 + np.radians(offset), np.pi)) for offset in cfg.marked_offsets_deg]


def projection_subset(n: int, cfg: Config) -> np.ndarray:
    return np.sort(np.random.default_rng(cfg.random_seed).choice(n, size=cfg.n_projection_points, replace=False))


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def pca_axis_label(feature: str, standardised: bool) -> str:
    name, unit = FEATURE_NAMES[feature]
    return f"{name} " + ("(standardised)" if standardised else f"({unit})")


def unit_of(F: Fitted) -> str:
    return "standardised units" if F.standardised else FEATURE_NAMES[F.features[0]][1]


def scatter_canvas(cfg: Config):
    m = cfg.margins_cm
    return new_figure_margins_cm(m["left"] + cfg.plot_side_cm + m["right"],
                                 m["bottom"] + cfg.plot_side_cm + m["top"], m)


def set_square_axes(ax, centre, geometry: dict) -> None:
    h = geometry["half_span"]
    ax.set_xlim(centre[0] - h, centre[0] + h)
    ax.set_ylim(centre[1] - h, centre[1] + h)
    ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MultipleLocator(geometry["tick_step"]))
    ax.yaxis.set_major_locator(MultipleLocator(geometry["tick_step"]))


def draw_points(ax, P: np.ndarray, species, cfg: Config, **kwargs) -> None:
    style = dict(s=16, edgecolor="white", linewidth=0.4, zorder=3)
    style.update(kwargs)
    if cfg.colour_by_species:
        for name in SPECIES:
            mask = species == name
            ax.scatter(P[mask, 0], P[mask, 1], color=SPECIES_COLORS[name], label=name, **style)
        ax.legend(loc="upper left", frameon=False, handletextpad=0.2, borderaxespad=0.2, fontsize=12)
    else:
        ax.scatter(P[:, 0], P[:, 1], color=PC_POINT_COLOR, **style)


def draw_arrow(ax, start, vector, color, label=None, label_offset=0.35) -> None:
    ax.annotate("", xy=start + vector, xytext=start, zorder=6,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=2.4, mutation_scale=16, shrinkA=0, shrinkB=0))
    if label:
        tip = start + vector
        ax.text(*(tip + vector / np.linalg.norm(vector) * label_offset), label, color=color, ha="center",
                va="center", fontsize=14, fontweight="bold", zorder=7)


def draw_orthogonal_segments(ax, P: np.ndarray, centre: np.ndarray, direction: np.ndarray, subset: np.ndarray,
                             color) -> None:
    """Segments from the points of subset to their projections on the line centre + t * direction."""
    t = (P[subset] - centre) @ direction
    feet = centre + np.outer(t, direction)
    for p, f in zip(P[subset], feet):
        ax.plot([p[0], f[0]], [p[1], f[1]], color="#888888", lw=0.8, zorder=2)
    ax.scatter(feet[:, 0], feet[:, 1], s=14, color=color, edgecolor="white", linewidth=0.3, zorder=5)


def draw_line(ax, centre, direction, color, half_span, **kwargs) -> None:
    t = np.array([-3 * half_span, 3 * half_span])
    ax.plot(centre[0] + t * direction[0], centre[1] + t * direction[1], color=color, zorder=4, **kwargs)


def frame_basis(cfg: Config) -> np.ndarray:
    """Rows v_1, v_2 of the arbitrary frame: the standard basis rotated by frame_angle_deg (orthonormal)."""
    a = np.radians(cfg.frame_angle_deg)
    return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def frame_point_index(F: Fitted, cfg: Config) -> int:
    """Row index of the highlighted penguin: cfg.frame_point itself if an int, else the penguin closest to it."""
    if isinstance(cfg.frame_point, (int, np.integer)):
        return int(cfg.frame_point)
    return int(np.argmin(np.linalg.norm(F.P - np.asarray(cfg.frame_point, dtype=float), axis=1)))


def draw_frame(ax, F: Fitted, cfg: Config, with_point: bool) -> None:
    """
    The frame layers: the mean, the two frame lines (dashed, across the canvas) and the arrows v_1, v_2; with
    with_point, the highlighted penguin x_i, the centred vector x_i - xbar (dashed), the perpendiculars from x_i
    to the two lines with a tick at each foot, and the labels z_i1, z_i2 next to the feet.
    """
    half_span = GEOMETRIES[cfg.geometry]["half_span"]
    V = frame_basis(cfg)
    for k in range(2):
        draw_line(ax, F.centre, V[k], FRAME_COLOR, half_span, lw=0.9, ls=(0, (5, 3)))
        # A patch, not draw_arrow()'s annotation: strip_text() removes annotations with their arrows, and the
        # minimal version must keep the arrows (same style as draw_arrow()).
        tip = F.centre + cfg.frame_arrow_mm * V[k]
        ax.add_patch(FancyArrowPatch(F.centre, tip, arrowstyle="-|>", color=FRAME_COLOR, lw=2.4, mutation_scale=16,
                                     shrinkA=0, shrinkB=0, zorder=6))
        ax.text(*(tip + 0.1 * half_span * V[k]), rf"$\mathbf{{v}}_{k + 1}$", color=FRAME_COLOR, ha="center",
                va="center", fontsize=14, zorder=7)
    ax.scatter(*F.centre, s=40, color="black", zorder=8, marker="o", edgecolor="white", linewidth=0.8)
    if not with_point:
        return
    x_i = F.P[frame_point_index(F, cfg)]
    z = V @ (x_i - F.centre)                    # the scores z_i1, z_i2 in this frame
    ax.plot(*zip(F.centre, x_i), color=FRAME_POINT_COLOR, lw=1.6, ls=(0, (4, 2.5)), zorder=5)
    tick = 0.04 * half_span                     # half-length of the tick at each foot
    for k in range(2):
        foot = F.centre + z[k] * V[k]
        other = V[1 - k]                        # the perpendicular dropped onto line k runs along v_(other)
        ax.plot(*zip(x_i, foot), color=FRAME_POINT_COLOR, lw=1.0, zorder=7)   # above the arrows
        ax.plot(*zip(foot - tick * other, foot + tick * other), color=FRAME_POINT_COLOR, lw=1.8, zorder=7,
                solid_capstyle="butt")
        # The label on the side of line k away from x_i, so it does not sit on the perpendicular.
        side = -np.sign(z[1 - k]) if z[1 - k] else -1.0
        ax.text(*(foot + side * 0.09 * half_span * other), rf"$z_{{i{k + 1}}}$", color="black", ha="center",
                va="center", fontsize=14, zorder=8)
    ax.scatter(*x_i, s=46, color=FRAME_POINT_COLOR, edgecolor="black", linewidth=0.8, zorder=9)


def figure_scatter(figure: str, F: Fitted, subset, cfg: Config):
    """points / axes / projection (layers of one build), frame_nopoint / frame (layers on points) and scores:
    same canvas and half-span."""
    geometry = GEOMETRIES[cfg.geometry]
    fig, ax = scatter_canvas(cfg)
    if figure in FRAME_FIGURES:
        draw_points(ax, F.P, F.species, cfg)
        draw_frame(ax, F, cfg, with_point=figure == "frame")
        set_square_axes(ax, F.centre, geometry)
        ax.set_xlabel(pca_axis_label(F.features[0], F.standardised))
        ax.set_ylabel(pca_axis_label(F.features[1], F.standardised))
        return fig
    if figure == "scores":
        draw_points(ax, F.pca.scores, F.species, cfg)
        ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=1)
        ax.axvline(0, color="#BBBBBB", lw=0.8, zorder=1)
        set_square_axes(ax, np.zeros(2), geometry)
        # The principal components are the new variables z_1, z_2: labels coloured like their arrows in axes.
        ax.set_xlabel(f"$z_1$ (PC1, {unit_of(F)})", color=PC_COLORS[0])
        ax.set_ylabel(f"$z_2$ (PC2, {unit_of(F)})", color=PC_COLORS[1])
        return fig
    layer = SCATTER_FIGURES.index(figure)
    draw_points(ax, F.P, F.species, cfg)
    if layer >= 2:
        draw_line(ax, F.centre, F.pca.loadings[0], PC_COLORS[0], geometry["half_span"], lw=1.2, alpha=0.8)
        draw_orthogonal_segments(ax, F.P, F.centre, F.pca.loadings[0], subset, PC_COLORS[0])
    if layer >= 1:
        # The arrows are the principal component DIRECTIONS v_1, v_2 (axes and projection). Annotations: the minimal versions have no arrows.
        for k in range(2):
            draw_arrow(ax, F.centre, 2 * np.sqrt(F.pca.eigenvalues[k]) * F.pca.loadings[k], PC_COLORS[k],
                       DIRECTION_LABELS[k], label_offset=0.1 * geometry["half_span"])
        ax.scatter(*F.centre, s=40, color="black", zorder=8, marker="o", edgecolor="white", linewidth=0.8)
    set_square_axes(ax, F.centre, geometry)
    ax.set_xlabel(pca_axis_label(F.features[0], F.standardised))
    ax.set_ylabel(pca_axis_label(F.features[1], F.standardised))
    return fig


VAR_FIGSIZE_CM = (12.0, 9.6)
VAR_MARGINS_CM = {"left": 2.1, "right": 0.7, "bottom": 1.6, "top": 2.0}   # top: the legend, above the axes


def nice_step(top: float) -> float:
    """A round tick step giving about 2-4 ticks up to top."""
    for step in (0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500):
        if top / step <= 4:
            return step
    return 1000.0


def figure_variance_vs_angle(F: Fitted, cfg: Config, marked: bool):
    fig, ax = new_figure_margins_cm(*VAR_FIGSIZE_CM, VAR_MARGINS_CM)
    alphas = np.linspace(0.0, np.pi, 721)
    var_along, msd = line_variances(F.P, alphas)
    total = var_along[0] + msd[0]
    deg = np.degrees(alphas)
    # Variance kept in marigold, reconstruction error in the course's error red (plot_style).
    ax.plot(deg, var_along, color=PC_KEPT_COLOR, lw=2.2, label="variance of the projections")
    ax.plot(deg, msd, color=PC_ERROR_COLOR, lw=2.2, label="mean squared distance to the line")
    ax.axhline(total, **{**REFERENCE_LINE_KWARGS, "lw": 1.2}, label="sum = total variance")
    alpha_pc1 = np.degrees(direction_angle(F.pca.loadings[0]))
    ax.axvline(alpha_pc1, color="black", lw=1.0, ls=":", zorder=1)
    if not marked:
        ax.text(alpha_pc1, total * 1.06, "PC1", ha="center", va="bottom", fontsize=13)
    else:
        for letter, angle in zip("ABC", marked_angles(F.pca, cfg)):
            v, d = line_variances(F.P, np.array([angle]))
            for value, color in ((v[0], PC_KEPT_COLOR), (d[0], PC_ERROR_COLOR)):
                ax.plot(np.degrees(angle), value, "o", color=color, ms=7, mec="black", mew=0.8, zorder=6)
            text = f"{letter} (PC1)" if np.isclose(np.degrees(angle), alpha_pc1) else letter
            ax.text(np.degrees(angle), total * 1.06, text, ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax.set_xlim(0, 180)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_ylim(0, total * 1.2)
    ax.yaxis.set_major_locator(MultipleLocator(nice_step(total)))
    ax.set_xlabel(r"angle of the line, $\alpha$ (degrees)")
    ax.set_ylabel("variance (" + ("standardised units" if F.standardised else f"{unit_of(F)}$^2$") + ")")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=12, handlelength=1.6,
              borderaxespad=0.1, labelspacing=0.25)
    return fig


THREE_PANEL_SIDE_CM = 5.5
THREE_MARGINS_CM = {"left": 1.2, "right": 0.3, "bottom": 1.0, "top": 1.3, "gap": 0.5}


def figure_three_lines(F: Fitted, subset, cfg: Config):
    geometry = GEOMETRIES[cfg.geometry]
    m, side = THREE_MARGINS_CM, THREE_PANEL_SIDE_CM
    width = m["left"] + 3 * side + 2 * m["gap"] + m["right"]
    height = m["bottom"] + side + m["top"]
    fig = new_figure_cm(width, height)
    for i, (letter, angle) in enumerate(zip("ABC", marked_angles(F.pca, cfg))):
        left = m["left"] + i * (side + m["gap"])
        ax = fig.add_axes((left / width, m["bottom"] / height, side / width, side / height))
        hide_top_right_spines(ax)
        direction = np.array([np.cos(angle), np.sin(angle)])
        draw_points(ax, F.P, F.species, replace(cfg, colour_by_species=False), s=8)
        draw_line(ax, F.centre, direction, "black", geometry["half_span"], lw=1.4)
        draw_orthogonal_segments(ax, F.P, F.centre, direction, subset, PC_COLORS[0])
        set_square_axes(ax, F.centre, geometry)
        if i:
            ax.tick_params(labelleft=False)
        v, d = line_variances(F.P, np.array([angle]))
        ax.set_title(f"{letter}: variance {v[0]:.3g}\ndistance$^2$ {d[0]:.3g}", fontsize=12, loc="left")
    return fig


PVE_FIGSIZE_CM = (7.0, 8.0)
PVE_MARGINS_CM = {"left": 2.1, "right": 0.4, "bottom": 1.6, "top": 0.4}


def figure_pve(F: Fitted, cfg: Config):
    fig, ax = new_figure_margins_cm(*PVE_FIGSIZE_CM, PVE_MARGINS_CM)
    k = np.arange(1, 3)
    ax.bar(k, 100 * F.pca.pve, color=PC_COLORS[:2], width=0.6, zorder=3)
    for x, value in zip(k, 100 * F.pca.pve):
        ax.text(x, value + 2, f"{value:.0f} %", ha="center", va="bottom", fontsize=13)
    ax.set_xticks(k)
    ax.set_xticklabels(["PC1", "PC2"])
    ax.set_xlim(0.4, 2.6)
    ax.set_ylim(0, 110)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("PVE (%)")
    return fig


RAW_PANEL_SIDE_CM = 7.0
RAW_MARGINS_CM = {"left": 2.4, "right": 1.0, "bottom": 1.7, "top": 0.9, "gap": 2.8}
RAW_STD_GEOMETRY = dict(half_span=3.4, tick_step=2.0)


def figure_raw_vs_standardised(raw: Fitted, std: Fitted, cfg: Config):
    m, side = RAW_MARGINS_CM, RAW_PANEL_SIDE_CM
    width = m["left"] + 2 * side + m["gap"] + m["right"]
    height = m["bottom"] + side + m["top"]
    fig = new_figure_cm(width, height)
    axes = []
    for i in range(2):
        left = m["left"] + i * (side + m["gap"])
        ax = fig.add_axes((left / width, m["bottom"] / height, side / width, side / height))
        hide_top_right_spines(ax)
        axes.append(ax)
    # Raw features on EQUAL axes (1 mm on x is as long as 1 g on y): the cloud is a thin vertical strip.
    ax = axes[0]
    draw_points(ax, raw.X, raw.species, cfg, s=10)
    draw_arrow(ax, raw.pca.mean, 2 * np.sqrt(raw.pca.eigenvalues[0]) * raw.pca.loadings[0], PC_COLORS[0], "PC1",
               label_offset=250)
    ax.set_xlim(0.0, 4000.0)
    ax.set_ylim(2500.0, 6500.0)
    ax.set_aspect("equal")
    ax.set_xticks([0, 2000, 4000])
    ax.set_yticks([3000, 4000, 5000, 6000])
    ax.set_xlabel(pca_axis_label(raw.features[0], False))
    ax.set_ylabel(pca_axis_label(raw.features[1], False))
    ax.set_title("raw units, equal axes", fontsize=13, loc="left")
    ax = axes[1]
    draw_points(ax, std.P, std.species, cfg, s=10)
    draw_arrow(ax, np.zeros(2), 2 * np.sqrt(std.pca.eigenvalues[0]) * std.pca.loadings[0], PC_COLORS[0], "PC1")
    set_square_axes(ax, np.zeros(2), RAW_STD_GEOMETRY)
    ax.set_xlabel(pca_axis_label(std.features[0], True))
    ax.set_ylabel(pca_axis_label(std.features[1], True))
    ax.set_title("standardised", fontsize=13, loc="left")
    return fig


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def angle_between(u: np.ndarray, v: np.ndarray) -> float:
    """Angle in degrees between the lines spanned by u and v (0 to 90)."""
    c = abs(u @ v) / (np.linalg.norm(u) * np.linalg.norm(v))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def pca_lines(F: Fitted, title: str) -> list:
    pca, units = F.pca, [FEATURE_NAMES[f][1] for f in F.features]
    counts = ", ".join(f"{name} {int((F.species == name).sum())}" for name in SPECIES)
    return [
        f"  --- {title} ---",
        f"  data           : penguins_raw.csv, cleaned (load_penguins), three species pooled; n = {len(F.X)}; "
        f"{counts} (species not used by the PCA)",
        f"  features       : x_1 = {F.features[0]} ({units[0]}), x_2 = {F.features[1]} ({units[1]}); means "
        f"{pca.mean[0]:.3f} {units[0]}, {pca.mean[1]:.3f} {units[1]}; sd (divisor n - {pca.ddof}) "
        f"{F.X[:, 0].std(ddof=pca.ddof):.4f} {units[0]}, {F.X[:, 1].std(ddof=pca.ddof):.4f} {units[1]}",
        f"  correlation    : r = {F.r:.4f}",
        f"  PCA            : {'standardised' if F.standardised else 'centred, not standardised'}",
        f"  loadings       : v_1 = ({pca.loadings[0, 0]:+.5f}, {pca.loadings[0, 1]:+.5f}), "
        f"v_2 = ({pca.loadings[1, 0]:+.5f}, {pca.loadings[1, 1]:+.5f})  [sign: {pca.sign_rule[0]}; {pca.sign_rule[1]}]",
        f"  PC1 angle      : {np.degrees(direction_angle(pca.loadings[0])):.4f} degrees from the x_1 axis",
        f"  eigenvalues    : {pca.eigenvalues[0]:.6g}, {pca.eigenvalues[1]:.6g}; total {pca.eigenvalues.sum():.6g}",
        *pve_table(pca),
        *compare_with_sklearn(F.X, pca, verdict_only=True),
        f"  arrows         : length 2 sqrt(lambda_k) = {2 * np.sqrt(pca.eigenvalues[0]):.4f}, "
        f"{2 * np.sqrt(pca.eigenvalues[1]):.4f} ({unit_of(F)})",
    ]


def frame_lines(figure: str, F: Fitted, cfg: Config, aspect) -> list:
    """The checks of the frame figures: orthonormality, aspect, angle to PC1, the highlighted penguin."""
    V = frame_basis(cfg)
    unit = unit_of(F)
    gram_error = np.abs(V @ V.T - np.eye(2)).max()
    pc1 = F.pca.loadings[0]
    lines = [
        "  --- frame (an arbitrary orthonormal basis, not the PCs) ---",
        f"  frame          : v_1 = ({V[0, 0]:+.5f}, {V[0, 1]:+.5f}) at {cfg.frame_angle_deg:g} degrees from the x_1 axis, "
        f"v_2 = ({V[1, 0]:+.5f}, {V[1, 1]:+.5f}); arrows {cfg.frame_arrow_mm:g} {unit}; through xbar = "
        f"({F.centre[0]:.3f}, {F.centre[1]:.3f})",
        f"  orthonormality : max |V V^T - I| < 1e-12 (v_1^T v_2 = 0, |v_1| = |v_2| = 1): "
        f"{'PASS' if gram_error < 1e-12 else 'FAIL'}",
        f"  aspect         : ax.get_aspect() = {aspect!r} ({'PASS' if aspect in ('equal', 1.0) else 'FAIL'}: "
        "equal axes, so the right angles look right)",
        f"  angle to PC1   : PC1 at {np.degrees(direction_angle(pc1)):.4f} degrees, the frame line v_1 at "
        f"{np.degrees(direction_angle(V[0])):.4f}: {angle_between(V[0], pc1):.4f} degrees apart",
    ]
    if figure == "frame":
        i = frame_point_index(F, cfg)
        x_i = F.P[i]
        z = V @ (x_i - F.centre)
        rebuilt = F.centre + z[0] * V[0] + z[1] * V[1]
        target = "row index given" if isinstance(cfg.frame_point, (int, np.integer)) else \
            f"closest to ({cfg.frame_point[0]:g}, {cfg.frame_point[1]:g}), distance " \
            f"{np.linalg.norm(x_i - np.asarray(cfg.frame_point, dtype=float)):.3f} {unit}"
        lines += [
            f"  highlighted    : row {i} of the cleaned snapshot ({F.species[i]}; {target})",
            f"  x_i            : ({x_i[0]:.3f}, {x_i[1]:.3f}) {unit}; centred x_i - xbar = "
            f"({x_i[0] - F.centre[0]:+.4f}, {x_i[1] - F.centre[1]:+.4f})",
            f"  scores         : z_i1 = v_1^T (x_i - xbar) = {z[0]:+.4f}, z_i2 = {z[1]:+.4f} {unit}; "
            f"feet ({F.centre[0] + z[0] * V[0, 0]:.3f}, {F.centre[1] + z[0] * V[0, 1]:.3f}) and "
            f"({F.centre[0] + z[1] * V[1, 0]:.3f}, {F.centre[1] + z[1] * V[1, 1]:.3f})",
            f"  reconstruction : xbar + z_i1 v_1 + z_i2 v_2 = ({rebuilt[0]:.6f}, {rebuilt[1]:.6f}); max error < 1e-10 "
            f"{unit}: {'PASS' if np.abs(rebuilt - x_i).max() < 1e-10 else 'FAIL'}; |x_i - xbar|^2 = "
            f"{np.sum((x_i - F.centre) ** 2):.4f}, "
            f"z_i1^2 + z_i2^2 = {np.sum(z ** 2):.4f}",
        ]
    return lines


def matrix_text(M: np.ndarray, digits: int) -> str:
    """A 2 x 2 matrix as ((a, b), (c, d))."""
    return "(" + ", ".join("(" + ", ".join(f"{v:.{digits}f}" for v in row) + ")" for row in M) + ")"


def covariance_lines(F: Fitted) -> list:
    """
    The covariance printout of the axes report: S_X = (1/(n - ddof)) X^T X of the plotted features (X centred),
    its check against np.cov, r, the eigenpairs, S_Z = V^T S_X V and (1/(n - ddof)) Z^T Z (both diag(lambda_1,
    lambda_2)), the trace and the PVE. ddof is that of the PCA (0: the course's 1/n).
    """
    pca, ddof, n = F.pca, F.pca.ddof, len(F.P)
    unit = unit_of(F)
    unit2 = unit if F.standardised else f"{unit}^2"
    Xc = F.P - F.P.mean(axis=0)                        # the centred data matrix X (plotted units)
    S = Xc.T @ Xc / (n - ddof)                         # S_X
    S_numpy = np.cov(F.P, rowvar=False, ddof=ddof)     # ddof = 0 is np.cov's bias=True
    r = S[0, 1] / np.sqrt(S[0, 0] * S[1, 1])
    V, lam = pca.loadings.T, pca.eigenvalues           # columns of V: v_1, v_2
    eigen_error = np.abs(S @ V - V * lam).max()        # S_X v_k = lambda_k v_k
    S_Z = V.T @ S @ V
    Z_cov = pca.scores.T @ pca.scores / (n - ddof)     # (1/n) Z^T Z, Z = X V
    off_diagonal = max(abs(S_Z[0, 1]), abs(S_Z[1, 0]), abs(Z_cov[0, 1]), abs(Z_cov[1, 0]))
    diagonal_error = max(np.abs(np.diag(S_Z) - lam).max(), np.abs(np.diag(Z_cov) - lam).max())
    trace_error = abs(np.trace(S) - lam.sum())
    convention = "1/n, the course convention (ISL, ESL)" if ddof == 0 else f"1/(n - {ddof})"
    return [
        f"  --- covariance and its eigen-decomposition (divisor n - {ddof}: {convention}) ---",
        f"  n              : {n}",
        f"  xbar           : ({pca.mean[0]:.4f}, {pca.mean[1]:.4f}) {FEATURE_NAMES[F.features[0]][1]}"
        + (" (original units; the plotted data are standardised)" if F.standardised else ""),
        f"  S_X            : {matrix_text(S, 1)} {unit2}  [full precision {matrix_text(S, 6)}]",
        f"  np.cov check   : np.cov(X, rowvar=False, ddof={ddof}){' (= bias=True)' if ddof == 0 else ''}: max |difference| "
        f"< 1e-10: {'PASS' if np.abs(S - S_numpy).max() < 1e-10 else 'FAIL'}",
        f"  r              : s_12 / (s_1 s_2) = {S[0, 1]:.4f} / ({np.sqrt(S[0, 0]):.4f} x {np.sqrt(S[1, 1]):.4f}) = {r:.4f} "
        f"(np.corrcoef {F.r:.4f})",
        f"  eigenvalues    : lambda_1 = {lam[0]:.4f}, lambda_2 = {lam[1]:.4f} {unit2} (with 1/(n - 1) they would be "
        f"{lam[0] * (n - ddof) / (n - 1):.4f}, {lam[1] * (n - ddof) / (n - 1):.4f})",
        f"  eigenvectors   : v_1 = ({V[0, 0]:+.5f}, {V[1, 0]:+.5f}), v_2 = ({V[0, 1]:+.5f}, {V[1, 1]:+.5f}) "
        f"[{pca.sign_rule[0]}; {pca.sign_rule[1]}]; max |S_X v_k - lambda_k v_k| < 1e-10: "
        f"{'PASS' if eigen_error < 1e-10 else 'FAIL'}",
        f"  v_1 angle      : {np.degrees(direction_angle(V[:, 0])):.4f} degrees from the {FEATURE_NAMES[F.features[0]][0]} axis",
        f"  S_Z            : V^T S_X V = {matrix_text(S_Z, 4)}",
        f"  (1/n) Z^T Z    : {matrix_text(Z_cov, 4)}",
        f"  diagonal check : both diag(lambda_1, lambda_2): max |off-diagonal| and max |diagonal - lambda| < 1e-10: "
        f"{'PASS' if off_diagonal < 1e-10 and diagonal_error < 1e-10 else 'FAIL'}",
        f"  trace check    : s_1^2 + s_2^2 = {S[0, 0]:.4f} + {S[1, 1]:.4f} = {np.trace(S):.4f}; lambda_1 + lambda_2 = "
        f"{lam.sum():.4f} (total variance, {unit2}); |difference| < 1e-10: {'PASS' if trace_error < 1e-10 else 'FAIL'}",
        f"  PVE            : {100 * pca.pve[0]:.2f} %, {100 * pca.pve[1]:.2f} %",
    ]


def scores_lines(F: Fitted, aspect) -> list:
    """
    The checks of the scores figure: equal aspect, the signs of the plotted scores against the arrows of axes
    (both from F.pca.loadings), what a positive z_2 means, and the covariance of the plotted scores.
    """
    pca, ddof, n = F.pca, F.pca.ddof, len(F.P)
    Z = pca.scores                                     # exactly what figure_scatter("scores") plots
    unit2 = unit_of(F) if F.standardised else f"{unit_of(F)}^2"
    # The arrows of axes are drawn from the mean along 2 sqrt(lambda_k) v_k: a point is on the side v_k points to
    # when its centred position has a positive component along that drawn arrow.
    sides_agree = []
    for k in range(2):
        arrow = 2 * np.sqrt(pca.eigenvalues[k]) * pca.loadings[k]
        side = np.sign((F.P - F.centre) @ arrow)
        sides_agree.append(bool(np.all((side == np.sign(Z[:, k])) | (np.abs(Z[:, k]) < 1e-12))))
    v2 = pca.loadings[1]
    names = [FEATURE_NAMES[f][0] for f in F.features]
    words = [f"{names[j]} {'above' if v2[j] > 0 else 'below'} the mean (weight {v2[j]:+.3f})" for j in range(2)]
    meaning = f"z_2 > 0 leans towards {words[0]} and {words[1]}"
    if F.features == ("bill_length_mm", "flipper_length_mm"):
        meaning += ": a long bill for its flipper length (z_2 < 0: a short bill for its flipper length)"
    top = int(np.argmax(Z[:, 1]))
    C = np.cov(Z, rowvar=False, ddof=ddof)
    off = abs(C[0, 1])
    return [
        "  --- scores figure checks ---",
        f"  aspect         : ax.get_aspect() = {aspect!r} ({'PASS' if aspect in ('equal', 1.0) else 'FAIL'})",
        f"  signs          : z_k > 0 exactly on the side the arrow v_k of axes points to: k = 1 "
        f"{'PASS' if sides_agree[0] else 'FAIL'}, k = 2 {'PASS' if sides_agree[1] else 'FAIL'} (same loadings, "
        "same sign convention)",
        f"  v_2            : ({v2[0]:+.5f}, {v2[1]:+.5f}); {meaning}",
        f"  example        : the largest z_2 ({Z[top, 1]:+.2f}) is row {top} ({F.species[top]}): {names[0]} "
        f"{F.X[top, 0]:.1f}, {names[1]} {F.X[top, 1]:.1f} (means {pca.mean[0]:.1f}, {pca.mean[1]:.1f})",
        f"  covariance     : of the plotted scores (divisor n - {ddof}) {matrix_text(C, 4)} {unit2}; "
        f"lambda = ({pca.eigenvalues[0]:.4f}, {pca.eigenvalues[1]:.4f}); max |off-diagonal| and max |diagonal - "
        f"lambda| < 1e-10: {'PASS' if off < 1e-10 and np.abs(np.diag(C) - pca.eigenvalues).max() < 1e-10 else 'FAIL'}",
        *slide_example_lines(F),
    ]


SLIDE_EXAMPLE_ROW = 337     # the penguin of the worked example of L10 slide 32 (row of the cleaned snapshot)


def slide_example_lines(F: Fitted) -> list:
    """The worked example of slide 32: z_i1 of row SLIDE_EXAMPLE_ROW, exact and with the slide's rounded numbers."""
    if F.features != ("bill_length_mm", "flipper_length_mm"):
        return []
    i, pca = SLIDE_EXAMPLE_ROW, F.pca
    v1 = pca.loadings[0]
    x = F.X[i]
    rounded = np.round(v1, 2) @ (np.round(x, 1) - np.round(pca.mean, 1))
    return [f"  slide 32       : row {i} ({F.species[i]}), x = ({x[0]:.1f}, {x[1]:.1f}) mm: z_i1 = v_1^T (x_i - xbar) = "
            f"{pca.scores[i, 0]:.2f} mm; with the slide's rounded numbers {np.round(v1[0], 2):.2f} x ({x[0]:.1f} - "
            f"{pca.mean[0]:.1f}) + {np.round(v1[1], 2):.2f} x ({x[1]:.1f} - {pca.mean[1]:.1f}) = {rounded:.2f} mm"]


def format_report(stem: str, figure: str, cfg: Config, F: Fitted, raw: Fitted, std: Fitted, subset, warnings,
                  aspect=None) -> str:
    lines = [f"=== L10 penguin PCA: {stem} ==="]
    if figure == "raw_vs_standardised":
        s = std.pca.scale
        std_in_raw = std.pca.loadings[0] * s
        raw_in_std = raw.pca.loadings[0] / s
        lines += [
            *pca_lines(std, "flipper length and body mass, standardised"),
            "  remark         : with p = 2 standardised features the covariance matrix is the correlation matrix "
            "[[1, r], [r, 1]], whose eigenvectors are always (1, 1)/sqrt(2) and (1, -1)/sqrt(2): the PCs are at "
            "+-45 degrees whatever the data, only the eigenvalues lambda = 1 +- r change "
            f"(here {1 + std.r:.4f} and {1 - std.r:.4f})",
            *pca_lines(raw, "flipper length and body mass, raw units (mm and g)"),
            f"  PC1 (raw) is {90 - np.degrees(direction_angle(raw.pca.loadings[0])):.4f} degrees from the body-mass axis",
            "  --- the two PC1 directions compared ---",
            f"  in the original units (mm, g): standardised PC1 mapped back = ({std_in_raw[0]:.5f}, {std_in_raw[1]:.5f}), "
            f"angle to the raw PC1 {angle_between(std_in_raw, raw.pca.loadings[0]):.4f} degrees "
            "(small because both are dominated by the gram axis in these units)",
            f"  in standardised units: raw PC1 mapped = ({raw_in_std[0]:.5f}, {raw_in_std[1]:.5f}), angle to the "
            f"standardised PC1 {angle_between(raw_in_std, std.pca.loadings[0]):.4f} degrees",
            f"  PVE of PC1     : raw {100 * raw.pca.pve[0]:.3f} %, standardised {100 * std.pca.pve[0]:.3f} %",
        ]
    else:
        lines += pca_lines(F, f"geometry {cfg.geometry}")
        if figure in FRAME_FIGURES:
            lines += frame_lines(figure, F, cfg, aspect)
        if figure == "axes":
            lines += covariance_lines(F)
        if figure == "scores":
            lines += scores_lines(F, aspect)
        if figure in ("projection", "three_lines"):
            lines.append(f"  projected subset: {cfg.n_projection_points} penguins, np.random.default_rng("
                         f"{cfg.random_seed}).choice without replacement; row indices {subset.tolist()}")
        if figure.startswith("variance_vs_angle") or figure == "three_lines":
            angles = marked_angles(F.pca, cfg)
            var_along, msd = line_variances(F.P, np.array(angles))
            for letter, offset, angle, v, d in zip("ABC", cfg.marked_offsets_deg, angles, var_along, msd):
                lines.append(f"  line {letter}         : alpha = {np.degrees(angle):7.3f} degrees (PC1 + {offset:g}); "
                             f"variance of the projections {v:.4f}, mean squared distance {d:.4f}, sum {v + d:.4f} "
                             f"({unit_of(F)}{'' if F.standardised else '^2'}, divisor n - {F.pca.ddof})")
    lines.append(f"  figure         : PDF{', minimal' if cfg.minimal else ''}; species colours "
                 f"{'on' if cfg.colour_by_species else 'off'}")
    lines.append("  figure warnings: " + ("; ".join(warnings) if warnings else "none"))
    return "\n".join(lines)


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    raw = fit_features(RAW_VS_STD_FEATURES, False, cfg)
    std = fit_features(RAW_VS_STD_FEATURES, True, cfg)
    fitted = {}
    for overrides in figure_set:
        settings = dict(overrides)
        figure = settings.pop("figure")
        c = replace(cfg, **settings)
        if c.geometry not in fitted:
            g = GEOMETRIES[c.geometry]
            fitted[c.geometry] = fit_features(g["features"], g["standardise"], c)
        F = fitted[c.geometry]
        subset = projection_subset(len(F.X), c)
        aspect = None
        if figure in SCATTER_FIGURES or figure in FRAME_FIGURES or figure == "scores":
            fig = figure_scatter(figure, F, subset, c)
            aspect = fig.axes[0].get_aspect()
        elif figure in ("variance_vs_angle", "variance_vs_angle_marked"):
            fig = figure_variance_vs_angle(F, c, marked=figure.endswith("marked"))
        elif figure == "three_lines":
            fig = figure_three_lines(F, subset, c)
        elif figure == "pve":
            fig = figure_pve(F, c)
        elif figure == "raw_vs_standardised":
            fig = figure_raw_vs_standardised(raw, std, c)
        else:
            raise ValueError(f"unknown figure {figure!r}")
        stem = build_stem(figure, c)
        warnings = save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
        log = Report()
        log(format_report(stem, figure, c, F, raw, std, subset, warnings, aspect))
        log.write(c.out_dir / f"{stem}{'_minimal' if c.minimal else ''}.txt")
    plt.show()


if __name__ == "__main__":
    main()
