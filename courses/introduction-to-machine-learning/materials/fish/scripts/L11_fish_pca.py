"""
Lecture 11 (Clustering, opening PCA block), slides 15-19: PCA of the 20
segment angles of a swimming larval Danionella cerebrum ("eigenshapes");
shapes always drawn in the (X, Y) plane, body frame (head at the origin,
first segment along +X). The two GIFs are the entries
figure="decomposition_gif" (slide 18) and figure="animation" (slide 19).

Slide figures (the default FIGURE_SET makes exactly these; results/, PDF
or GIF, with a report each; _minimal: no text, same canvas as the full
version):
    L11_fish_pca_pve_bars_minimal.pdf       slide 15: the scree bars alone
                                            (20 components, all grey; no
                                            cumulative PVE, no q)
    L11_fish_pca_pve_minimal.pdf            slides 16, 17: scree bars and the
                                            cumulative PVE, q marked
    L11_fish_pca_eigenshapes_rows-k3_minimal.pdf      slide 17: one row per
                                            mode, modes 1..3, mean posture and
                                            mean +- a v_k, a = 1.2756 rad by
                                            the tip-displacement rule (the
                                            slide caption says xbar +- v_k)
    L11_fish_pca_eigenfish-mode1/-mode2/-mode3_minimal.pdf    slide 18: one
                                            eigenfish per file, the midline of
                                            mean + a v_k only (no -a, no mean,
                                            no axes); one canvas for the three
                                            (placed as re-exported copies, the
                                            same drawing)
    L11_fish_pca_error_vs_q.pdf             slide 18, the full version (with
                                            its axis labels): reconstruction
                                            error against q = 0..10 over all
                                            analysis frames: median RMS error
                                            (mm), 10th-90th percentile band, q
                                            marked; same height as the
                                            score-bar panel of the
                                            decomposition figure
    L11_fish_pca_decomposition-q3_minimal.pdf         slide 18: a typical
                                            mid-bout frame, its recorded
                                            midline and its reconstruction
                                            with q = 3, the scores z_1..z_3 as
                                            bars (the GIF below builds
                                            q = 0..3 on the same slide)
    L11_fish_decomposition_build.gif        slide 18: the four layers q = 0..3
                                            of the decomposition figure as a
                                            high-resolution GIF, a small label
                                            at the top left ("recorded",
                                            "q = 1", ...); report
                                            L11_fish_decomposition_build.txt
                                            (settings, frame size, colours,
                                            alignment check, file sizes)
    L11_fish_anim_real_vs_q3_minimal.gif    slide 19: the chosen bout, the
                                            recorded midline | its
                                            reconstruction with q = 3, side by
                                            side, 10 times slower, without any
                                            text (time stamp, "10x slower",
                                            "missing frame", titles, axis
                                            labels and tick numbers all go;
                                            tick marks stay); with its still
                                            L11_fish_anim_real_vs_q3_still_minimal.pdf
                                            (the decomposition frame; not
                                            placed) and the report
                                            L11_fish_anim.txt (settings, clip,
                                            file sizes)
Not on the slides (commented FIGURE_SET entries; minimal = False
gives the full versions):
    L11_fish_pca_posture                    one swimming midline (21 points, 20
                                            segments, theta_j drawn at three
                                            segments) and its angle profile,
                                            raw and minus the per-frame mean
    L11_fish_pca_eigenshapes_rows-k1/-k2    the first layers of
                                            eigenshapes_rows (modes 1..k)
    L11_fish_pca_loadings-k1/-k2/-k3        the loadings v_k against j (layers)
    L11_fish_pca_eigenshapes_overlay-k1/-k2/-k3       the three modes in one
                                            plane (layers)
    L11_fish_pca_decomposition-q0/-q1/-q2   the first layers of decomposition
    L11_fish_pca_error_vs_q_minimal         error_vs_q without text
    L11_fish_pca_error_vs_q_frame           the same plus the decomposition
                                            frame's own RMS error per q
                                            (a layer)
    L11_fish_pca_residual                   reconstruction error (q = 3) per
                                            frame against time, bouts shaded,
                                            and its distribution at rest and
                                            in bouts
    L11_fish_pca_glitch                     consecutive frames around a
                                            tracking error: recorded midline
                                            and its q = 3 reconstruction
    L11_fish_pca_bout_ring                  the chosen bout in the PC1-PC2
                                            plane, coloured by time, and z_1,
                                            z_2 against time below it
    L11_fish_pca_eigenshapes_rows-k1/-k2/-k3_a1, L11_fish_pca_eigenfish-
    mode1/-mode2/-mode3_a1                  the same
                                            figures with a fixed amplitude
                                            a = 1 rad (eigenshape_amplitude =
                                            1.0) instead of the
                                            tip-displacement rule; same canvas
                                            and axis limits (the limits of the
                                            rule's amplitude, enlarged only if
                                            a fixed-amplitude shape does not
                                            fit). The slides use the rule
    L11_fish_decomposition_build_nolabel.gif  gif_variants = ("labelled",
                                            "nolabel"): the decomposition GIF
                                            without the label too
    L11_fish_anim_ring                      anim_kinds = ("real_vs_q3",
                                            "ring") adds it: recorded midline |
                                            the PC1-PC2 plane (the whole bout
                                            in light grey, a dot moving along it
                                            with a short trail), and its still;
                                            minimal = False writes the full
                                            animations, with the texts
Each layered family (-k1..-k3, -q0..-q3) shares one canvas and one set of
axes, so a slide can build it step by step.

Data: materials/fish/data/fish_midline.npz (README.md), data from the paper
M. Coraggioso et al., "A sensorimotor instability drives a locomotor
transition during fish development", Science Advances 12(17), 2026,
doi:10.1126/sciadv.aec6922: 30 000 frames of one larval Danionella
cerebrum at 250 frames/s, a midline of 21 points per frame.
Analysis frames: those without missing points (n = 29 883). Posture: the
20 tangent angles of the midline (fish/src/posture.py, unwrapped along the
body) minus their per-frame mean, theta in R^20 (p = 20).

Method: common/pca.py fit_pca, centred, NOT standardised (all features are
angles in radians, and the tail really moves more than the head);
sign: the loading of the tail segment (j = 20) of each v_k positive. The
bouts and the ring metric are those of fish/src/analysis.py (README.md
definitions). Reconstructions with q components: theta_hat = theta_bar +
sum_{k <= q} z_k v_k, drawn with the recorded frame's own segment length,
in the recorded frame's body frame (fish/src/analysis.py paired_shapes:
both curves rotated by the same angle, so the error is that of the shape).
Choices (all in the report): the bout, bout_start_frame = 134631 (chosen
by eye among the three best rings of the clean bouts of at least 400 ms,
C.3: the roundest; None takes the best by the
ring metric, 134226); the posture frame and the decomposition frame, the
same frame by default (in the ring part of that bout, the frame whose
|z_k| / sqrt(lambda_k), k = 1..3, are closest to their 90th percentiles over
the ring part: a well-developed bend, not the extreme one;
posture_quantile / typical_quantile, posture_frame / decomposition_frame
override them);
the eigenshape amplitude a (the same for all modes: the value at which the
largest tail-tip displacement of mean +- a v_k, k = 1..3, is
tip_displacement_fraction of the body length); the glitch frame (the
single-frame event of the scan, with no missing frame and no gap within 10
frames, whose q = 3 reconstruction error is the largest; glitch_frame
overrides it; eigenshape_amplitude = a number fixes a instead).

Glitch scan (every analysis frame whose two neighbours are analysis frames
with time steps of at most 7 ms): "kink", an angle between adjacent
segments above kink_threshold_rad; "fold-back", above foldback_threshold_rad
(a segment turning back on itself, the signature of swapped neighbouring
points); "point jump", one point at least point_jump_mm away from the
midpoint of its own positions in the previous and next frames, while its
neighbouring points move less than a third of that; "length", a body
length more than length_threshold away from the median of the 25
surrounding frames. Flagged frames closer than 3 frames form one event.
Table in results/L11_fish_pca_glitches.csv.

Layout: shapes on axes of exactly mm_to_cm (eigenshapes), frame_mm_to_cm
(one frame) or glitch_mm_to_cm cm per mm on both axes (equal aspect by
construction), fixed canvases per figure family; minimal = True
writes <stem>_minimal.pdf without any text, same canvas.

Output: results/<stem>.pdf and <stem>.txt per figure, results/L11_fish_pca.txt
(the whole analysis, written on every run: data, PCA, check against
sklearn, sign check, bouts and ring table, choices, residual, jitter,
glitch scan; the checks print tolerances and PASS or FAIL, not round-off
values), and the tables L11_fish_pca_bouts.csv (ring table) and
L11_fish_pca_glitches.csv. The GIFs: results/<stem>.gif, the animation
stills <stem>_still[_minimal].pdf, and one report per entry
(L11_fish_decomposition_build.txt, L11_fish_anim.txt).

Decomposition GIF (figure="decomposition_gif", the gif_* settings): each
layer is drawn by fish/src/figures.py figure_decomposition() (the same
Analysis and canvas as the PDF), stripped of all text as its _minimal.pdf
(common/plot_style.py strip_text), and rasterised by matplotlib at the dpi
that gives gif_width_px pixels across, white background (the frames are
rendered from their own figure, not from the PDF files: no PDF rasteriser
in the course's dependencies). The label, if any, is added after
stripping, in the course font. Pillow writes the GIF (frame durations
gif_durations_ms, loop forever), every frame quantised to one shared
palette of the four frames. Alignment check (report): the axes boxes are
identical in the four figures by construction; in the pixels, the left
spine of the fish axes and the zero line of the score bars are found in
each frame and must sit at the same column / row.

Animations (figure="animation", the anim_* settings; q, bout_start_frame,
ring_min_duration_ms and ring_skip_ms are the analysis settings): the clip
is the chosen bout plus anim_pad_ms before and after, through
fish/src/analysis.py directly (the same PCA, bouts, ring ranking and
reconstruction in the recorded frame's body frame). Frames with missing
points are kept in the clip and drawn empty ("missing"); every recorded
frame is one video frame. Body frame, fixed axes over the whole clip,
equal aspect (anim_mm_to_cm cm per mm), the canvas fixed in cm and rendered
at anim_dpi. The 250 frames/s recording is played at anim_playback_fps =
25 frames/s, i.e. 10 times slower, written in a corner ("10x slower"); the
time stamp is the real time since the bout start. The still: the frame at
anim_still_quantile (the decomposition frame). Format: an animated GIF
through Pillow (PillowWriter), anim_video_format = "gif" (the slides, the
default); "mp4": H.264 (-preset veryfast)
through matplotlib's FFMpegWriter, if ffmpeg is on the PATH; "auto": MP4 if
ffmpeg is there, else GIF.

Code: the analysis (Analysis, with its settings AnalysisConfig, which this
script's Config extends) and the decomposition figure with its drawing
helpers are in fish/src/figures.py.

Randomness: none (random_seed is kept for the convention and not used).

Notation (the Lecture 11 slides): theta_j the angle of segment j = 1..20 (head
to tail), theta the centred angle vector of a frame, theta_bar the mean
posture, v_k the k-th loading vector ("eigenshape"), lambda_k its
eigenvalue, z_k = v_k^T (theta - theta_bar) the k-th score, q the number of
components kept, PVE_k = lambda_k / sum_j lambda_j; n frames, p = 20.

Run: python materials/fish/scripts/L11_fish_pca.py (about 10 s, half of
it the two GIFs; 1 min with every figure).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import io
import shutil
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc
from PIL import Image

# Make materials/ importable (for common/ and fish/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cmcrameri.cm as cmc  # noqa: E402
from common.data_io import Report  # noqa: E402
from common.pca import compare_with_sklearn, fit_pca, pve_table  # noqa: E402
from common.plot_style import (  # noqa: E402
    PC_COLORS, PC_POINT_COLOR, PC_RECORDED_COLOR, REFERENCE_LINE_KWARGS, apply_style, hide_top_right_spines,
    new_figure_cm, save_pdf, strip_text,
)
from fish.src.posture import angles_to_midline  # noqa: E402
from fish.src.analysis import (  # noqa: E402
    GAP_MS, N_SEGMENTS, RESULTS_DIR, TAIL_SEGMENT, choose_bout, detect_bouts, fit_posture_pca, load_posture,
    paired_shapes, quantile_frame, ring_table, scores_all_frames, shape_of,
)
from fish.src.figures import (  # noqa: E402
    Analysis, AnalysisConfig, decomposition_bars_layout, figure_decomposition, mm_ticks, plot_midline, rounded_limits,
    shape_axes, shape_extent_cm,
)


# ----------------------------------------------------------------------
# CONFIG / FIGURE_SET — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config(AnalysisConfig):
    # The analysis settings (q, the bout, the decomposition and posture frames, the eigenshape amplitude, error_q_max,
    # the glitch scan, frame_mm_to_cm) are the fields of fish/src/figures.py AnalysisConfig, inherited with their
    # defaults; override them here (redeclare the field) or in a FIGURE_SET entry.
    angle_segments: tuple = (3, 16, 19)     # posture figure: theta_j drawn at these segments (j = 1..20)
    glitch_half_window: int = 2             # glitch figure: frames f - w .. f + w
    mm_to_cm: float = 1.5                   # eigenshapes: cm on the slide per mm of fish
    glitch_mm_to_cm: float = 1.0            # glitch figure (several panels): cm per mm
    # The decomposition GIF (figure="decomposition_gif"; the analysis and canvas as the PDFs):
    gif_width_px: int = 2400                                  # GIF width in pixels (height from the canvas)
    gif_durations_ms: tuple = (1500, 1500, 1500, 2500)        # q = 0, 1, 2, 3
    gif_labels: tuple = ("recorded", "$q$ = 1", "$q$ = 2", "$q$ = 3")
    gif_variants: tuple = ("labelled",)                       # "labelled" (slide 18), "nolabel" (not on the slides)
    gif_label_fontsize: float = 13.0                          # pt, as the titles of the decomposition figure
    gif_label_offset_cm: tuple = (0.3, 0.3)                   # label position from the top-left corner of the canvas
    gif_max_mb: float = 2.0                                   # report a warning above this size
    # The animations (figure="animation"; q, bout_start_frame, ring_min_duration_ms, ring_skip_ms as the analysis):
    anim_kinds: tuple = ("real_vs_q3",)     # which animations: "real_vs_q3" (slide 19), "ring" (not on the slides)
    anim_pad_ms: float = 100.0              # clip: the bout plus this much before and after
    anim_playback_fps: float = 25.0         # 250 recorded frames/s played at 25: 10x slower
    anim_trail_frames: int = 8              # ring: length of the trail behind the moving dot
    anim_video_format: str = "gif"          # "gif" (the slides), "mp4" or "auto" (mp4 if ffmpeg exists, else gif)
    anim_mm_to_cm: float = 1.6              # shapes: cm per mm
    anim_dpi: int = 100                     # video resolution (pixels per inch of the canvas)
    anim_still_quantile: float = 0.9        # still frame: the decomposition frame (as typical_quantile)
    random_seed: int = 30112026             # not used (no randomness); kept for the convention
    minimal: bool = True                   # True: no text at all; <stem>_minimal.pdf (and .gif), same canvas
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

# One figure per entry, each overriding CONFIG ("figure" and its layer are not Config fields).
# The defaults make exactly the figures of the Lecture 11 slides (_minimal, but error_vs_q with its text, and
# the decomposition GIF, which has no text but its label).
FIGURE_SET = [
    dict(figure="pve"),                                                 # slides 16-17
    dict(figure="pve_bars"),                                            # slide 15
    dict(figure="eigenshapes_rows", modes=3),                           # slide 17
    *[dict(figure="eigenfish", mode=k) for k in (1, 2, 3)],             # slide 18
    dict(figure="error_vs_q", minimal=False),                           # slide 18, the full version
    dict(figure="decomposition", layer=3),                              # slide 18
    dict(figure="decomposition_gif"),                                   # slide 18, the GIF (labelled)
    dict(figure="animation"),                                           # slide 19, real_vs_q3 (GIF; still, report)
    # Not on the slides:
    # dict(figure="posture"),
    # *[dict(figure="eigenshapes_rows", modes=k) for k in (1, 2)],
    # *[dict(figure="loadings", modes=k) for k in (1, 2, 3)],
    # *[dict(figure="eigenshapes_overlay", modes=k) for k in (1, 2, 3)],
    # dict(figure="error_vs_q"),                                        # the _minimal version
    # dict(figure="error_vs_q", show_frame=True),
    # *[dict(figure="decomposition", layer=q) for q in (0, 1, 2)],     # (the GIF of slide 18 draws them itself)
    # dict(figure="residual"),
    # dict(figure="glitch"),
    # dict(figure="bout_ring"),
    # dict(figure="bout_ring", bout_start_frame=134226),   # the best ring by the metric (ring CV 0.332)
    # dict(figure="glitch", glitch_frame=119191),          # a tail-tip glitch near 478 s instead of the head loop
    # *[dict(figure="eigenshapes_rows", modes=k, eigenshape_amplitude=1.0) for k in (1, 2, 3)],  # a = 1 rad (L11)
    # *[dict(figure="eigenfish", mode=k, eigenshape_amplitude=1.0) for k in (1, 2, 3)],          # a = 1 rad (L11)
    # The GIFs:
    # dict(figure="decomposition_gif", gif_variants=("labelled", "nolabel")),   # also without the label
    # dict(figure="animation", anim_kinds=("real_vs_q3", "ring")),              # also the PC1-PC2 ring
    # dict(figure="animation", anim_kinds=("real_vs_q3", "ring"), minimal=False),   # the full versions, with text
]


def build_stem(spec: dict) -> str:
    stem = f"L11_fish_pca_{spec['figure']}"
    if "modes" in spec:
        stem += f"-k{spec['modes']}"
    if "layer" in spec:
        stem += f"-q{spec['layer']}"
    if "mode" in spec:
        stem += f"-mode{spec['mode']}"
    if spec.get("show_frame"):
        stem += "_frame"
    if spec.get("bout_start_frame") is not None:
        stem += f"-bout{spec['bout_start_frame']}"
    if spec.get("glitch_frame") is not None:
        stem += f"-frame{spec['glitch_frame']}"
    if spec.get("eigenshape_amplitude") is not None:
        stem += f"_a{spec['eigenshape_amplitude']:g}"
    return stem


# ----------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------
def figure_posture(A: Analysis, cfg: Config):
    pos = A.posture_pos
    row = A.row_of[pos]
    theta = A.posture.centred[row]
    raw = theta - theta[0]                                   # angles of the drawn midline (first segment along +X)
    xy = shape_of(theta, A.posture.seg_length[row])
    xlim, ylim = rounded_limits(xy, pad=0.35)
    w, h = shape_extent_cm(xlim, ylim, cfg.frame_mm_to_cm)
    left, bottom, gap, prof_w, top = 2.0, 1.6, 2.6, 9.0, 0.5
    prof_h = max(h, 6.5)
    size = (left + w + gap + prof_w + 0.4, bottom + prof_h + top)
    fig = new_figure_cm(*size)
    ax = shape_axes(fig, size, left, bottom + (prof_h - h) / 2, xlim, ylim, cfg.frame_mm_to_cm)
    plot_midline(ax, xy, color="black", lw=1.6, points=True)
    for j in cfg.angle_segments:                              # theta_j at segment j (from point j-1 to point j)
        start, end = xy[j - 1], xy[j]
        reach = 0.8
        ax.plot([start[0], start[0] + reach], [start[1], start[1]], color="#777777", lw=0.9, ls="--", zorder=3)
        ax.plot([start[0], end[0]], [start[1], end[1]], color=PC_COLORS[0], lw=2.6, zorder=4)
        angle = np.degrees(raw[j - 1])
        t1, t2 = (0.0, angle) if angle >= 0 else (angle, 0.0)
        ax.add_patch(Arc(start, 2 * 0.6, 2 * 0.6, theta1=t1, theta2=t2, color=PC_COLORS[0], lw=1.6, zorder=4))
        label_angle = np.radians(angle / 2)
        ax.text(start[0] + 0.7 * np.cos(label_angle), start[1] + 0.7 * np.sin(label_angle) + (0.2 if angle >= 0 else -0.2),
                rf"$\theta_{{{j}}}$", ha="left", va="center", fontsize=14, color=PC_COLORS[0])
    mm_ticks(ax, xlim, ylim)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax2 = fig.add_axes(((left + w + gap) / size[0], bottom / size[1], prof_w / size[0], prof_h / size[1]))
    hide_top_right_spines(ax2)
    j = np.arange(1, N_SEGMENTS + 1)
    ax2.axhline(0, color="#BBBBBB", lw=0.8, zorder=1)
    ax2.plot(j, raw, "o-", color="#888888", mfc="white", ms=4.5, lw=1.2, label=r"$\theta_j$ (as drawn)")
    ax2.plot(j, theta, "o-", color="black", ms=4.5, lw=1.6, label=r"$\theta_j$ minus the frame's mean")
    for jj in cfg.angle_segments:
        ax2.plot(jj, raw[jj - 1], "o", color=PC_COLORS[0], ms=7, mec="black", mew=0.6, zorder=5)
    ax2.set_xlim(0.3, 20.7)
    ax2.set_xticks([1, 5, 10, 15, 20])
    ax2.set_xlabel("segment $j$ (head to tail)")
    ax2.set_ylabel("angle (rad)")
    lo = min(raw.min(), theta.min())
    hi = max(raw.max(), theta.max())
    pad = 0.45 * (hi - lo)
    ax2.set_ylim(lo - pad, hi + 0.1 * (hi - lo))                # room for the legend below the profiles
    ax2.legend(loc="lower left", frameon=False, fontsize=12, handlelength=1.6, borderaxespad=0.1)
    return fig


def figure_pve(A: Analysis, cfg: Config):
    size, m = (14.0, 8.5), {"left": 2.1, "right": 0.5, "bottom": 1.6, "top": 0.4}
    fig = new_figure_cm(*size)
    ax = fig.add_axes((m["left"] / size[0], m["bottom"] / size[1], (size[0] - m["left"] - m["right"]) / size[0],
                       (size[1] - m["bottom"] - m["top"]) / size[1]))
    hide_top_right_spines(ax)
    k = np.arange(1, A.p + 1)
    pve = 100 * A.pca.pve
    colors = [PC_COLORS[i] if i < 3 else PC_POINT_COLOR for i in range(A.p)]
    ax.bar(k, pve, color=colors, width=0.7, zorder=3, label="PVE$_k$")
    cumulative = np.cumsum(pve)
    ax.plot(k, cumulative, "o-", color="black", ms=4, lw=1.5, zorder=4, label="cumulative PVE")
    ax.axvline(cfg.q + 0.5, **{**REFERENCE_LINE_KWARGS, "lw": 1.0})
    ax.text(cfg.q + 0.8, 45, f"$q$ = {cfg.q}: {cumulative[cfg.q - 1]:.0f} %", ha="left", va="center", fontsize=13)
    ax.set_xlim(0.3, A.p + 0.7)
    ax.set_xticks([1, 3, 5, 10, 15, 20])
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("component $k$")
    ax.set_ylabel("variance explained (%)")
    ax.legend(loc="center right", frameon=False, fontsize=12)
    return fig


def figure_pve_bars(A: Analysis, cfg: Config):
    """The scree bars alone: PVE_k for k = 1..p, all bars grey, same canvas and axes as figure_pve."""
    size, m = (14.0, 8.5), {"left": 2.1, "right": 0.5, "bottom": 1.6, "top": 0.4}
    fig = new_figure_cm(*size)
    ax = fig.add_axes((m["left"] / size[0], m["bottom"] / size[1], (size[0] - m["left"] - m["right"]) / size[0],
                       (size[1] - m["bottom"] - m["top"]) / size[1]))
    hide_top_right_spines(ax)
    k = np.arange(1, A.p + 1)
    pve = 100 * A.pca.pve
    ax.bar(k, pve, color=PC_POINT_COLOR, width=0.7, zorder=3)
    ax.set_xlim(0.3, A.p + 0.7)
    ax.set_xticks([1, 3, 5, 10, 15, 20])              # axes as in figure_pve, so the two overlay on a slide
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("component $k$")
    ax.set_ylabel("variance explained (%)")
    return fig


def figure_eigenfish(A: Analysis, cfg: Config, mode: int):
    """One eigenfish alone: the midline of theta_bar + a v_mode (no -a, no mean), no axes; the canvas is the
    shape area of the eigenshape figures (mode_limits, mm_to_cm), the same for the three modes."""
    xlim, ylim = mode_limits(A)
    size = shape_extent_cm(xlim, ylim, cfg.mm_to_cm)
    fig = new_figure_cm(*size)
    ax = shape_axes(fig, size, 0.0, 0.0, xlim, ylim, cfg.mm_to_cm, frame=False)
    plot_midline(ax, A.mode_curve(mode - 1, 1, A.amplitude), color=PC_COLORS[mode - 1], lw=2.2)
    return fig


def mode_limits(A: Analysis) -> tuple:
    """Axis limits of the eigenshape figures: those of the rule's amplitude, enlarged if a fixed amplitude needs it."""
    amplitudes = [A.rule_amplitude] if A.amplitude == A.rule_amplitude else [A.rule_amplitude, A.amplitude]
    curves = np.array([A.mode_curve(k, s, a) for a in amplitudes for k in range(3) for s in (1, -1)])
    return rounded_limits(np.concatenate([curves.reshape(-1, 2), shape_of(A.pca.mean, A.ell)]), pad=0.2)


def draw_mode(ax, A: Analysis, k: int) -> None:
    plot_midline(ax, A.mode_curve(k, 1, A.amplitude), color=PC_COLORS[k], lw=2.2)
    plot_midline(ax, A.mode_curve(k, -1, A.amplitude), color=PC_COLORS[k], lw=2.2, ls="--")


def figure_eigenshapes_rows(A: Analysis, cfg: Config, modes: int):
    xlim, ylim = mode_limits(A)
    w, h = shape_extent_cm(xlim, ylim, cfg.mm_to_cm)
    left, bottom, gap, top, right = 2.0, 1.6, 0.5, 0.2, 3.6
    size = (left + w + right, bottom + 3 * h + 2 * gap + top)
    fig = new_figure_cm(*size)
    mean = shape_of(A.pca.mean, A.ell)
    for k in range(3):
        ax = shape_axes(fig, size, left, bottom + (2 - k) * (h + gap), xlim, ylim, cfg.mm_to_cm)
        mm_ticks(ax, xlim, ylim)
        if k < 2:
            ax.tick_params(labelbottom=False)
        if k >= modes:
            continue                                                   # empty row: the build adds it later
        plot_midline(ax, mean, color="black", lw=1.6)
        draw_mode(ax, A, k)
        ax.text(xlim[1] + 0.2, np.mean(ylim), f"mode {k + 1}\nPVE {100 * A.pca.pve[k]:.0f} %", ha="left",
                va="center", fontsize=13, color=PC_COLORS[k])
        if k == 1:
            ax.set_ylabel("Y (mm)")
        if k == 2:
            ax.set_xlabel("X (mm)")
    return fig


def figure_loadings(A: Analysis, cfg: Config, modes: int):
    size, m = (12.0, 8.0), {"left": 2.4, "right": 0.4, "bottom": 1.6, "top": 0.4}
    fig = new_figure_cm(*size)
    ax = fig.add_axes((m["left"] / size[0], m["bottom"] / size[1], (size[0] - m["left"] - m["right"]) / size[0],
                       (size[1] - m["bottom"] - m["top"]) / size[1]))
    hide_top_right_spines(ax)
    j = np.arange(1, A.p + 1)
    ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=1)
    for k in range(modes):
        ax.plot(j, A.pca.loadings[k], "o-", color=PC_COLORS[k], lw=2.0, ms=4.5, label=rf"$\mathbf{{v}}_{k + 1}$")
    lim = np.abs(A.pca.loadings[:3]).max() * 1.1
    ax.set_ylim(-lim, lim)
    ax.set_xlim(0.3, 20.7)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_xlabel("segment $j$ (head to tail)")
    ax.set_ylabel("loading $v_{kj}$")
    ax.legend(loc="upper left", frameon=False, fontsize=13, handlelength=1.6)
    return fig


def figure_eigenshapes_overlay(A: Analysis, cfg: Config, modes: int):
    xlim, ylim = mode_limits(A)
    w, h = shape_extent_cm(xlim, ylim, cfg.mm_to_cm)
    left, bottom, top, right = 2.0, 1.6, 0.3, 0.3
    size = (left + w + right, bottom + h + top)
    fig = new_figure_cm(*size)
    ax = shape_axes(fig, size, left, bottom, xlim, ylim, cfg.mm_to_cm)
    plot_midline(ax, shape_of(A.pca.mean, A.ell), color="black", lw=1.6)
    for k in range(modes):
        draw_mode(ax, A, k)
    mm_ticks(ax, xlim, ylim)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    return fig


def error_uses_log(rms: np.ndarray) -> bool:
    """Log y axis if the median RMS error drops by more than a factor 20 from q = 0 to the last q."""
    median = np.median(rms, axis=1)
    return bool(median[0] / median[-1] > 20)


def figure_error_vs_q(A: Analysis, cfg: Config, show_frame: bool = False):
    """Median RMS reconstruction error (mm) against q, 10th-90th percentile band; the panel has the height
    and vertical position of the decomposition figure's score-bar panel (same canvas height)."""
    rms = A.rms_by_q()
    qs = np.arange(cfg.error_q_max + 1)
    lay = decomposition_bars_layout(A, cfg)
    left, width, right = 2.4, 5.0, 0.4
    size = (left + width + right, lay["bottom"] + lay["height"] + lay["top"])
    fig = new_figure_cm(*size)
    ax = fig.add_axes((left / size[0], lay["bottom"] / size[1], width / size[0], lay["height"] / size[1]))
    hide_top_right_spines(ax)
    low, median, high = np.percentile(rms, [10, 50, 90], axis=1)
    ax.fill_between(qs, low, high, color=PC_RECORDED_COLOR, alpha=0.6, lw=0, zorder=1)
    ax.plot(qs, median, "o-", color=PC_POINT_COLOR, ms=4, lw=1.6, zorder=3)
    ax.plot(cfg.q, median[cfg.q], "o", color="black", ms=8, zorder=4)
    if show_frame:
        ax.plot(qs, rms[:, A.row_of[A.frame_pos]], "o", color="black", ms=3, zorder=5)
    if error_uses_log(rms):
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.set_ylim(0, None)
    ax.set_xlim(-0.5, cfg.error_q_max + 0.5)
    ax.set_xticks(qs[::2] if cfg.error_q_max > 6 else qs)
    ax.set_xticks(qs, minor=True)
    ax.set_xlabel("components $q$")
    ax.set_ylabel("RMS error (mm)")
    return fig


def figure_residual(A: Analysis, cfg: Config):
    P = A.posture
    size = (24.0, 8.6)
    m = {"left": 2.1, "bottom": 1.6, "top": 0.8, "right": 0.4, "gap": 1.6, "hist": 5.5}
    fig = new_figure_cm(*size)
    main_w = size[0] - m["left"] - m["gap"] - m["hist"] - m["right"]
    plot_h = size[1] - m["bottom"] - m["top"]
    ax = fig.add_axes((m["left"] / size[0], m["bottom"] / size[1], main_w / size[0], plot_h / size[1]))
    hide_top_right_spines(ax)
    t0 = P.time_s[0]
    for a, b in zip(A.bouts.start, A.bouts.end):
        ax.axvspan(P.time_s[a] - t0, P.time_s[b] - t0, color=PC_COLORS[0], alpha=0.25, lw=0, zorder=1)
    t = P.time_s[P.used] - t0
    ax.plot(t, A.rms, color="black", lw=0.4, zorder=3, rasterized=False)
    top = np.ceil(np.percentile(A.rms, 99.9) * 20) / 20
    ax.set_ylim(0, top * 1.22)                                          # room above the data for the glitch ticks
    ax.set_yticks(np.arange(0, top + 1e-9, 0.05))
    ax.set_xlim(0, P.time_s[-1] - t0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel(f"RMS error, $q$ = {cfg.q} (mm)")
    tail = tail_tip_events(A.glitches, cfg)
    for mask, y, color, label in ((tail, 1.16, PC_COLORS[1], "tail-tip flip"), (~tail, 1.07, "black", "other glitch")):
        times = A.glitches.time_s[mask].to_numpy() - t0
        ax.plot(times, np.full(len(times), top * y), "|", color=color, ms=9, mew=1.4, label=label, zorder=5)
    glitch_handles = ax.get_legend_handles_labels()
    clipped = int((A.rms > top).sum())
    if clipped:
        ax.set_title(f"{clipped} frames above {top:.2f} mm not shown", fontsize=11, loc="right")
    ax2 = fig.add_axes(((m["left"] + main_w + m["gap"]) / size[0], m["bottom"] / size[1], m["hist"] / size[0],
                        plot_h / size[1]))
    hide_top_right_spines(ax2)
    inside = A.in_bout[P.used]
    bins = np.linspace(0, top, 41)
    for mask, color, label in ((~inside, PC_POINT_COLOR, "rest"), (inside, PC_COLORS[0], "bouts")):
        ax2.hist(np.minimum(A.rms[mask], top), bins=bins, orientation="horizontal", density=True, histtype="step",
                 lw=1.8, color=color, label=label)
    ax2.set_ylim(0, top * 1.22)
    ax2.set_yticks(np.arange(0, top + 1e-9, 0.05))
    ax2.tick_params(labelleft=False)
    ax2.set_xlabel("density")
    handles, labels = ax2.get_legend_handles_labels()
    ax2.legend(handles + glitch_handles[0], labels + glitch_handles[1], loc="upper right", frameon=False, fontsize=11,
               handlelength=1.2)
    return fig


def tail_tip_events(glitches: pd.DataFrame, cfg: Config) -> np.ndarray:
    """True for the events that are a flip of the tail-tip point: the largest kink at joint 19 (between segments
    19 and 20), or, without a kink, a jump of point 20 alone."""
    kinked = glitches.max_kink_rad > cfg.kink_threshold_rad
    return ((kinked & (glitches.kink_joint == N_SEGMENTS - 1))
            | (~kinked & (glitches.jump_point == N_SEGMENTS))).to_numpy()


def figure_glitch(A: Analysis, cfg: Config):
    w_frames = cfg.glitch_half_window
    positions = list(range(A.glitch_pos - w_frames, A.glitch_pos + w_frames + 1))
    pairs = [A.frame_shapes(pos, cfg.q) for pos in positions]
    xlim, ylim = rounded_limits(np.array([s for pair in pairs for s in pair]), pad=0.25)
    w, h = shape_extent_cm(xlim, ylim, cfg.glitch_mm_to_cm)
    left, bottom, gap, top = 2.0, 1.6, 0.4, 1.0
    size = (left + len(positions) * w + (len(positions) - 1) * gap + 0.3, bottom + h + top)
    fig = new_figure_cm(*size)
    t_glitch = A.posture.time_s[A.glitch_pos]
    for i, (pos, (recorded, hat)) in enumerate(zip(positions, pairs)):
        ax = shape_axes(fig, size, left + i * (w + gap), bottom, xlim, ylim, cfg.glitch_mm_to_cm)
        ax.plot(recorded[:, 0], recorded[:, 1], color=PC_RECORDED_COLOR, lw=6, solid_capstyle="round", zorder=2)
        ax.plot(recorded[:, 0], recorded[:, 1], "o", color="#777777", ms=2.5, zorder=3)
        plot_midline(ax, hat, color="black", lw=1.5, zorder=4)
        dt = (A.posture.time_s[pos] - t_glitch) * 1e3
        ax.set_title(f"{dt:+.0f} ms", fontsize=12)
        mm_ticks(ax, xlim, ylim, step=2.0)
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Y (mm)")
        ax.set_xlabel("X (mm)")
    return fig


def figure_bout_ring(A: Analysis, cfg: Config):
    P = A.posture
    a, b = int(A.bout.start), int(A.bout.end)
    z = A.z_all[a:b + 1]
    t_ms = (P.time_s[a:b + 1] - P.time_s[a]) * 1e3
    cmap = cmc.batlow
    norm = plt.Normalize(0, t_ms[-1])
    size = (13.0, 19.4)
    left, right, side = 2.3, 0.6, 10.1
    fig = new_figure_cm(*size)
    lim = np.ceil(np.abs(z[:, :2]).max() * 4) / 4 + 0.1
    ax = fig.add_axes((left / size[0], 8.7 / size[1], side / size[0], side / size[1]))
    hide_top_right_spines(ax)
    segments = np.stack([z[:-1, :2], z[1:, :2]], axis=1)
    ax.add_collection(LineCollection(segments, colors=cmap(norm(t_ms[:-1])), lw=1.6, zorder=3))
    ax.scatter(z[:, 0], z[:, 1], c=t_ms, cmap=cmap, norm=norm, s=9, zorder=4, edgecolor="none")
    ring_start = int(np.argmax(t_ms >= cfg.ring_skip_ms))
    ax.plot(*z[ring_start, :2], "o", ms=8, mfc="none", mec="black", mew=1.2, zorder=5)
    ax.axhline(0, color="#BBBBBB", lw=0.8, zorder=1)
    ax.axvline(0, color="#BBBBBB", lw=0.8, zorder=1)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("$z_1$ (rad)")
    ax.set_ylabel("$z_2$ (rad)")
    for i, (k, bottom) in enumerate(((0, 4.8), (1, 1.8))):
        axt = fig.add_axes((left / size[0], bottom / size[1], side / size[0], 2.5 / size[1]))
        hide_top_right_spines(axt)
        seg = np.stack([np.column_stack([t_ms[:-1], z[:-1, k]]), np.column_stack([t_ms[1:], z[1:, k]])], axis=1)
        axt.add_collection(LineCollection(seg, colors=cmap(norm(t_ms[:-1])), lw=1.6))
        axt.axhline(0, color="#BBBBBB", lw=0.8, zorder=1)
        axt.axvline(cfg.ring_skip_ms, color="black", lw=0.8, ls=":")
        axt.set_xlim(0, t_ms[-1])
        axt.set_ylim(-lim, lim)
        axt.set_ylabel(f"$z_{k + 1}$")
        if i == 0:
            axt.tick_params(labelbottom=False)
        else:
            axt.set_xlabel("time since the bout start (ms)")
    return fig


FIGURES = {"posture": figure_posture, "pve": figure_pve, "pve_bars": figure_pve_bars, "eigenshapes_rows": figure_eigenshapes_rows,
           "loadings": figure_loadings, "eigenshapes_overlay": figure_eigenshapes_overlay, "eigenfish": figure_eigenfish, "error_vs_q": figure_error_vs_q,
           "decomposition": figure_decomposition, "residual": figure_residual, "glitch": figure_glitch,
           "bout_ring": figure_bout_ring}


# ----------------------------------------------------------------------
# Reports
# ----------------------------------------------------------------------
ZERO_TOL = 1e-12          # an eigenvalue below ZERO_TOL lambda_1 is zero up to round-off (lambda_20, see the report)
LOADING_TOL = 1e-10       # loadings equal up to round-off (v_20, the sign check)


def fish_pve_table(pca) -> list:
    """common/pca.py pve_table(), with an eigenvalue that is zero up to round-off (lambda_20, below ZERO_TOL
    lambda_1) printed as such rather than as its round-off value (which depends on the BLAS/LAPACK build)."""
    lines = pve_table(pca)
    for k, lam in enumerate(pca.eigenvalues):
        if lam < ZERO_TOL * pca.eigenvalues[0]:
            lines[k] = lines[k].replace(f"lambda = {lam:.6g}", f"lambda < {ZERO_TOL:g} lambda_1 (0)")
    return lines


def describe_frame(A: Analysis, pos: int) -> str:
    z = A.z_all[pos]
    return (f"frame {int(A.posture.frame_index[pos])} (t = {A.posture.time_s[pos]:.4f} s); scores z_1..z_3 = "
            + ", ".join(f"{v:+.3f}" for v in z) + " rad = "
            + ", ".join(f"{v:+.2f}" for v in z / np.sqrt(A.pca.eigenvalues[:3])) + " sqrt(lambda_k)")


def analysis_report(A: Analysis, cfg: Config) -> Report:
    P, pca = A.posture, A.pca
    log = Report()
    log.rule("Lecture 11: PCA of the fish posture (L11_fish_pca.py)")
    log(f"  data           : fish_midline.npz, {len(P.time_s)} frames, {int(P.missing.sum())} with missing points "
        f"dropped: n = {A.n} frames, p = {A.p} centred segment angles")
    log(f"  body           : mean body length {A.length:.4f} mm, mean segment length {A.ell:.4f} mm")
    log("  PCA            : centred, not standardised (common/pca.py fit_pca, SVD); sign: "
        + "; ".join(sorted(set(pca.sign_rule))))
    for line in fish_pve_table(pca):
        log(line)
    zero_last = pca.eigenvalues[-1] < ZERO_TOL * pca.eigenvalues[0]
    v20_ok = np.abs(np.abs(pca.loadings[-1]) - 1 / np.sqrt(20)).max() < LOADING_TOL
    log(f"  last eigenvalue: lambda_20 < {ZERO_TOL:g} lambda_1, zero up to round-off (the 20 centred angles of a frame "
        "sum to 0, so the data lie in a 19-dimensional subspace): " + ("PASS" if zero_last else "FAIL")
        + f"; v_20 = (1, ..., 1) / sqrt(20) up to sign, max |v_20 - 1/sqrt(20)| < {LOADING_TOL:g}: "
        + ("PASS" if v20_ok else "FAIL"))
    for line in compare_with_sklearn(P.centred, pca, verdict_only=True):
        log(line)
    rerun = fit_pca(P.centred[::-1], sign_reference=TAIL_SEGMENT)
    same_loadings = np.abs(rerun.loadings - pca.loadings).max() < LOADING_TOL
    same_signs = np.all(np.sign(np.sum(rerun.loadings * pca.loadings, axis=1)) > 0)
    log(f"  sign check     : PCA of the rows in reverse order: max |loading difference| < {LOADING_TOL:g} over the 20 "
        f"components and the same signs: {'PASS' if same_loadings and same_signs else 'FAIL'}")
    log(f"  tail loadings  : v_1..v_3 at j = 20: " + ", ".join(f"{v:+.4f}" for v in pca.loadings[:3, TAIL_SEGMENT]))
    log("")
    log("  --- bouts (fish/src/analysis.py, README definitions) ---")
    clean = A.bouts[A.bouts.clean]
    log(f"  {len(A.bouts)} bouts ({100 * A.in_bout[P.used].mean():.1f} % of the analysis frames), {len(clean)} clean "
        f"(no step > {GAP_MS:g} ms, no missing frame); {len(A.rings)} clean bouts of at least "
        f"{cfg.ring_min_duration_ms:g} ms, ranked by the ring metric (CV of sqrt(z_1^2 + z_2^2) after the first "
        f"{cfg.ring_skip_ms:g} ms):")
    log("    rank  start frame  end frame  start (s)  duration (ms)  beats  beats (ring part)  ring CV  mean radius (rad)")
    for i, r in A.rings.iterrows():
        log(f"    {i + 1:>4}  {r.start_frame:>11}  {r.end_frame:>9}  {r.start_s:9.3f}  {r.duration_ms:13.1f}  "
            f"{r.beats:5.1f}  {r.ring_beats:17.1f}  {r.ring_cv:7.4f}  {r.ring_mean_radius:17.3f}")
    log(f"  chosen bout    : frames {A.bout.start_frame}-{A.bout.end_frame} "
        f"({'best ring' if cfg.bout_start_frame is None else 'set in the Config'}); beats = revolutions of the "
        "PC1-PC2 trajectory about the origin")
    log("")
    log("  --- choices ---")
    for name, pos, target, quantile, given in (
            ("decomposition ", A.frame_pos, A.typical_target, cfg.typical_quantile, cfg.decomposition_frame),
            ("posture frame ", A.posture_pos, A.posture_target, cfg.posture_quantile, cfg.posture_frame)):
        rule = (f"|z_k| / sqrt(lambda_k), k = 1..3, closest to their {quantile:g} quantiles over the ring part of the "
                f"bout ({', '.join(f'{v:.2f}' for v in target)})" if given is None else "set in the Config")
        log(f"  {name}: {describe_frame(A, pos)}; rule: {rule}")
        for q in (1, 2, 3):
            recorded, hat = A.frame_shapes(pos, q)
            err = np.linalg.norm(hat - recorded, axis=1)
            log(f"    q = {q}: max point error {err.max():.3f} mm (point {int(err.argmax())}), "
                f"RMS {np.sqrt((err ** 2).mean()):.3f} mm")
    log(f"  the decomposition frame is not the extreme bend: its |z_1| is {abs(A.z_all[A.frame_pos, 0]):.2f} rad, the largest "
        f"|z_1| of the window {np.abs(pca.scores[:, 0]).max():.2f} rad (frame "
        f"{int(P.frame_index[P.used[np.argmax(np.abs(pca.scores[:, 0]))]])})")
    log(f"  amplitude a    : {A.amplitude:.4f} rad (unit loadings), the same for the three modes: largest tail-tip "
        f"displacement of mean +- a v_k = {cfg.tip_displacement_fraction:g} x body length = "
        f"{cfg.tip_displacement_fraction * A.length:.3f} mm; for comparison 2 sqrt(lambda_k) = "
        + ", ".join(f"{2 * np.sqrt(v):.3f}" for v in pca.eigenvalues[:3]) + " rad")
    log("")
    log(f"  --- residual, q = {cfg.q} (RMS over the 21 points, mm; the reconstruction drawn in the recorded frame's "
        "body frame, fish/src/analysis.py paired_shapes) ---")
    inside = A.in_bout[P.used]
    for name, mask in (("all frames", np.ones(A.n, bool)), ("rest", ~inside), ("bouts", inside)):
        log(f"    {name:<10}: n = {int(mask.sum()):>5}, median {np.median(A.rms[mask]):.4f}, 99th percentile "
            f"{np.percentile(A.rms[mask], 99):.4f}, max {A.rms[mask].max():.4f}")
    worst = np.argsort(A.rms)[::-1][:8]
    log("    largest: " + ", ".join(f"frame {int(P.frame_index[P.used[i]])} {A.rms[i]:.2f}" for i in worst))
    log("  jitter of the tail tip: median |displacement| of point 20 between consecutive analysis frames (both "
        f"without missing points, step <= {GAP_MS:g} ms), mm. Measured with the shapes drawn from the centred "
        "angles without any rotation (head at the origin, the frame's mean direction along +X): in the recorded "
        "frame's body frame both curves share the rotation by the recorded first segment, whose noise moves the "
        "tail tip of both by the same amount and hides any difference (ratio 1.00 there too).")
    recorded = angles_to_midline(P.centred, P.seg_length)
    hat = angles_to_midline(pca.reconstruct(pca.scores, cfg.q), P.seg_length)
    consecutive = (np.diff(P.used) == 1) & (np.diff(P.time_s[P.used]) * 1e3 <= GAP_MS)
    d_rec = np.linalg.norm(np.diff(recorded[:, -1], axis=0), axis=1)[consecutive]
    d_hat = np.linalg.norm(np.diff(hat[:, -1], axis=0), axis=1)[consecutive]
    pair_rest = (~inside[:-1] & ~inside[1:])[consecutive]
    for name, mask in (("all", np.ones(len(d_rec), bool)), ("rest", pair_rest), ("bouts", ~pair_rest)):
        log(f"    {name:<5}: recorded {np.median(d_rec[mask]):.4f}, q = {cfg.q} reconstruction {np.median(d_hat[mask]):.4f} "
            f"(ratio {np.median(d_hat[mask]) / np.median(d_rec[mask]):.2f}; {int(mask.sum())} pairs)")
    log(f"    reading: the q = {cfg.q} reconstruction does not reduce the frame-to-frame jitter of the tail tip.")
    log("  why: the jitter decomposed along the components. For consecutive clean frames, the change of the centred "
        "angles, d theta, is split into its parts along v_1, v_2, v_3 and the rest (the residual, components 4-20). "
        "Three shares per part (columns v_1, v_2, v_3, residual): of the summed squared change of all 20 angles; of "
        "the summed squared change of the last-segment angle theta_20 (the parts add up exactly, cross terms aside); "
        "and of the summed squared tail-tip displacement when that part alone is applied to the earlier frame "
        "(exact, through the midline with the earlier frame's segment length, as a share of the tail-tip motion "
        "driven by the whole angle change; the changes are too large between frames, up to about 1 rad on the last "
        "segments, for a linear approximation, so these parts do not add up to 100 %). The rest of the recorded "
        "motion comes from the change of body length (segment length) between the frames, which no angle component "
        "carries:")
    dtheta = np.diff(P.centred, axis=0)[consecutive]
    theta0 = P.centred[:-1][consecutive]
    ell = P.seg_length[:-1][consecutive]
    parts = [np.outer(dtheta @ pca.loadings[k], pca.loadings[k]) for k in range(3)]
    parts.append(dtheta - sum(parts))
    tip0 = angles_to_midline(theta0, ell)[:, -1]
    tip_moves = [angles_to_midline(theta0 + part, ell)[:, -1] - tip0 for part in parts]
    for name, mask in (("all", np.ones(len(dtheta), bool)), ("rest", pair_rest), ("bouts", ~pair_rest)):
        angle_share = [100 * (part[mask] ** 2).sum() / (dtheta[mask] ** 2).sum() for part in parts]
        last_share = [100 * (part[mask, -1] ** 2).sum() / (dtheta[mask, -1] ** 2).sum() for part in parts]
        exact = np.diff(recorded[:, -1], axis=0)[consecutive][mask]
        angles_only = (angles_to_midline(theta0 + dtheta, ell)[:, -1] - tip0)[mask]
        tip_share = [100 * (move[mask] ** 2).sum() / (angles_only ** 2).sum() for move in tip_moves]
        length_share = 100 * ((exact - angles_only) ** 2).sum() / (exact ** 2).sum()
        log(f"    {name:<5}: all angles " + ", ".join(f"{v:5.1f}" for v in angle_share) + " %; theta_20 "
            + ", ".join(f"{v:5.1f}" for v in last_share) + " %; tail tip " + ", ".join(f"{v:5.1f}" for v in tip_share)
            + f" % of the angle-driven motion; the change of body length between the frames carries {length_share:.1f} "
            "% of the recorded tail-tip motion")
    body = P.seg_length * N_SEGMENTS
    dlength = np.abs(np.diff(body))[consecutive]
    log("    Reading: more than half of the recorded frame-to-frame motion of the tail tip comes from the change of "
        f"the tracked body length between frames (median {np.median(dlength):.3f} mm, "
        f"{100 * np.median(dlength / body[:-1][consecutive]):.2f} % of the body length), a motion along the body "
        "that is not in the angles at all, so no number of components removes it (both curves are drawn with the "
        "frame's own segment length). Of the motion driven by the angles, most lies along v_1, the tail flick (about "
        "three quarters overall, more in bouts): tracking noise at the tail tip moves the last segments, which is "
        f"the shape of v_1, so a projection onto the first {cfg.q} components keeps it. Only the residual part is "
        "removed: about a third of the angle-driven motion at rest, a few per cent in bouts, hence the ratios close "
        "to 1 above.")
    log("")
    log("  --- glitch scan (table: L11_fish_pca_glitches.csv) ---")
    g = A.glitches
    usable = A.metrics["usable"]
    log(f"  {int(usable.sum())} frames scanned; {len(g)} events ({int(g.n_flagged.sum())} flagged frames): "
        + ", ".join(f"{t} {int((g.types.str.contains(t)).sum())}" for t in ("fold-back", "kink", "point jump", "length")))
    joints = g.kink_joint[g.max_kink_rad > cfg.kink_threshold_rad]
    log(f"  kinks by joint (between segments j and j + 1): " + ", ".join(f"j = {j}: {c}" for j, c in
                                                                         joints.value_counts().sort_index().items()))
    log(f"  events in bouts: {int(g.in_bout.sum())} of {len(g)}; with a missing frame within 10 frames: "
        f"{int((g.missing_within_10 > 0).sum())}")
    p99 = np.percentile(A.rms, 99)
    tail = tail_tip_events(g, cfg)
    detected = (g.q3_rms_mm > p99).to_numpy()
    in_event = np.zeros(len(P.time_s), bool)
    for a, b in zip(g.first_frame, g.last_frame):
        in_event[(P.frame_index >= a) & (P.frame_index <= b)] = True
    others = ~in_event[P.used]
    log(f"  detection at the 99th percentile of the q = {cfg.q} residual ({p99:.3f} mm; an event is detected when its "
        f"worst frame is above it): {int(detected.sum())} of {len(g)} events ({100 * detected.mean():.0f} %); "
        f"tail-tip flips {int(detected[tail].sum())} of {int(tail.sum())}, other {int(detected[~tail].sum())} of "
        f"{int((~tail).sum())}. Frames outside the events above the threshold: {int((A.rms[others] > p99).sum())} of "
        f"{int(others.sum())} ({100 * (A.rms[others] > p99).mean():.2f} %). Median residual over the events "
        f"{g.q3_rms_mm.median():.3f} mm (all frames {np.median(A.rms):.4f} mm)")
    flagged = np.zeros(len(P.time_s), bool)
    for a, b in zip(g.first_frame, g.last_frame):
        flagged[(P.frame_index >= a - 1) & (P.frame_index <= b + 1)] = True
    keep = ~flagged[P.used]
    clean_pca = fit_pca(P.centred[keep], sign_reference=TAIL_SEGMENT)
    log(f"  robustness: PCA without the {int((~keep).sum())} frames of the events (+- 1 frame): PVE 1-5 = "
        + ", ".join(f"{100 * v:.2f}" for v in clean_pca.pve[:5]) + " %; |cos| between the loadings v_1..v_3 with and "
        "without them: " + ", ".join(f"{abs(clean_pca.loadings[k] @ pca.loadings[k]):.4f}" for k in range(3)))
    window = (P.time_s[P.used] > 477.3) & (P.time_s[P.used] < 478.5)
    near = g[(g.time_s > 477.3) & (g.time_s < 478.5)]
    log(f"  477.3-478.5 s (the stretch flagged in B_report): {len(near)} events of the scan, "
        f"{int((A.rms[window] > p99).sum())} frames with a residual above the 99th percentile, "
        f"{int(P.missing[(P.time_s > 477.3) & (P.time_s < 478.5)].sum())} missing frames")
    for _, r in near.iterrows():
        log(f"    frames {r.first_frame}-{r.last_frame} (t = {r.time_s:.3f} s): {r.types}, kink {r.max_kink_rad:.2f} rad "
            f"at joint {r.kink_joint} (frames around: {r.kink_around_rad:.2f}), point jump {r.point_jump_mm:.2f} mm "
            f"(point {r.jump_point}), length deviation {r.max_length_dev:.3f}, q = {cfg.q} RMS {r.q3_rms_mm:.3f} mm, "
            f"missing within 10 frames {r.missing_within_10}")
    high = np.flatnonzero(window & (A.rms > p99))
    log("    frames above the 99th percentile: " + ", ".join(f"{int(P.frame_index[P.used[i]])} ({A.rms[i]:.2f})"
                                                           for i in high))
    log(f"  glitch figure  : {describe_frame(A, A.glitch_pos)}; "
        + (f"the single-frame event with the largest q = {cfg.q} residual, no missing frame and no gap within 10 frames"
           if cfg.glitch_frame is None else "set in the Config"))
    row = g[g.first_frame == int(P.frame_index[A.glitch_pos])]
    if len(row):
        r = row.iloc[0]
        log(f"    {r.types}: kink {r.max_kink_rad:.2f} rad at joint {r.kink_joint} (frames around: max "
            f"{r.kink_around_rad:.2f}), length deviation {r.max_length_dev:.3f}; q = {cfg.q} tail-tip error "
            f"{r.q3_tail_error_mm:.3f} mm, RMS {r.q3_rms_mm:.3f} mm")
    for pos in range(A.glitch_pos - cfg.glitch_half_window, A.glitch_pos + cfg.glitch_half_window + 1):
        recorded, hat = A.frame_shapes(pos, cfg.q)
        log(f"    frame {int(P.frame_index[pos])}: max point error {np.linalg.norm(hat - recorded, axis=1).max():.3f} mm, "
            f"scores / sqrt(lambda) " + ", ".join(f"{v:+.1f}" for v in A.z_all[pos] / np.sqrt(pca.eigenvalues[:3])))
    return log


def figure_report(spec: dict, A: Analysis, cfg: Config, warnings: list) -> str:
    figure = spec["figure"]
    lines = [f"=== L11 fish PCA: {build_stem(spec)} ===",
             f"  data           : n = {A.n} frames, p = {A.p}; PCA centred, not standardised; the whole analysis is in "
             "L11_fish_pca.txt"]
    if figure == "posture":
        row = A.row_of[A.posture_pos]
        lines += [f"  frame          : {describe_frame(A, A.posture_pos)} (posture_quantile {cfg.posture_quantile:g})",
                  f"  theta_j drawn  : j = {', '.join(map(str, cfg.angle_segments))}: "
                  + ", ".join(f"{(A.posture.centred[row] - A.posture.centred[row, 0])[j - 1]:+.3f}"
                              for j in cfg.angle_segments) + " rad (as drawn, first segment along +X)",
                  f"  per-frame mean : {A.posture.angles[row].mean():+.4f} rad (recorded body frame)"]
    elif figure == "pve_bars":
        lines += [*fish_pve_table(A.pca), "  drawn          : PVE_k bars only, all grey (no cumulative PVE, no q)"]
    elif figure == "pve":
        lines += [*fish_pve_table(A.pca), f"  q marked       : {cfg.q}"]
    elif figure == "error_vs_q":
        rms = A.rms_by_q()
        row = A.row_of[A.frame_pos]
        tail = np.r_[np.cumsum(A.pca.eigenvalues[::-1])[::-1], 0.0]          # MSE_q = sum_{k > q} lambda_k
        lines += [f"  error          : RMS distance over the 21 points between the recorded midline and its reconstruction "
                  "from q scores (q = 0: the mean posture), paired frame (fish/src/analysis.py paired_shapes), mm; "
                  f"body length L = {A.length:.4f} mm",
                  f"  y axis         : {'log' if error_uses_log(rms) else 'linear'} (median drops by a factor "
                  f"{np.median(rms[0]) / np.median(rms[-1]):.1f} from q = 0 to q = {cfg.error_q_max}; log above 20); "
                  f"band 10th-90th percentile; big dot q = {cfg.q}"
                  + ("; small black dots: the decomposition frame" if spec.get("show_frame") else ""),
                  "     q    mean  median    90th    99th (mm) |  mean median  90th  99th (% L) | frame "
                  f"{int(A.posture.frame_index[A.frame_pos])} RMS, max (mm) | MSE_q (rad^2)"]
        for q in range(cfg.error_q_max + 1):
            r = rms[q]
            st = [r.mean(), np.median(r), np.percentile(r, 90), np.percentile(r, 99)]
            if q > 0:
                recorded, hat = A.frame_shapes(A.frame_pos, q)
            else:                                                        # q = 0: the mean posture
                recorded, hat = paired_shapes(A.posture.centred[row], A.pca.mean, A.posture.seg_length[row])
            frame_max = np.linalg.norm(hat - recorded, axis=1).max()
            lines.append(f"    {q:2d}  " + "  ".join(f"{v:.4f}" for v in st) + "  | "
                         + " ".join(f"{100 * v / A.length:5.2f}" for v in st)
                         + f" | {r[row]:.4f}, {frame_max:.3f} | {tail[q]:.6f}")
    elif figure == "eigenfish":
        fixed = "" if cfg.eigenshape_amplitude is None else f", fixed by eigenshape_amplitude (the rule gives {A.rule_amplitude:.4f} rad)"
        lines += [f"  drawn          : mean + a v_{spec['mode']} only, a = {A.amplitude:.4f} rad{fixed}; no axes, no -a, no mean",
                  f"  v_{spec['mode']}            : " + " ".join(f"{v:+.3f}" for v in A.pca.loadings[spec['mode'] - 1])]
    elif figure in ("eigenshapes_rows", "eigenshapes_overlay", "loadings"):
        fixed = ("" if cfg.eigenshape_amplitude is None      # default text unchanged (the slides' reports)
                 else f"fixed by eigenshape_amplitude, the rule gives {A.rule_amplitude:.4f} rad; ")
        lines += [f"  modes shown    : 1..{spec['modes']}; amplitude a = {A.amplitude:.4f} rad ({fixed}solid +a, dashed -a)",
                  *[f"  v_{k + 1}            : " + " ".join(f"{v:+.3f}" for v in A.pca.loadings[k]) for k in range(3)]]
    elif figure == "decomposition":
        lines.append(f"  frame          : {describe_frame(A, A.frame_pos)}")
        if spec["layer"]:
            recorded, hat = A.frame_shapes(A.frame_pos, spec["layer"])
            lines.append(f"  q = {spec['layer']}          : max point error {np.linalg.norm(hat - recorded, axis=1).max():.3f} mm")
    elif figure == "residual":
        tail = tail_tip_events(A.glitches, cfg)
        lines.append(f"  q              : {cfg.q}; median RMS {np.median(A.rms):.4f} mm, 99th percentile "
                     f"{np.percentile(A.rms, 99):.4f} mm; bouts shaded: all {len(A.bouts)}; glitch events marked above "
                     f"the data: {int(tail.sum())} tail-tip flips, {int((~tail).sum())} other (L11_fish_pca_glitches.csv)")
    elif figure == "glitch":
        lines.append(f"  frames         : {describe_frame(A, A.glitch_pos)} and {cfg.glitch_half_window} on each side")
    elif figure == "bout_ring":
        b = A.bout
        lines.append(f"  bout           : frames {b.start_frame}-{b.end_frame}, {b.duration_ms:.0f} ms, {b.beats:.1f} beats, "
                     f"ring CV {b.ring_cv:.4f}; circle = the start of the ring part ({cfg.ring_skip_ms:g} ms); "
                     "colour = time (cmcrameri batlow)")
    lines.append(f"  figure         : PDF{', minimal' if cfg.minimal else ''}; cm per mm on shape axes: eigenshapes "
                 f"{cfg.mm_to_cm:g}, one frame {cfg.frame_mm_to_cm:g}, glitch {cfg.glitch_mm_to_cm:g}")
    lines.append("  figure warnings: " + ("; ".join(warnings) if warnings else "none"))
    return "\n".join(lines)


# ----------------------------------------------------------------------
# The animations (figure="animation")
# ----------------------------------------------------------------------
ANIMATIONS = ("real_vs_q3", "ring")       # the animations figure="animation" can make (Config.anim_kinds picks)
PAPER_RECORDED_FPS = 250.0              # nominal frame rate of the recording (data/fish_midline.npz fps)


# ----------------------------------------------------------------------
# The clip
# ----------------------------------------------------------------------
class Clip:
    """Frames of the clip: recorded and reconstructed midlines (paired frame), scores, times."""

    def __init__(self, cfg: Config):
        P = self.posture = load_posture()
        pca = self.pca = fit_posture_pca(P)
        bouts = detect_bouts(P, pca)
        rings = ring_table(P, pca, bouts, cfg.ring_min_duration_ms, cfg.ring_skip_ms)
        self.bout = choose_bout(rings, cfg.bout_start_frame)
        a, b = int(self.bout.start), int(self.bout.end)
        t = P.time_s
        self.positions = np.flatnonzero((t >= t[a] - cfg.anim_pad_ms / 1e3) & (t <= t[b] + cfg.anim_pad_ms / 1e3))
        self.t_ms = (t[self.positions] - t[a]) * 1e3                       # time since the bout start
        self.missing = P.missing[self.positions]
        row_of = np.full(len(t), -1)
        row_of[P.used] = np.arange(len(P.used))
        n = len(self.positions)
        self.recorded = np.full((n, 21, 2), np.nan)
        self.reconstruction = np.full((n, 21, 2), np.nan)
        for i, pos in enumerate(self.positions):
            if not self.missing[i]:
                row = row_of[pos]
                hat = pca.reconstruct(pca.scores[row], cfg.q)[0]
                self.recorded[i], self.reconstruction[i] = paired_shapes(P.centred[row], hat, P.seg_length[row])
        self.z = scores_all_frames(P, pca, 2)[self.positions]
        self.bout_z = scores_all_frames(P, pca, 2)[a:b + 1]
        still_pos, _ = quantile_frame(P, pca, self.bout, cfg.ring_skip_ms, cfg.anim_still_quantile)
        self.still_index = int(np.flatnonzero(self.positions == still_pos)[0])
        shapes = np.concatenate([self.recorded[~self.missing], self.reconstruction[~self.missing]]).reshape(-1, 2)
        lo = np.floor((shapes.min(axis=0) - 0.25) * 2) / 2
        hi = np.ceil((shapes.max(axis=0) + 0.25) * 2) / 2
        self.xlim, self.ylim = (lo[0], hi[0]), (lo[1], hi[1])
        self.gaps = int((np.diff(t[self.positions]) * 1e3 > 7.0).sum())


# ----------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------
def shape_panel(fig, size, left, bottom, clip: Clip, cfg: Config, title: str):
    w = (clip.xlim[1] - clip.xlim[0]) * cfg.anim_mm_to_cm
    h = (clip.ylim[1] - clip.ylim[0]) * cfg.anim_mm_to_cm
    ax = fig.add_axes((left / size[0], bottom / size[1], w / size[0], h / size[1]))
    ax.set_xlim(*clip.xlim)
    ax.set_ylim(*clip.ylim)
    hide_top_right_spines(ax)
    ax.set_xticks(np.arange(np.ceil(clip.xlim[0]), clip.xlim[1] + 1e-9, 1.0))
    ax.set_yticks(np.arange(np.ceil(clip.ylim[0]), clip.ylim[1] + 1e-9, 1.0))
    ax.set_xlabel("X (mm)")
    ax.set_title(title, fontsize=14, loc="left")
    line, = ax.plot([], [], color="black", lw=2.2, solid_capstyle="round")
    head, = ax.plot([], [], "o", color="black", ms=6)
    return ax, line, head, w, h


def build_animation(kind: str, clip: Clip, cfg: Config):
    """(figure, update(i)) for the animation kind; update draws frame i of the clip."""
    w_shape = (clip.xlim[1] - clip.xlim[0]) * cfg.anim_mm_to_cm
    h_shape = (clip.ylim[1] - clip.ylim[0]) * cfg.anim_mm_to_cm
    left, bottom, gap, top = 1.8, 1.6, 1.6, 1.2
    if kind == "real_vs_q3":
        size = (left + 2 * w_shape + gap + 0.4, bottom + h_shape + top)
        fig = new_figure_cm(*size)
        ax1, line1, head1, _, _ = shape_panel(fig, size, left, bottom, clip, cfg, "recorded")
        ax1.set_ylabel("Y (mm)")
        ax2, line2, head2, _, _ = shape_panel(fig, size, left + w_shape + gap, bottom, clip, cfg,
                                              f"reconstruction, $q$ = {cfg.q}")
        panels = [(line1, head1, clip.recorded), (line2, head2, clip.reconstruction)]
        extra = []
    else:
        plane = 7.0
        size = (left + w_shape + gap + 1.4 + plane + 0.4, bottom + max(h_shape, plane) + top)
        fig = new_figure_cm(*size)
        ax1, line1, head1, _, _ = shape_panel(fig, size, left, bottom + (max(h_shape, plane) - h_shape) / 2, clip, cfg,
                                              "recorded")
        ax1.set_ylabel("Y (mm)")
        ax2 = fig.add_axes(((left + w_shape + gap + 1.4) / size[0], bottom / size[1], plane / size[0], plane / size[1]))
        hide_top_right_spines(ax2)
        lim = np.ceil(np.nanmax(np.abs(clip.z)) * 4) / 4 + 0.1
        ax2.plot(clip.bout_z[:, 0], clip.bout_z[:, 1], color="#CCCCCC", lw=1.0, zorder=1)
        ax2.axhline(0, color="#E0E0E0", lw=0.6, zorder=0)
        ax2.axvline(0, color="#E0E0E0", lw=0.6, zorder=0)
        ax2.set_xlim(-lim, lim)
        ax2.set_ylim(-lim, lim)
        ax2.set_aspect("equal")
        ax2.set_xlabel("$z_1$ (rad)")
        ax2.set_ylabel("$z_2$ (rad)")
        trail, = ax2.plot([], [], color=PC_COLORS[0], lw=2.0, zorder=3)
        dot, = ax2.plot([], [], "o", color=PC_COLORS[0], ms=9, mec="black", mew=0.8, zorder=4)
        panels = [(line1, head1, clip.recorded)]
        extra = [trail, dot]
    stamp = fig.text(0.01, 0.98, "", ha="left", va="top", fontsize=13)
    fig.text(0.99, 0.98, f"{PAPER_RECORDED_FPS / cfg.anim_playback_fps:g}× slower", ha="right", va="top", fontsize=13)
    missing_text = fig.text(0.5, 0.98, "", ha="center", va="top", fontsize=13, color="#B2182B")

    def update(i: int):
        for line, head, shapes in panels:
            xy = shapes[i]
            line.set_data(xy[:, 0], xy[:, 1])
            head.set_data([xy[0, 0]], [xy[0, 1]])
        if extra:
            trail, dot = extra
            lo = max(0, i - cfg.anim_trail_frames)
            trail.set_data(clip.z[lo:i + 1, 0], clip.z[lo:i + 1, 1])
            dot.set_data([clip.z[i, 0]], [clip.z[i, 1]])
        stamp.set_text(f"t = {clip.t_ms[i]:+.0f} ms")
        missing_text.set_text("missing frame" if clip.missing[i] else "")
        return []

    return fig, update


def video_writer(cfg: Config) -> tuple:
    """(writer, extension, description): FFMpegWriter (H.264) if ffmpeg is available and wanted, else Pillow (GIF)."""
    has_ffmpeg = shutil.which("ffmpeg") is not None and animation.FFMpegWriter.isAvailable()
    if cfg.anim_video_format == "mp4" and not has_ffmpeg:
        raise SystemExit("anim_video_format = 'mp4' but ffmpeg is not available: install it or use 'gif'.")
    if cfg.anim_video_format in ("auto", "mp4") and has_ffmpeg:
        writer = animation.FFMpegWriter(fps=cfg.anim_playback_fps, codec="libx264",
                                        extra_args=["-preset", "veryfast", "-pix_fmt", "yuv420p"])
        return writer, "mp4", "MP4, H.264 (-preset veryfast), FFMpegWriter"
    return animation.PillowWriter(fps=cfg.anim_playback_fps), "gif", "GIF, Pillow (ffmpeg not available or gif chosen)"


def make_animation(cfg: Config) -> None:
    """The entry figure="animation": the animations of anim_kinds, a still of each and one report, L11_fish_anim.txt."""
    unknown = [kind for kind in cfg.anim_kinds if kind not in ANIMATIONS]
    if unknown:
        raise SystemExit(f"unknown animation(s) {unknown}: choose from {ANIMATIONS}")
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    clip = Clip(cfg)
    log = Report()
    log.rule("Lecture 11: fish animations (L11_fish_pca.py)")
    b = clip.bout
    log(f"  bout           : frames {b.start_frame}-{b.end_frame} ({b.duration_ms:.0f} ms, {b.beats:.1f} beats, ring CV "
        f"{b.ring_cv:.4f}; {'best ring' if cfg.bout_start_frame is None else 'set in the Config'})")
    log(f"  clip           : {len(clip.positions)} frames, {clip.t_ms[0]:+.1f} to {clip.t_ms[-1]:+.1f} ms from the bout "
        f"start (pad {cfg.anim_pad_ms:g} ms); {int(clip.missing.sum())} missing frames, {clip.gaps} time steps > 7 ms")
    log(f"  playback       : {cfg.anim_playback_fps:g} frames/s, one video frame per recorded frame "
        f"({PAPER_RECORDED_FPS / cfg.anim_playback_fps:g}x slower than the nominal {PAPER_RECORDED_FPS:g} frames/s); "
        f"duration {len(clip.positions) / cfg.anim_playback_fps:.1f} s")
    log(f"  axes           : X {clip.xlim[0]:g} to {clip.xlim[1]:g} mm, Y {clip.ylim[0]:g} to {clip.ylim[1]:g} mm, "
        f"{cfg.anim_mm_to_cm:g} cm per mm; dpi {cfg.anim_dpi}")
    log(f"  still frame    : frame {int(clip.posture.frame_index[clip.positions[clip.still_index]])} "
        f"(t = {clip.t_ms[clip.still_index]:+.1f} ms; quantile {cfg.anim_still_quantile:g}, as L11_fish_pca.py)")
    writer, extension, description = video_writer(cfg)
    log(f"  format         : {description}")
    for kind in cfg.anim_kinds:
        stem = f"L11_fish_anim_{kind}"
        fig, update = build_animation(kind, clip, cfg)
        if cfg.minimal:
            strip_text(fig)                     # the per-frame texts are removed too; update() then sets them unseen
        movie = animation.FuncAnimation(fig, update, frames=len(clip.positions), blit=False)
        path = cfg.out_dir / f"{stem}{'_minimal' if cfg.minimal else ''}.{extension}"
        movie.save(path, writer=writer, dpi=cfg.anim_dpi)
        log(f"  {path.name:<28}: {path.stat().st_size / 1e6:.2f} MB, "
            f"{int(round(fig.get_size_inches()[0] * cfg.anim_dpi))} x {int(round(fig.get_size_inches()[1] * cfg.anim_dpi))} px")
        plt.close(fig)
        fig, update = build_animation(kind, clip, cfg)
        update(clip.still_index)
        warnings = save_pdf(fig, cfg.out_dir, f"{stem}_still", minimal=cfg.minimal)
        log(f"  {stem}_still{'_minimal' if cfg.minimal else ''}.pdf: figure warnings: "
            + ("; ".join(warnings) if warnings else "none"))
    log.write(cfg.out_dir / "L11_fish_anim.txt")


# ----------------------------------------------------------------------
# The decomposition GIF (figure="decomposition_gif")
# ----------------------------------------------------------------------
def render_layer(A: Analysis, cfg: Config, layer: int, label: bool) -> tuple:
    """(RGB array, figure size in inches, dpi, pixel boxes of the fish and bar axes) of one minimal layer."""
    fig = figure_decomposition(A, cfg, layer)
    strip_text(fig)
    width_in, height_in = fig.get_size_inches()
    if label:
        dx, dy = (v / 2.54 for v in cfg.gif_label_offset_cm)
        fig.text(dx / width_in, 1 - dy / height_in, cfg.gif_labels[layer], ha="left", va="top",
                 fontsize=cfg.gif_label_fontsize)
    dpi = cfg.gif_width_px / width_in
    height_px = height_in * dpi
    boxes = []                                                    # (x0, x1, row0, row1) in image pixels
    for ax in fig.axes[:2]:
        x0, y0, x1, y1 = np.array(ax.get_position().extents) * [cfg.gif_width_px, height_px, cfg.gif_width_px, height_px]
        boxes.append((int(round(x0)), int(round(x1)), int(round(height_px - y1)), int(round(height_px - y0))))
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, facecolor="white", metadata={"Software": None})
    plt.close(fig)
    buffer.seek(0)
    return np.array(Image.open(buffer).convert("RGB")), (width_in, height_in), dpi, boxes


def dark_lines(rgb: np.ndarray, boxes: list) -> tuple:
    """(column of the left spine of the fish axes, row of the zero line of the score bars), found in the pixels:
    the darkest column near the left edge of the fish-axes box, and the darkest row of the bar-free strip at the
    left of the bar-axes box (x from 0.4 to 0.65, left of the first bar; the bars are drawn over the zero line)."""
    dark = rgb.sum(axis=2) < 3 * 80
    (fx0, fx1, fr0, fr1), (bx0, bx1, br0, br1) = boxes
    column = fx0 - 10 + int(np.argmax(dark[fr0:fr1, fx0 - 10:fx0 + 10].sum(axis=0)))
    sx0, sx1, margin = bx0 + 8, bx0 + int(0.25 / 3.2 * (bx1 - bx0)), 8
    row = br0 + margin + int(np.argmax(dark[br0 + margin:br1 - margin, sx0:sx1].sum(axis=1)))
    return column, row


def strip_identical(frames: list, boxes: list) -> bool:
    """True if the bar-free strip of the bar axes and the left spine of the fish axes are pixel-identical."""
    (fx0, fx1, fr0, fr1), (bx0, bx1, br0, br1) = boxes
    sx1 = bx0 + int(0.25 / 3.2 * (bx1 - bx0))
    parts = [(slice(br0, br1), slice(bx0 - 10, sx1)), (slice(fr0, fr1), slice(fx0 - 10, fx0 + 10))]
    return all(np.array_equal(f[r, c], frames[0][r, c]) for f in frames[1:] for r, c in parts)


def hex_rgb(color: str) -> list:
    return [int(color[i:i + 2], 16) for i in (1, 3, 5)]


def write_gif(frames: list, durations: tuple, path: Path) -> None:
    """Animated GIF, loop forever, one palette shared by all frames: the exact colours of the figure (white,
    black, PC_COLORS, PC_RECORDED_COLOR, PC_POINT_COLOR) plus an adaptive median-cut palette of the four frames
    for the anti-aliased shades; every pixel goes to its exactly nearest palette colour (Euclidean in RGB,
    computed here: Pillow's own palette mapping bins colours and sent white to a 252 grey), no dithering."""
    exact = [[255, 255, 255], [0, 0, 0]] + [hex_rgb(c) for c in (*PC_COLORS, PC_RECORDED_COLOR, PC_POINT_COLOR)]
    stack = np.concatenate(frames, axis=0)
    adaptive = Image.fromarray(stack).quantize(colors=256 - len(exact), method=Image.Quantize.MEDIANCUT,
                                               dither=Image.Dither.NONE)
    shades = np.array(adaptive.getpalette()[:3 * (256 - len(exact))]).reshape(-1, 3)
    palette = np.vstack([np.array(exact), shades]).astype(int)                     # (256, 3)
    colours, inverse = np.unique(stack.reshape(-1, 3), axis=0, return_inverse=True)
    nearest = np.argmin(((colours[:, None, :].astype(int) - palette[None]) ** 2).sum(axis=2), axis=1)
    indices = nearest[inverse.ravel()].astype(np.uint8).reshape(stack.shape[:2])
    images = []
    for part in np.split(indices, len(frames), axis=0):
        image = Image.fromarray(part, mode="P")
        image.putpalette(palette.astype(np.uint8).ravel().tolist())
        images.append(image)
    images[0].save(path, save_all=True, append_images=images[1:], duration=list(durations), loop=0,
                   optimize=False, disposal=1)


def make_decomposition_gif(A: Analysis, cfg: Config) -> None:
    """The entry figure="decomposition_gif": the GIFs of gif_variants and one report, L11_fish_decomposition_build.txt."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log = Report()
    log.rule("Lecture 11: fish decomposition GIF (L11_fish_pca.py)")
    log(f"  frame          : {int(A.posture.frame_index[A.frame_pos])} (the decomposition frame of L11_fish_pca.py)")
    stems = {"labelled": (True, "L11_fish_decomposition_build"), "nolabel": (False, "L11_fish_decomposition_build_nolabel")}
    for label, stem in (stems[v] for v in cfg.gif_variants):
        rendered = [render_layer(A, cfg, layer, label) for layer in range(4)]
        frames = [r[0] for r in rendered]
        shapes = {f.shape for f in frames}
        if len(shapes) != 1:
            raise SystemExit(f"{stem}: frames of different sizes {shapes}")
        positions = [dark_lines(f, r[3]) for f, r in zip(frames, rendered)]
        aligned = (len(set(positions)) == 1 and len({tuple(r[3]) for r in rendered}) == 1
                   and strip_identical(frames, rendered[0][3]))
        path = cfg.out_dir / f"{stem}.gif"
        write_gif(frames, cfg.gif_durations_ms, path)
        size_mb = path.stat().st_size / 1e6
        gif = Image.open(path)
        gif_rgb = np.array(gif.convert("RGB"))
        gif.seek(3)
        last = np.array(gif.convert("RGB")).reshape(-1, 3)
        found = [bool((last == np.array(hex_rgb(c))).all(axis=1).any()) for c in PC_COLORS]
        white = float((gif_rgb == 255).all(axis=2).mean())
        h, w = frames[0].shape[:2]
        log(f"  {path.name:<40}: {size_mb:.2f} MB{' (above ' + str(cfg.gif_max_mb) + ' MB)' if size_mb > cfg.gif_max_mb else ''}"
            f", {w} x {h} px (dpi {rendered[0][2]:.1f}, canvas {rendered[0][1][0] * 2.54:.2f} x "
            f"{rendered[0][1][1] * 2.54:.2f} cm), durations {', '.join(f'{d / 1000:g}' for d in cfg.gif_durations_ms)} s, "
            f"loop forever, label {'yes' if label else 'no'}")
        log(f"    alignment    : fish-axes left spine column / bar zero-line row per frame "
            + ", ".join(f"q{q} ({c}, {r})" for q, (c, r) in enumerate(positions)) + (" (same; axes boxes and the bar-free strip / spine pixels identical)" if aligned else " (DIFFER)"))
        log("    bar colours  : " + ", ".join(f"z_{k + 1} {c} ({'exact in the q = 3 frame' if ok else 'NOT found exactly'})"
                                          for k, (c, ok) in enumerate(zip(PC_COLORS, found)))
            + f"; first frame read back {gif_rgb.shape[1]} x {gif_rgb.shape[0]} px, {100 * white:.1f} % pure white")
    log.write(cfg.out_dir / "L11_fish_decomposition_build.txt")


def main(cfg: Config = CONFIG, figure_set: list = FIGURE_SET) -> None:
    apply_style()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    A = Analysis(cfg)
    analysis_report(A, cfg).write(cfg.out_dir / "L11_fish_pca.txt")
    A.rings.drop(columns=["start", "end", "clean"]).round(4).to_csv(cfg.out_dir / "L11_fish_pca_bouts.csv", index=False)
    A.glitches.to_csv(cfg.out_dir / "L11_fish_pca_glitches.csv", index=False)
    for spec in figure_set:
        settings = {k: v for k, v in spec.items() if k not in ("figure", "modes", "layer", "mode", "show_frame")}
        c = replace(cfg, **settings)
        if spec["figure"] == "animation":               # the clip has its own analysis (fish/src/analysis.py)
            make_animation(c)
            continue
        if any(k in settings for k in ("bout_start_frame", "decomposition_frame", "glitch_frame", "q", "posture_frame",
                                       "typical_quantile", "posture_quantile", "ring_skip_ms", "ring_min_duration_ms",
                                       "tip_displacement_fraction", "eigenshape_amplitude")):
            A_spec = Analysis(c)
        else:
            A_spec = A
        if spec["figure"] == "decomposition_gif":
            make_decomposition_gif(A_spec, c)
            continue
        extra = {k: spec[k] for k in ("modes", "layer", "mode", "show_frame") if k in spec}
        fig = FIGURES[spec["figure"]](A_spec, c, **extra)
        stem = build_stem(spec)
        warnings = save_pdf(fig, c.out_dir, stem, minimal=c.minimal)
        log = Report()
        log(figure_report(spec, A_spec, c, warnings))
        log.write(c.out_dir / f"{stem}{'_minimal' if c.minimal else ''}.txt")
    plt.show()


if __name__ == "__main__":
    main()
