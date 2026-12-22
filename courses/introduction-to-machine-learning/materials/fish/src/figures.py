"""
Shared module (fish, Lecture 11): the analysis behind the fish figures and
the decomposition figure, used by scripts/L11_fish_pca.py (every PCA
figure and its reports, and the animated build of the decomposition
figure). Not a figure script.

    AnalysisConfig          the settings of the analysis (bout, frames,
                            glitch scan, eigenshape amplitude, q) and the
                            scale of the one-frame shape axes; the Config of
                            L11_fish_pca.py extends it
    Analysis(cfg)           everything the figures need, computed once:
                            data, PCA, bouts, the chosen bout and frames, the
                            amplitude, residuals, glitches (see
                            scripts/L11_fish_pca.py for the rules)
    shape_axes, shape_extent_cm, rounded_limits, plot_midline, mm_ticks
                            axes with exactly so many cm per mm of fish, the
                            midline drawing
    figure_decomposition(A, cfg, layer)
                            the recorded frame and its reconstruction with
                            q = layer components, the scores as bars
    decomposition_bars_layout(A, cfg)
                            the vertical layout of its score-bar panel (the
                            error_vs_q figure uses the same)

Randomness: none.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from common.plot_style import PC_COLORS, PC_RECORDED_COLOR, hide_top_right_spines, new_figure_cm
from fish.src.analysis import (
    GAP_MS, N_SEGMENTS, bout_mask, choose_bout, detect_bouts, fit_posture_pca, load_posture, paired_shapes,
    quantile_frame, reconstruction_errors, ring_table, scores_all_frames, shape_of,
)


@dataclass
class AnalysisConfig:
    q: int = 3                              # components kept (reconstruction, residual, glitch)
    bout_start_frame: int = 134631          # a bout with a round ring, chosen by eye; None: the best by the ring metric
    ring_min_duration_ms: float = 400.0     # bouts ranked for the ring: clean and at least this long
    ring_skip_ms: float = 100.0             # the ring is measured after this much of the bout
    decomposition_frame: int = None         # None: the frame of the bout at typical_quantile (rule in the docstring)
    typical_quantile: float = 0.9           # decomposition frame: |z_k| / sqrt(lambda_k) closest to this quantile
                                            # (0.9: the posture frame; 0.5 gives the median frame)
    posture_frame: int = None               # None: the frame of the bout at posture_quantile (a visible bend)
    posture_quantile: float = 0.9           # posture frame: as typical_quantile
    tip_displacement_fraction: float = 0.25  # eigenshape amplitude a: largest tail-tip displacement / body length
    eigenshape_amplitude: float = None      # None: a from tip_displacement_fraction (the slides); a number: a in rad
    error_q_max: int = 10                   # error_vs_q figure: q = 0..error_q_max
    glitch_frame: int = None                # None: the single-frame tracking error with the largest residual
    kink_threshold_rad: float = 1.5         # glitch scan: angle between adjacent segments
    foldback_threshold_rad: float = 2.5     # glitch scan: fold-back (swapped points)
    point_jump_mm: float = 0.3              # glitch scan: one point off its temporal midpoint
    length_threshold: float = 0.10          # glitch scan: relative deviation of the body length
    frame_mm_to_cm: float = 2.4             # posture and decomposition (one frame): cm per mm


# ----------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------
class Analysis:
    """Everything the figures need, computed once: data, PCA, bouts, choices, residuals, glitches."""

    def __init__(self, cfg: AnalysisConfig):
        self.cfg = cfg
        self.posture = P = load_posture()
        self.pca = fit_posture_pca(P)
        self.n, self.p = P.centred.shape
        self.length = float(P.seg_length.mean() * N_SEGMENTS)        # mean body length, mm
        self.ell = float(P.seg_length.mean())                        # mean segment length, mm
        self.z_all = scores_all_frames(P, self.pca, 3)
        self.bouts = detect_bouts(P, self.pca)
        self.in_bout = bout_mask(P, self.bouts)
        self.rings = ring_table(P, self.pca, self.bouts, cfg.ring_min_duration_ms, cfg.ring_skip_ms)
        self.bout = choose_bout(self.rings, cfg.bout_start_frame)
        self.row_of = np.full(len(P.time_s), -1)                     # position in 0..n_all-1 -> row of the PCA
        self.row_of[P.used] = np.arange(self.n)
        self.frame_pos, self.typical_target = self.choose_frame(cfg.decomposition_frame, cfg.typical_quantile)
        self.posture_pos, self.posture_target = self.choose_frame(cfg.posture_frame, cfg.posture_quantile)
        self.rule_amplitude = self.choose_amplitude()                  # the tip-displacement rule (the slides)
        self.amplitude = (self.rule_amplitude if cfg.eigenshape_amplitude is None
                          else float(cfg.eigenshape_amplitude))        # the amplitude drawn
        self.errors = reconstruction_errors(P, self.pca, cfg.q)       # (n, 21) mm
        self.rms = np.sqrt((self.errors ** 2).mean(axis=1))
        self.glitches, self.metrics = self.scan_glitches()
        self.glitch_pos = self.choose_glitch()

    # --- choices ---
    def choose_frame(self, frame: int, quantile: float) -> tuple:
        """(position in 0..n_all-1, target): the given frame, or fish/src/analysis.py quantile_frame()."""
        P = self.posture
        if frame is not None:
            pos = int(np.flatnonzero(P.frame_index == frame)[0])
            if P.missing[pos]:
                raise ValueError(f"frame {frame} has missing points.")
            return pos, None
        return quantile_frame(P, self.pca, self.bout, self.cfg.ring_skip_ms, quantile)

    def mode_curve(self, k: int, sign: float, amplitude: float) -> np.ndarray:
        """Midline of theta_bar + sign * amplitude * v_k, mean segment length, head-aligned."""
        return shape_of(self.pca.mean + sign * amplitude * self.pca.loadings[k], self.ell)

    def tip_displacement(self, amplitude: float) -> float:
        tip0 = shape_of(self.pca.mean, self.ell)[-1]
        return max(np.linalg.norm(self.mode_curve(k, s, amplitude)[-1] - tip0) for k in range(3) for s in (1, -1))

    def choose_amplitude(self) -> float:
        target = self.cfg.tip_displacement_fraction * self.length
        return float(brentq(lambda a: self.tip_displacement(a) - target, 1e-3, 3.0, xtol=1e-12))

    # --- glitches ---
    def scan_glitches(self) -> tuple:
        cfg, P = self.cfg, self.posture
        n_all = len(P.time_s)
        step_ok = np.r_[np.diff(P.time_s) * 1e3 <= GAP_MS, False]               # step from f to f + 1 is short
        usable = np.zeros(n_all, bool)                                            # f and both neighbours analysed
        usable[1:-1] = (~P.missing[1:-1] & ~P.missing[:-2] & ~P.missing[2:] & step_ok[:-2] & step_ok[1:-1])
        kink = np.full(n_all, np.nan)
        joint = np.zeros(n_all, int)
        turn = np.abs(np.diff(P.angles, axis=1))                                  # (n, 19) angle between segments
        kink[P.used], joint[P.used] = turn.max(axis=1), turn.argmax(axis=1) + 1   # joint j: between segments j, j+1
        m = P.midline
        dev = np.full((n_all, 21), np.nan)
        dev[1:-1] = np.linalg.norm(m[1:-1] - (m[:-2] + m[2:]) / 2, axis=2)        # distance to temporal midpoint
        neighbour = np.full_like(dev, np.nan)
        padded = np.pad(dev, ((0, 0), (1, 1)), constant_values=0.0)
        neighbour[:] = np.maximum(padded[:, :-2], padded[:, 2:])
        jump_ratio_ok = dev >= 3 * neighbour
        jump = np.where(jump_ratio_ok & (dev >= cfg.point_jump_mm), dev, 0.0)
        body = np.full(n_all, np.nan)
        body[P.used] = P.seg_length * N_SEGMENTS
        median = pd.Series(body).rolling(25, center=True, min_periods=5).median().to_numpy()
        length_dev = (body - median) / median
        flags = usable & ((kink > cfg.kink_threshold_rad) | (np.nan_to_num(jump).max(axis=1) > 0)
                          | (np.abs(length_dev) > cfg.length_threshold))
        positions = np.flatnonzero(flags)
        events, current = [], []
        for pos in positions:
            if current and pos - current[-1] >= 3:
                events.append(current)
                current = []
            current.append(pos)
        if current:
            events.append(current)
        step_ms = np.diff(P.time_s) * 1e3
        rows = []
        for ev in events:
            a, b = ev[0], ev[-1]
            k_ev = kink[ev]
            jmax = np.nan_to_num(jump[ev]).max(axis=1)
            types = []
            if np.nanmax(k_ev) > cfg.foldback_threshold_rad:
                types.append("fold-back")
            elif np.nanmax(k_ev) > cfg.kink_threshold_rad:
                types.append("kink")
            if jmax.max() > 0:
                types.append("point jump")
            if np.nanmax(np.abs(length_dev[ev])) > cfg.length_threshold:
                types.append("length")
            worst = ev[int(np.nanargmax(k_ev))]
            around = np.r_[kink[max(a - 2, 0):a], kink[b + 1:b + 3]]
            lo, hi = max(a - 10, 0), min(b + 11, n_all)
            jump_pos = ev[int(np.argmax(jmax))]
            row = self.row_of[worst]
            rows.append(dict(
                first_frame=int(P.frame_index[a]), last_frame=int(P.frame_index[b]), n_flagged=len(ev),
                time_s=round(float(P.time_s[a]), 4), types="+".join(types),
                max_kink_rad=round(float(np.nanmax(k_ev)), 3), kink_joint=int(joint[worst]),
                kink_around_rad=round(float(np.nanmax(around)), 3) if np.isfinite(around).any() else np.nan,
                point_jump_mm=round(float(jmax.max()), 3),
                jump_point=int(np.argmax(np.nan_to_num(jump[jump_pos]))) if jmax.max() > 0 else -1,
                max_length_dev=round(float(np.nanmax(np.abs(length_dev[ev]))), 3),
                missing_within_10=int(P.missing[lo:hi].sum()), gaps_within_10=int((step_ms[lo:hi - 1] > GAP_MS).sum()),
                in_bout=bool(self.in_bout[a:b + 1].any()),
                q3_tail_error_mm=round(float(self.errors[row, -1]), 3),
                q3_rms_mm=round(float(self.rms[row]), 3),
            ))
        table = pd.DataFrame(rows)
        table["isolation_rad"] = (table.max_kink_rad - table.kink_around_rad).round(3)
        metrics = dict(usable=usable, kink=kink, length_dev=length_dev)
        return table, metrics

    def choose_glitch(self) -> int:
        """Position of the glitch frame: given, or the single-frame event (far from gaps and NaN) with the largest
        q-component reconstruction error (the most visible one)."""
        P = self.posture
        if self.cfg.glitch_frame is not None:
            return int(np.flatnonzero(P.frame_index == self.cfg.glitch_frame)[0])
        g = self.glitches
        candidates = g[(g.n_flagged == 1) & (g.missing_within_10 == 0) & (g.gaps_within_10 == 0)]
        best = candidates.sort_values(["q3_rms_mm", "first_frame"], ascending=[False, True]).iloc[0]
        return int(np.flatnonzero(P.frame_index == best.first_frame)[0])

    # --- convenience ---
    def rms_by_q(self) -> np.ndarray:
        """(error_q_max + 1, n) RMS distance over the 21 points (mm) between each recorded midline and its
        reconstruction from the first q scores, q = 0..error_q_max (q = 0: the mean posture), drawn as the
        decomposition figure does (fish/src/analysis.py paired_shapes: the frame's own segment length, the
        recorded frame's rotation). Computed once, on first use."""
        if getattr(self, "_rms_by_q", None) is None:
            self._rms_by_q = np.array([np.sqrt((reconstruction_errors(self.posture, self.pca, q) ** 2).mean(axis=1))
                                       for q in range(self.cfg.error_q_max + 1)])
        return self._rms_by_q

    def frame_shapes(self, pos: int, q: int) -> tuple:
        """(recorded, reconstruction with q components) of the frame at position pos, paired frame."""
        row = self.row_of[pos]
        theta = self.posture.centred[row]
        hat = self.pca.reconstruct(self.pca.scores[row], q)[0] if q > 0 else theta
        return paired_shapes(theta, hat, self.posture.seg_length[row])


# ----------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------
def shape_axes(fig, fig_size_cm, left_cm, bottom_cm, xlim, ylim, mm_to_cm, frame=True):
    """Axes with exactly mm_to_cm cm per mm on both axes (equal aspect by construction)."""
    width, height = fig_size_cm
    w = (xlim[1] - xlim[0]) * mm_to_cm
    h = (ylim[1] - ylim[0]) * mm_to_cm
    ax = fig.add_axes((left_cm / width, bottom_cm / height, w / width, h / height))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    hide_top_right_spines(ax)
    if not frame:
        ax.axis("off")
    return ax


def shape_extent_cm(xlim, ylim, mm_to_cm) -> tuple:
    return (xlim[1] - xlim[0]) * mm_to_cm, (ylim[1] - ylim[0]) * mm_to_cm


def rounded_limits(points: np.ndarray, pad: float = 0.25, step: float = 0.5) -> tuple:
    """(xlim, ylim) covering points (..., 2) with a pad, rounded outwards to multiples of step (mm)."""
    pts = points.reshape(-1, 2)
    lo = np.floor((pts.min(axis=0) - pad) / step) * step
    hi = np.ceil((pts.max(axis=0) + pad) / step) * step
    return (lo[0], hi[0]), (lo[1], hi[1])


def plot_midline(ax, xy, color="black", lw=2.0, points=False, **kwargs):
    ax.plot(xy[:, 0], xy[:, 1], color=color, lw=lw, solid_capstyle="round", **kwargs)
    if points:
        ax.plot(xy[:, 0], xy[:, 1], "o", color=color, ms=4.5, mec="white", mew=0.6, zorder=5)
    ax.plot(xy[0, 0], xy[0, 1], "o", color=color, ms=5.5, zorder=6)                 # the head


def mm_ticks(ax, xlim, ylim, step=1.0):
    ax.set_xticks(np.arange(np.ceil(xlim[0]), xlim[1] + 1e-9, step))
    ax.set_yticks(np.arange(np.ceil(ylim[0]), ylim[1] + 1e-9, step))


# ----------------------------------------------------------------------
# The decomposition figure
# ----------------------------------------------------------------------
def decomposition_limits(A: Analysis) -> tuple:
    shapes = [A.frame_shapes(A.frame_pos, q)[1] for q in (1, 2, 3)] + [A.frame_shapes(A.frame_pos, 0)[0]]
    return rounded_limits(np.array(shapes), pad=0.3)


def figure_decomposition(A: Analysis, cfg: AnalysisConfig, layer: int):
    xlim, ylim = decomposition_limits(A)
    w, h = shape_extent_cm(xlim, ylim, cfg.frame_mm_to_cm)
    left, bottom, gap, bars_w, top = 2.0, 1.6, 2.6, 5.0, 1.0
    bars_h = max(h, 6.0)
    size = (left + w + gap + bars_w + 0.4, bottom + bars_h + top)
    fig = new_figure_cm(*size)
    ax = shape_axes(fig, size, left, bottom + (bars_h - h) / 2, xlim, ylim, cfg.frame_mm_to_cm)
    recorded, _ = A.frame_shapes(A.frame_pos, 0)
    ax.plot(recorded[:, 0], recorded[:, 1], color=PC_RECORDED_COLOR, lw=7, solid_capstyle="round", zorder=2)
    title = "recorded"
    if layer > 0:
        _, hat = A.frame_shapes(A.frame_pos, layer)
        plot_midline(ax, hat, color="black", lw=1.8, zorder=4)
        error = np.linalg.norm(hat - recorded, axis=1).max()
        title = f"$q$ = {layer}: max error {error:.2f} mm"
    ax.set_title(title, fontsize=13, loc="left")
    mm_ticks(ax, xlim, ylim)
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    ax2 = fig.add_axes(((left + w + gap) / size[0], bottom / size[1], bars_w / size[0], bars_h / size[1]))
    hide_top_right_spines(ax2)
    z = A.z_all[A.frame_pos] / np.sqrt(A.pca.eigenvalues[:3])
    ax2.axhline(0, color="black", lw=0.8)
    for k in range(layer):
        ax2.bar(k + 1, z[k], color=PC_COLORS[k], width=0.6, zorder=3)
    lim = max(2.0, np.ceil(np.abs(z).max() * 2) / 2 + 0.25)
    ax2.set_ylim(-lim, lim)
    ax2.set_xlim(0.4, 3.6)
    ax2.set_xticks([1, 2, 3])
    ax2.set_xticklabels(["$z_1$", "$z_2$", "$z_3$"])
    ax2.set_ylabel(r"score $z_k / \sqrt{\lambda_k}$")
    return fig


def decomposition_bars_layout(A: Analysis, cfg: AnalysisConfig) -> dict:
    """Vertical layout (cm) of the score-bar panel of figure_decomposition: bottom margin, panel height, top."""
    w, h = shape_extent_cm(*decomposition_limits(A), cfg.frame_mm_to_cm)
    return {"bottom": 1.6, "height": max(h, 6.0), "top": 1.0}
