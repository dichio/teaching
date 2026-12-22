"""
Lecture 11 (fish eigenshapes): shared module, not a figure script. The
analysis steps common to scripts/L11_fish_pca.py (its animations use them
directly) and src/figures.py: load the posture data, fit the PCA, find the
swimming bouts and rank them by how ring-like their PC1-PC2 trajectory is.

    load_posture()       the frames without missing points, their centred
                         tangent angles (the PCA input), segment lengths,
                         times and frame indices
    fit_posture_pca()    common/pca.py fit_pca on the centred angles, not
                         standardised, sign: tail-segment loading positive
    detect_bouts()       the bouts of README.md ("Swimming bouts without
                         dropped frames"), recomputed from the PCA here
    ring_table()         for the clean bouts of at least min_duration_ms:
                         coefficient of variation of the PC1-PC2 radius after
                         the first skip_ms, number of beats
    choose_bout()        the bout of the ring table to show (default: the best)
    quantile_frame()     a frame of the ring part of a bout at a given quantile
                         of |z_k| / sqrt(lambda_k) (0.5: a typical frame)
    shape_of()           angles -> midline drawn in the body frame (head at the
                         origin, first segment along +X)
    paired_shapes()      a recorded midline and its reconstruction in ONE frame
                         (the recorded frame's body frame)
    reconstruction_errors()  point errors of the reconstructions, mm

Bouts (README.md): a frame is active when the standard deviation of the
PC1 score over 13 consecutive frames (centred window, at least 6 non-missing
values; 52 ms) exceeds 0.2 rad; active pieces closer than 60 ms are merged
and bouts shorter than 100 ms dropped. A bout is clean when it contains no
time step above 7 ms (dropped frames) and no missing frame. The README
table used the sign "largest loading positive" for PC1; the rolling
standard deviation does not depend on the sign, so the bouts are the same
(checked: 195 bouts, 154 clean). "PC1 peaks" (README) are the peaks above
0.3 of s * z_1, s the sign that makes the largest |loading| of v_1 positive,
at least 6 frames apart (scipy.signal.find_peaks).

Beats: one beat is one revolution of the PC1-PC2 trajectory about the
origin, so the number of beats of a stretch is |total change of the
unwrapped angle atan2(z_2, z_1)| / (2 pi).

Ring metric: over the frames of a clean bout from
skip_ms after its start to its end, the coefficient of variation (standard
deviation / mean) of the radius r = sqrt(z_1^2 + z_2^2); the smaller, the
closer to a ring.

Notation: theta_j the angle of segment j = 1..20 (head to tail), theta the
centred angle vector of a frame, z_k the k-th score (radians).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from common.pca import PCAResult, fit_pca
from fish.src.posture import angles_to_midline, centre_angles, orient_head, segment_length, tangent_angles

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = EXAMPLE_DIR / "data" / "fish_midline.npz"
RESULTS_DIR = EXAMPLE_DIR / "results"

N_SEGMENTS = 20
TAIL_SEGMENT = N_SEGMENTS - 1         # index of the tail segment (sign reference of the loadings)

# Bout detection (README.md), in frames and milliseconds.
ACTIVITY_WINDOW = 13
ACTIVITY_THRESHOLD = 0.2
MERGE_MS = 60.0
MIN_BOUT_MS = 100.0
GAP_MS = 7.0
PEAK_HEIGHT = 0.3
PEAK_DISTANCE = 6


@dataclass
class PostureData:
    """All n_all frames of the file, and the n frames without missing points used by the PCA."""
    midline: np.ndarray        # (n_all, 21, 2) body-frame midlines, mm (float64)
    time_s: np.ndarray         # (n_all,)
    frame_index: np.ndarray    # (n_all,)
    missing: np.ndarray        # (n_all,) bool
    used: np.ndarray           # (n,) positions (in 0..n_all-1) of the frames without missing points
    angles: np.ndarray         # (n, 20) tangent angles, unwrapped along the body
    centred: np.ndarray        # (n, 20) theta: angles minus their per-frame mean (the PCA input)
    seg_length: np.ndarray     # (n,) segment length of each frame, mm
    fps: float


def load_posture(path: Path = DATA_PATH) -> PostureData:
    data = np.load(path)
    midline = data["midline_body_mm"].astype(float)
    missing = data["missing"].astype(bool)
    used = np.flatnonzero(~missing)
    angles = tangent_angles(midline[used])
    centred, _ = centre_angles(angles)
    return PostureData(midline=midline, time_s=data["time_s"], frame_index=data["frame_index"], missing=missing,
                       used=used, angles=angles, centred=centred, seg_length=segment_length(midline[used]),
                       fps=float(data["fps"]))


def fit_posture_pca(posture: PostureData) -> PCAResult:
    """PCA of the centred angles: centred, not standardised (same unit; the tail really moves more)."""
    return fit_pca(posture.centred, standardise=False, sign_reference=TAIL_SEGMENT)


def scores_all_frames(posture: PostureData, pca: PCAResult, n_components: int = 3) -> np.ndarray:
    """(n_all, n_components) scores, NaN on the missing frames."""
    out = np.full((len(posture.time_s), n_components), np.nan)
    out[posture.used] = pca.scores[:, :n_components]
    return out


def readme_sign(pca: PCAResult) -> float:
    """The sign s that turns z_1 into the README's PC1 (largest |loading| of v_1 positive)."""
    return float(np.sign(pca.loadings[0, np.argmax(np.abs(pca.loadings[0]))]))


def count_beats(z1: np.ndarray, z2: np.ndarray) -> float:
    """Revolutions of the (z_1, z_2) trajectory about the origin: |unwrapped phase change| / (2 pi)."""
    phase = np.unwrap(np.arctan2(z2, z1))
    return float(abs(phase[-1] - phase[0]) / (2 * np.pi))


def detect_bouts(posture: PostureData, pca: PCAResult) -> pd.DataFrame:
    """One row per bout (README.md definition); positions are indices into the n_all frames."""
    z = scores_all_frames(posture, pca, 2)
    t = posture.time_s
    std = pd.Series(z[:, 0]).rolling(ACTIVITY_WINDOW, center=True, min_periods=ACTIVITY_WINDOW // 2).std().to_numpy()
    active = np.nan_to_num((std > ACTIVITY_THRESHOLD).astype(float)) > 0
    edges = np.diff(np.r_[0, active.astype(int), 0])
    pieces = []
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1):
        if pieces and (t[a] - t[pieces[-1][1]]) * 1e3 < MERGE_MS:
            pieces[-1][1] = b                    # merge with the previous piece
        else:
            pieces.append([a, b])
    step_ms = np.diff(t) * 1e3
    sign = readme_sign(pca)
    rows = []
    for a, b in pieces:
        duration = (t[b] - t[a]) * 1e3
        if duration < MIN_BOUT_MS:
            continue
        z1 = z[a:b + 1, 0]
        peaks, _ = find_peaks(np.nan_to_num(sign * z1), height=PEAK_HEIGHT, distance=PEAK_DISTANCE)
        rows.append(dict(start=a, end=b, start_frame=int(posture.frame_index[a]), end_frame=int(posture.frame_index[b]),
                         start_s=float(t[a]), end_s=float(t[b]), duration_ms=float(duration),
                         peak_abs_pc1=float(np.nanmax(np.abs(z1))), pc1_peaks=len(peaks),
                         n_gaps=int((step_ms[a:b] > GAP_MS).sum()), n_missing=int(posture.missing[a:b + 1].sum())))
    bouts = pd.DataFrame(rows)
    bouts["clean"] = (bouts.n_gaps == 0) & (bouts.n_missing == 0)
    return bouts


def ring_table(posture: PostureData, pca: PCAResult, bouts: pd.DataFrame, min_duration_ms: float = 400.0,
               skip_ms: float = 100.0) -> pd.DataFrame:
    """Clean bouts of at least min_duration_ms, with the ring metric and the beats, best ring first."""
    z = scores_all_frames(posture, pca, 2)
    t = posture.time_s
    rows = []
    for _, bout in bouts[bouts.clean & (bouts.duration_ms >= min_duration_ms)].iterrows():
        a, b = int(bout.start), int(bout.end)
        ring = np.arange(a, b + 1)[t[a:b + 1] >= t[a] + skip_ms / 1e3]
        radius = np.hypot(z[ring, 0], z[ring, 1])
        rows.append(dict(**bout.to_dict(), ring_cv=float(radius.std() / radius.mean()),
                         ring_mean_radius=float(radius.mean()), beats=count_beats(z[a:b + 1, 0], z[a:b + 1, 1]),
                         ring_beats=count_beats(z[ring, 0], z[ring, 1])))
    return pd.DataFrame(rows).sort_values("ring_cv").reset_index(drop=True)


def shape_of(angles: np.ndarray, length) -> np.ndarray:
    """Midline(s) (..., 21, 2) of angle vector(s) (..., 20): head at the origin, first segment along +X."""
    return orient_head(angles_to_midline(angles, length))


def paired_shapes(theta: np.ndarray, theta_hat: np.ndarray, length) -> tuple:
    """
    (recorded, reconstruction) midlines (..., 21, 2) drawn in ONE frame: the recorded frame's body frame
    (head at the origin, recorded first segment along +X), the reconstruction rotated by the SAME angle.
    So the two differ only by their shapes (the PCA ignores the frame's mean angle, which both share), and
    the point errors are those of the angle-space reconstruction; rotating each curve to its own first
    segment would add the error of the first reconstructed segment, amplified along the body.
    """
    recorded = angles_to_midline(theta - theta[..., :1], length)
    reconstruction = angles_to_midline(theta_hat - theta[..., :1], length)
    return recorded, reconstruction


def reconstruction_errors(posture: PostureData, pca: PCAResult, q: int) -> np.ndarray:
    """(n, 21) point errors in mm between each recorded midline and its reconstruction with q components."""
    recorded, reconstruction = paired_shapes(posture.centred, pca.reconstruct(pca.scores, q), posture.seg_length)
    return np.linalg.norm(recorded - reconstruction, axis=-1)


def choose_bout(rings: pd.DataFrame, start_frame: int = None) -> pd.Series:
    """The bout of the ring table starting at start_frame, or (None) the best ring (smallest ring_cv)."""
    if start_frame is None:
        return rings.iloc[0]
    match = rings[rings.start_frame == start_frame]
    if match.empty:
        raise ValueError(f"no clean bout of the ring table starts at frame {start_frame}: "
                         f"choose one of {rings.start_frame.tolist()}")
    return match.iloc[0]


def ring_positions(posture: PostureData, bout: pd.Series, skip_ms: float) -> np.ndarray:
    """Positions (0..n_all-1) of the ring part of a bout: from skip_ms after its start to its end."""
    a, b = int(bout.start), int(bout.end)
    t = posture.time_s
    return np.arange(a, b + 1)[t[a:b + 1] >= t[a] + skip_ms / 1e3]


def quantile_frame(posture: PostureData, pca: PCAResult, bout: pd.Series, skip_ms: float, quantile: float) -> tuple:
    """
    (position, target): the frame of the ring part of the bout whose |z_k| / sqrt(lambda_k), k = 1..3, are
    closest (Euclidean) to their quantile over the ring part (the target). quantile 0.5: a typical frame.
    """
    ring = ring_positions(posture, bout, skip_ms)
    s = np.abs(scores_all_frames(posture, pca, 3)[ring]) / np.sqrt(pca.eigenvalues[:3])
    target = np.quantile(s, quantile, axis=0)
    return int(ring[np.argmin(np.linalg.norm(s - target, axis=1))]), target


def bout_mask(posture: PostureData, bouts: pd.DataFrame) -> np.ndarray:
    """(n_all,) True inside any bout (clean or not)."""
    inside = np.zeros(len(posture.time_s), bool)
    for a, b in zip(bouts.start, bouts.end):
        inside[a:b + 1] = True
    return inside
