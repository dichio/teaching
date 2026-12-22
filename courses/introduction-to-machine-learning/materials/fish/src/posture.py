"""
Lecture 11 (fish eigenshapes, written for Lecture 10): shared module, not
a figure script. The two conversions between a midline in the (X, Y) plane
and its tangent angles, the posture representation of the lecture. Used by the slide scripts and by
the diagnostics of the extraction.

Conventions (docs/notations.md: n = number of frames):
    midline   array (..., 21, 2) of (X, Y) in mm, point 0 = head, point 20 =
              tail tip (the body frame of data/fish_midline.npz: head at the
              origin, tail towards +X).
    angles    array (..., 20): the angle of each of the 20 segments (from
              point k to point k + 1) with the X axis, in radians.
    The 20 segments of a recorded midline have equal length, so a midline is
    fixed by its 20 angles, its segment length and its head position.

tangent_angles: arctan2 of the segments, then unwrapped along the body
(head to tail) so that a strongly curled tail does not jump by 2 pi at
+-pi (it happens in 15 of the 29 883 frames of the extracted window).
centre_angles: subtracts the mean angle of each frame (the "per-frame
mean"): this removes the heading of the frame and leaves the shape.
angles_to_midline: integrates the angles with equal segment lengths,
head at the origin.
orient_head: DISPLAY convention only (never used before the PCA): rotates
each midline about the head so that its first segment points along +X.

Round trip (checked in the diagnostics, see README): angles -> midline
reproduces a recorded midline to the float rounding of the data when the
absolute angles and the frame's own segment length are used; with the mean
angle removed the midline comes back rotated by minus that mean angle.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import numpy as np


def tangent_angles(midline: np.ndarray) -> np.ndarray:
    """Angles (..., 20) of the segments of midline (..., 21, 2), unwrapped from head to tail."""
    segments = np.diff(midline, axis=-2)
    return np.unwrap(np.arctan2(segments[..., 1], segments[..., 0]), axis=-1)


def segment_length(midline: np.ndarray) -> np.ndarray:
    """Mean segment length (...,) of each midline, mm (body length / 20; the 20 segments are equal)."""
    return np.linalg.norm(np.diff(midline, axis=-2), axis=-1).mean(axis=-1)


def centre_angles(angles: np.ndarray) -> tuple:
    """(angles minus their per-frame mean, the mean (...,)): the shape without the heading."""
    mean = angles.mean(axis=-1)
    return angles - mean[..., None], mean


def angles_to_midline(angles: np.ndarray, length) -> np.ndarray:
    """
    Midline (..., 21, 2) with the head at the origin from angles (..., 20).
    length is the segment length in mm: a number, or an array (...,) with one
    value per frame. Point k + 1 = point k + length * (cos angle_k, sin angle_k).
    """
    steps = np.stack([np.cos(angles), np.sin(angles)], axis=-1) * np.asarray(length)[..., None, None]
    origin = np.zeros(angles.shape[:-1] + (1, 2))
    return np.concatenate([origin, np.cumsum(steps, axis=-2)], axis=-2)


def orient_head(midline: np.ndarray) -> np.ndarray:
    """
    Display convention: each midline (..., 21, 2) translated so that the head is at the origin and
    rotated about it so that its first segment (point 0 to point 1) points along +X. Lengths and
    shape are unchanged; only the heading of the drawing changes. Use it to compare shapes
    (eigenshapes, reconstructions) in one (X, Y) plane; it is not part of the PCA.
    """
    midline = midline - midline[..., :1, :]
    first = midline[..., 1, :]
    angle = -np.arctan2(first[..., 1], first[..., 0])[..., None]                  # rotation taking the first segment to +X
    cos, sin = np.cos(angle), np.sin(angle)
    x, y = midline[..., 0], midline[..., 1]
    return np.stack([cos * x - sin * y, sin * x + cos * y], axis=-1)
