"""
Helpers shared by the runner analysis scripts (L2_runner_fits.py,
L4_runner_ols.py, L3_joint_density.py, make_runner.py, L6_runner_knn.py,
and the L7/L8 scripts): folder paths,
data loading, metrics, pace formatting, figure size, and the plot styles
they have in common. (Report printing and saving are in
common/data_io.py.)

Requires materials/ on sys.path (every script in ../scripts adds it), for
common.plot_style.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from pathlib import Path

import numpy as np
import pandas as pd

from common import plot_style

# Example folders: materials/runner/{data,results}
RUNNER_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = RUNNER_DIR / "data"
RESULTS_DIR = RUNNER_DIR / "results"

Y_COL = "pace_min_per_km"
TRUE_Y_COL = "true_pace_min_per_km"

# Size of the 2D scatter, line and curve figures (cm), shared by every runner
# script so that figures line up on the slides: 12 x 8 cm, the size of the
# Lecture 2-4 figures and of the L7/L8 figures (common.plot_style
# L6_FIGSIZE_CM); the L6_runner_knn figure is 16 x 10 cm (its figsize_cm).
# The 3D figure (plot3d.py) and the 2D maps of L6_runner_knn_2d.py have their
# own sizes. PNG resolution for the figures also saved as .png.
FIGSIZE_CM = (12.0, 8.0)
PNG_DPI = 300

# Plot styling conventions shared by the runner scripts.
# Training points of the Lecture 2 figures (L2_runner_fits.py, and
# L6_runner_knn.py, which overlays them).
TRAIN_SCATTER_KWARGS = dict(color="black", s=90, edgecolor="white", linewidth=1.8, zorder=10)
TEST_SCATTER_KWARGS = dict(color="#929292", s=25, zorder=2)
TRUE_CURVE_KWARGS = dict(color="lightgray", lw=2, zorder=1)
# The 4th colour (spline 3) is Okabe-Ito sky blue, replacing a dark red that
# deuteranopes could not tell from the brown before it.
FIT_COLOR_CYCLE = ["#F1A226", "#2066A8", "#8B5E3C", "#56B4E9", "k"]
# Okabe-Ito blue / vermillion (colour-blind-safe), keyed by is_trail.
TERRAIN_COLORS = {0: "#0072B2", 1: "#D55E00"}


def new_figure(figsize_cm: tuple = None):
    """Create a (fig, ax) pair of figsize_cm (default FIGSIZE_CM), with the uninformative top/right spines removed."""
    return plot_style.new_figure(*(figsize_cm or FIGSIZE_CM))


def format_pace_mmss(value: float, _pos=None) -> str:
    """Tick formatter: decimal minutes/km (e.g. 4.5) -> "M:SS" (e.g. "4:30"),
    matching how runners actually read a pace watch rather than a decimal."""
    minutes = int(value)
    seconds = int(round((value - minutes) * 60))
    if seconds == 60:  # rounding can push :59.6 up to :60
        minutes, seconds = minutes + 1, 0
    return f"{minutes}:{seconds:02d}"


def load_data(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load a simulated runner dataset and split it into train/test DataFrames
    using the "split" column written by make_runner.py.
    """
    df = pd.read_csv(data_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    return train_df, test_df


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """MSE, RMSE, and R^2 for a set of predictions."""
    residuals = y_true - y_pred
    mse = float(np.mean(residuals ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return {"mse": mse, "rmse": rmse, "r2": r2}
