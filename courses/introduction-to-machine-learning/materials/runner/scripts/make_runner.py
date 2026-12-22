"""
Data generator: write the simulated runner datasets to data/:

    runner_pace.csv        Lecture 2, pace vs. distance (12 train + 88 test)
    runner_pace_multi.csv  Lecture 3, pace vs. distance, weekly volume and
                           terrain (30 train + 100 test)

The generative model and both presets live in runner/src/generator.py; edit
PRESETS there to change a dataset. Each CSV stacks train and test rows, with
a leading "split" column.

Students should fit models using the regressor columns and pace_min_per_km
only; true_pace_min_per_km is the noise-free regression function, included
for the oracle's view (e.g. computing bias/variance against the true f,
which is unknown in practice).

Existing data files are never replaced silently: if a CSV already exists
and the generated one is identical, it is left untouched; if it differs, it
is only replaced with OVERWRITE_DATA = True below. Re-running this script is
therefore also a reproducibility check of the committed data.

For each dataset, a quick diagnostic plot is shown on screen (not saved).

No CLI: edit the settings below and re-run the script.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from pathlib import Path
import sys

import numpy as np
import matplotlib.pyplot as plt

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import write_text_if_changed  # noqa: E402
from common.plot_style import apply_style, figsize_cm, hide_top_right_spines  # noqa: E402
from runner.src.analysis import DATA_DIR, TERRAIN_COLORS  # noqa: E402
from runner.src.generator import (  # noqa: E402
    PRESETS, TERRAIN_LABELS, generate_splits, is_distance_only, to_csv_text, true_mean_pace, true_pace,
)

apply_style()   # course-wide font sizes (common/plot_style.py), before any figure

# ----------------------------------------------------------------------
# Settings — edit these values in place and re-run the script
# ----------------------------------------------------------------------
DATASETS = ["runner_pace", "runner_pace_multi"]   # keys of PRESETS; each writes data/<key>.csv
OVERWRITE_DATA = False                            # True: replace an existing CSV that differs

# Size (cm) of each dataset's on-screen diagnostic plot.
DIAGNOSTIC_FIGSIZE_CM = {
    "runner_pace": (20.0, 12.0),
    "runner_pace_multi": (24.0, 11.0),
}


# ----------------------------------------------------------------------
# Console summaries
# ----------------------------------------------------------------------
def print_means(datasets: dict) -> None:
    """Distance-only dataset: mean of x (distance) and of y (observed pace) per split."""
    for split, df in datasets.items():
        print(f"{split:>5}: mean x (distance) = {df['distance_km'].mean():.2f} km, "
              f"mean y (pace) = {df['pace_min_per_km'].mean():.2f} min/km")


def print_summary(datasets: dict, cfg) -> None:
    """Multi-regressor dataset: per-split trail share and realized
    weekly-vs-distance correlations, plus the true coefficients used to
    generate the data."""
    print("=== realized regressor statistics ===")
    for split, df in datasets.items():
        share_trail = df["is_trail"].mean()
        corr_log = np.corrcoef(df["weekly_km"], np.log(df["distance_km"]))[0, 1]
        corr_raw = np.corrcoef(df["weekly_km"], df["distance_km"])[0, 1]
        print(f"  {split:<5}  n = {len(df):<4}  trail share = {share_trail:.2f}"
              f"  corr(weekly, log d) = {corr_log:+.3f}  corr(weekly, d) = {corr_raw:+.3f}")
    print(f"  (target corr(weekly, log d) = volume_distance_corr = {cfg.volume_distance_corr:+.3f})")
    print()
    print("=== true coefficients ===")
    print(f"  {'k':<12}: {cfg.k:g} km/h,  gamma = {cfg.gamma:g}   (pace_true(d) = 60 / (k d^-gamma))")
    print(f"  {'beta_weekly':<12}: {cfg.beta_weekly:+.4f} min/km per weekly km  "
          f"({cfg.beta_weekly * 60:+.2f} sec/km), weekly_ref = {cfg.weekly_ref:g} km/week")
    print(f"  {'beta_trail':<12}: {cfg.beta_trail:+.4f} min/km  ({cfg.beta_trail * 60:+.2f} sec/km)")
    print(f"  {'noise':<12}: {cfg.noise_type}, sd = {cfg.noise_sd:g} min/km")
    print()


# ----------------------------------------------------------------------
# Diagnostic plots (on screen only)
# ----------------------------------------------------------------------
def plot_distance_only(datasets: dict, cfg, size_cm: tuple[float, float]) -> None:
    """Pace vs. distance: true curve, test (small grey) and train (big black) points."""
    d_grid = np.linspace(cfg.dist_min_km, cfg.dist_max_km, 500)
    fig, ax = plt.subplots(figsize=figsize_cm(*size_cm))
    hide_top_right_spines(ax)
    ax.plot(d_grid, true_pace(d_grid, cfg), color="lightgray", lw=2, zorder=1, label="true curve pace(d)")
    ax.scatter(datasets["test"]["distance_km"], datasets["test"]["pace_min_per_km"],
               color="gray", s=20, zorder=2, label="test")
    ax.scatter(datasets["train"]["distance_km"], datasets["train"]["pace_min_per_km"],
               color="black", s=90, linewidth=1.8, edgecolor="white", zorder=3, label="train")
    ax.set_xlabel("distance (km)")
    ax.set_ylabel("pace (min/km)")
    ax.set_title("Simulated runner pace vs. distance")
    ax.legend(frameon=False)
    fig.tight_layout()


def plot_multi(datasets: dict, cfg, size_cm: tuple[float, float]) -> None:
    """Pace vs. each continuous regressor, coloured by terrain; big dots =
    train, small dots = test."""
    colors_by_label = {TERRAIN_LABELS[t]: TERRAIN_COLORS[t] for t in (0, 1)}
    fig, (ax_d, ax_w) = plt.subplots(1, 2, sharey=True, figsize=figsize_cm(*size_cm))

    # Reference curve: the true power law at weekly_ref, on road.
    d_grid = np.linspace(cfg.dist_min_km, cfg.dist_max_km, 500)
    ax_d.plot(d_grid, true_mean_pace(d_grid, cfg.weekly_ref, 0, cfg), color="lightgray", lw=2,
              zorder=1, label="true curve (road, weekly_ref)")

    for ax, x_col, x_label in [(ax_d, "distance_km", "distance (km)"),
                               (ax_w, "weekly_km", "weekly volume (km/week)")]:
        hide_top_right_spines(ax)
        for terrain, color in colors_by_label.items():
            test = datasets["test"][datasets["test"]["terrain"] == terrain]
            train = datasets["train"][datasets["train"]["terrain"] == terrain]
            ax.scatter(test[x_col], test["pace_min_per_km"], color=color, alpha=0.5, s=20, zorder=2,
                       label=f"test ({terrain})")
            ax.scatter(train[x_col], train["pace_min_per_km"], color=color, s=90, linewidth=1.8,
                       edgecolor="white", zorder=3, label=f"train ({terrain})")
        ax.set_xlabel(x_label)

    ax_d.set_ylabel("pace (min/km)")
    ax_d.legend(frameon=False, fontsize="small")
    fig.suptitle("Simulated runner pace vs. distance and weekly volume")
    fig.tight_layout()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(datasets_to_write: list[str] = DATASETS, out_dir: Path = DATA_DIR,
         overwrite: bool = OVERWRITE_DATA) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in datasets_to_write:
        cfg = PRESETS[name]
        datasets = generate_splits(cfg)
        out_path = out_dir / f"{name}.csv"
        # Never silently replaces different data (common/data_io.py).
        write_text_if_changed(to_csv_text(datasets), out_path, overwrite,
                              f"{len(datasets['train'])} train + {len(datasets['test'])} test points")

        if is_distance_only(cfg):
            print_means(datasets)
            plot_distance_only(datasets, cfg, DIAGNOSTIC_FIGSIZE_CM[name])
        else:
            print()
            print_summary(datasets, cfg)
            plot_multi(datasets, cfg, DIAGNOSTIC_FIGSIZE_CM[name])
    plt.show()


if __name__ == "__main__":
    main()
