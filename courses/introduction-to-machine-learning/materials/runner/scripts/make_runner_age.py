"""
Data generator: write the simulated runner age dataset of Lecture 9 to
data/runner_age.csv (pace against age, 150 runners, no train/test split:
Lecture 9 uses cross-validation only).

Self-contained: the age model is used by no other module (the distance
model of Lectures 2-8 is runner/src/generator.py, untouched); only the
indices of the random streams come from runner/src/age.py, which the
Lecture 9 scripts share.

The model (every value is a default of the Config below).
    Ages of the race entrants, a mixture of three components: a share
    junior_share of juniors, uniform on [junior_age_min, junior_age_max];
    a share veteran_share of veterans, uniform on [veteran_age_min,
    veteran_age_max]; and the rest adults, adult_age_offset + Gamma(shape
    adult_gamma_shape, scale adult_gamma_scale) years. The veterans make
    the oldest ages visibly sparse but not empty. Ages are kept in
    [age_min, age_max] by REDRAWING: an adult age above age_max is drawn
    again (see the draw order), not truncated to age_max, so no runners
    pile up at the limit (the two uniform components lie inside it).
    Ages are continuous (not rounded): two runners never share an age, so
    there are no ties in x (a smoothing spline needs distinct x; the
    script checks it and stops otherwise).
    Pace: Y = f(age) + eps, eps ~ N(0, noise_sd^2), with the illustrative
    truth (the oracle's view, never drawn in Lecture 9)
        f(a) = p0 (1 + c_young exp(-(a - a_young) / tau_young)
                     + c_old exp((a - a_old) / tau_old)):
    a baseline pace p0, slower for the youngest (decaying with age) and
    for the oldest (growing with age).

Randomness: ONE generator, np.random.default_rng([random_seed, 9]),
random_seed = 19112026 (the lecture date). The order of the draws is part
of the dataset definition:
    1. component labels: n_runners uniforms u on [0, 1): junior if u <
       junior_share, veteran if junior_share <= u < junior_share +
       veteran_share, adult otherwise;
    2. ages per component: n_runners junior ages (uniform), then
       n_runners veteran ages (uniform), then n_runners adult ages
       (Gamma), the one of its component kept for each runner; then,
       while any kept adult age exceeds age_max, new Gamma draws for
       exactly those runners, in index order;
    3. noise: n_runners standard normals.
(The veteran component is there so that the data have more than a handful
of runners above 65.)
The stream is checked against the streams of the other runner scripts
(runner/src/selection.py seed_collisions, by generator state) and against
the folds of the Lecture 9 scripts ([random_seed, 9, 1]).

Output: data/runner_age.csv with the columns age_years, pace_min_per_km,
true_pace_min_per_km (the last one the oracle's view, unknown in practice:
the Lecture 9 scripts do not read it), and the report results/make_runner_age.txt
(settings, the truth at a few ages, the counts in the tails, ranges). An
existing CSV is never replaced silently: an identical one is left
untouched ("Unchanged"), a different one is replaced only with
OVERWRITE_DATA = True. A diagnostic plot is shown on screen (not saved).

No CLI: edit the settings below and re-run the script.

Notation: x = a the age (years), Y the pace (min/km), n = n_runners, f the
regression function. Code: age_years, pace_min_per_km.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report, write_text_if_changed  # noqa: E402
from common.plot_style import apply_style, figsize_cm, hide_top_right_spines  # noqa: E402
from runner.src.age import AGE_STREAM, FOLD_STREAM, L7_L8_SEED  # noqa: E402 (the stream indices, shared with the L9 scripts)
from runner.src.analysis import DATA_DIR, RESULTS_DIR, format_pace_mmss  # noqa: E402
from runner.src.selection import seed_collisions  # noqa: E402

# ----------------------------------------------------------------------
# Settings — edit these values in place and re-run the script
# ----------------------------------------------------------------------
OVERWRITE_DATA = False               # True: replace an existing CSV that differs


@dataclass
class Config:
    random_seed: int = 19112026      # the lecture date
    n_runners: int = 150             # n
    # Ages (years): a mixture of juniors, veterans and adults, kept in [age_min, age_max].
    junior_share: float = 0.12
    junior_age_min: float = 12.0
    junior_age_max: float = 22.0
    veteran_share: float = 0.10
    veteran_age_min: float = 60.0
    veteran_age_max: float = 80.0
    adult_age_offset: float = 18.0
    adult_gamma_shape: float = 4.0
    adult_gamma_scale: float = 6.0
    age_min: float = 12.0
    age_max: float = 80.0
    # Illustrative truth f(a), min/km (the oracle's view).
    base_pace: float = 5.0           # p0
    young_excess: float = 0.35       # c_young
    young_age: float = 12.0          # a_young
    young_scale: float = 4.0         # tau_young
    old_excess: float = 0.06         # c_old
    old_age: float = 50.0            # a_old
    old_scale: float = 12.0          # tau_old
    noise_sd: float = 0.5            # sigma, min/km
    # Report: the truth at these ages, and the tail counts.
    report_ages: tuple = (12, 15, 20, 30, 45, 60, 70, 80)
    diagnostic_figsize_cm: tuple = (20.0, 12.0)
    overwrite_data: bool = OVERWRITE_DATA
    data_path: Path = DATA_DIR / "runner_age.csv"
    out_dir: Path = RESULTS_DIR      # the report make_runner_age.txt


CONFIG = Config()


def true_pace(age: np.ndarray, cfg: Config) -> np.ndarray:
    """The illustrative truth f(a), min/km (see the module docstring)."""
    age = np.asarray(age, dtype=float)
    return cfg.base_pace * (1.0 + cfg.young_excess * np.exp(-(age - cfg.young_age) / cfg.young_scale)
                            + cfg.old_excess * np.exp((age - cfg.old_age) / cfg.old_scale))


def generate(cfg: Config) -> tuple:
    """
    (DataFrame, info): the dataset, in the order drawn, and what happened
    while drawing (number per component, of redrawn adult ages). The draw
    order is fixed (module docstring): labels, ages per component, noise.
    """
    rng = np.random.default_rng([cfg.random_seed, AGE_STREAM])
    n = cfg.n_runners
    u = rng.random(n)                                                               # 1. labels
    is_junior = u < cfg.junior_share
    is_veteran = (u >= cfg.junior_share) & (u < cfg.junior_share + cfg.veteran_share)
    is_adult = ~is_junior & ~is_veteran
    junior_age = rng.uniform(cfg.junior_age_min, cfg.junior_age_max, n)             # 2. ages per component
    veteran_age = rng.uniform(cfg.veteran_age_min, cfg.veteran_age_max, n)
    adult_age = cfg.adult_age_offset + rng.gamma(cfg.adult_gamma_shape, cfg.adult_gamma_scale, n)
    n_redrawn = 0
    while True:      # redraw the kept adult ages above age_max, in index order
        too_old = np.flatnonzero(is_adult & (adult_age > cfg.age_max))
        if len(too_old) == 0:
            break
        adult_age[too_old] = cfg.adult_age_offset + rng.gamma(cfg.adult_gamma_shape, cfg.adult_gamma_scale,
                                                              len(too_old))
        n_redrawn += len(too_old)
    age = np.where(is_junior, junior_age, np.where(is_veteran, veteran_age, adult_age))
    noise = rng.normal(0.0, cfg.noise_sd, n)                                        # 3. noise
    truth = true_pace(age, cfg)
    data = pd.DataFrame({"age_years": age, "pace_min_per_km": truth + noise, "true_pace_min_per_km": truth})
    if age.min() < cfg.age_min or age.max() > cfg.age_max:
        raise ValueError(f"ages outside [{cfg.age_min}, {cfg.age_max}]: check the mixture settings.")
    if len(np.unique(age)) != n:
        raise ValueError("two runners share an age (ties in x): the smoothing spline of Lecture 9 needs distinct ages.")
    return data, dict(n_juniors=int(is_junior.sum()), n_veterans=int(is_veteran.sum()),
                      n_adults=int(is_adult.sum()), n_redrawn=n_redrawn)


def stream_lines(cfg: Config) -> list:
    """The dataset's stream against the other runner streams and the L9 folds (by generator state)."""
    other_seed = L7_L8_SEED
    lines, ok = seed_collisions({"runner_age.csv": [[cfg.random_seed, AGE_STREAM]],
                                 "L9 folds of the age data": [[cfg.random_seed, AGE_STREAM, FOLD_STREAM]]},
                                other_seed)
    return [f"  against the streams of the L7 / L8 runner scripts (seed {other_seed}) and each other: "
            f"{'PASS' if ok else 'FAIL'}", *lines,
            "  (make_runner.py's presets use single-integer seeds, 24092026 and 29092026: other generators)"]


def format_report(data: pd.DataFrame, info: dict, cfg: Config) -> list:
    age, pace = data["age_years"].to_numpy(), data["pace_min_per_km"].to_numpy()
    lines = [
        "=== make_runner_age: the runner age dataset of Lecture 9 (pace against age) ===",
        f"  file           : data/{cfg.data_path.name}; columns {', '.join(data.columns)}",
        f"  n_runners      : {cfg.n_runners}",
        f"  random_seed    : {cfg.random_seed}; generator default_rng([{cfg.random_seed}, {AGE_STREAM}]); draw order: "
        f"labels, ages (junior, veteran, adult, redraws), noise",
        f"  ages           : {cfg.junior_share:g} juniors U[{cfg.junior_age_min:g}, {cfg.junior_age_max:g}], "
        f"{cfg.veteran_share:g} veterans U[{cfg.veteran_age_min:g}, {cfg.veteran_age_max:g}], the rest "
        f"{cfg.adult_age_offset:g} + Gamma(shape {cfg.adult_gamma_shape:g}, scale {cfg.adult_gamma_scale:g}); kept in "
        f"[{cfg.age_min:g}, {cfg.age_max:g}] by redrawing; continuous (not rounded)",
        f"  truth f(a)     : {cfg.base_pace:g} (1 + {cfg.young_excess:g} exp(-(a - {cfg.young_age:g}) / "
        f"{cfg.young_scale:g}) + {cfg.old_excess:g} exp((a - {cfg.old_age:g}) / {cfg.old_scale:g})) min/km "
        f"(ORACLE VIEW: the true f, unknown in practice)",
        f"  noise          : Gaussian, sd {cfg.noise_sd:g} min/km",
        "",
        "--- the truth at a few ages (plausibility) ---",
        *[f"  f({a:>2}) = {true_pace(a, cfg):6.3f} min/km  ({format_pace_mmss(float(true_pace(a, cfg)))})"
          for a in cfg.report_ages],
        f"  minimum of f : {format_pace_mmss(float(true_pace(age_of_minimum(cfg), cfg)))} at age "
        f"{age_of_minimum(cfg):.1f}",
        "",
        "--- what was drawn ---",
        f"  juniors (mixture component) : {info['n_juniors']} of {cfg.n_runners} "
        f"(expected {cfg.junior_share * cfg.n_runners:g})",
        f"  veterans (mixture component): {info['n_veterans']} of {cfg.n_runners} "
        f"(expected {cfg.veteran_share * cfg.n_runners:g})",
        f"  adults (mixture component)  : {info['n_adults']} of {cfg.n_runners}",
        f"  adult ages redrawn (> {cfg.age_max:g}) : {info['n_redrawn']}",
        f"  runners below 18 : {int((age < 18).sum())}",
        f"  runners below 22 : {int((age < 22).sum())}",
        f"  runners above 65 : {int((age > 65).sum())}",
        f"  runners above 70 : {int((age > 70).sum())}",
        f"  runners above 75 : {int((age > 75).sum())}",
        f"  age range  : {age.min():.2f} to {age.max():.2f} years (mean {age.mean():.2f}, median {np.median(age):.2f})",
        f"  the five oldest: " + ", ".join(f"{a:.1f}" for a in np.sort(age)[-5:]),
        f"  pace range : {pace.min():.3f} to {pace.max():.3f} min/km ({format_pace_mmss(pace.min())} to "
        f"{format_pace_mmss(pace.max())}); mean {pace.mean():.3f}",
        f"  ties in age: {cfg.n_runners - len(np.unique(age))} (the smallest gap between two ages is "
        f"{np.diff(np.sort(age)).min():.2e} years)",
        f"  realised noise: mean {np.mean(pace - data['true_pace_min_per_km']):+.4f}, sd "
        f"{np.std(pace - data['true_pace_min_per_km'], ddof=1):.4f} min/km",
        "",
        "--- random streams ---",
        *stream_lines(cfg),
    ]
    return lines


def age_of_minimum(cfg: Config) -> float:
    """The age at which f is smallest (on a 0.1-year grid over the age range)."""
    grid = np.arange(cfg.age_min, cfg.age_max + 0.05, 0.1)
    return float(grid[np.argmin(true_pace(grid, cfg))])


def plot_diagnostic(data: pd.DataFrame, cfg: Config) -> None:
    """Pace against age with the true curve (on screen only)."""
    fig, ax = plt.subplots(figsize=figsize_cm(*cfg.diagnostic_figsize_cm))
    hide_top_right_spines(ax)
    grid = np.linspace(cfg.age_min, cfg.age_max, 500)
    ax.plot(grid, true_pace(grid, cfg), color="lightgray", lw=2, zorder=1, label="true curve f(age)")
    ax.scatter(data["age_years"], data["pace_min_per_km"], color="black", s=40, linewidth=0.8, edgecolor="white",
               zorder=3, label="runners")
    ax.set_xlabel("age (years)")
    ax.set_ylabel("pace (min/km)")
    ax.set_title("Simulated runner pace vs. age")
    ax.legend(frameon=False)
    fig.tight_layout()


def main(cfg: Config = CONFIG) -> None:
    apply_style()
    data, info = generate(cfg)
    # Never silently replaces different data (common/data_io.py).
    write_text_if_changed(data.to_csv(index=False), cfg.data_path, cfg.overwrite_data,
                                    f"{len(data)} runners (age, pace)")
    log = Report()
    log("\n".join(format_report(data, info, cfg)))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / "make_runner_age.txt")
    plot_diagnostic(data, cfg)
    plt.show()


if __name__ == "__main__":
    main()
