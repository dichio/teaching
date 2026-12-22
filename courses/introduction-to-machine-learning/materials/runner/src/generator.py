"""
Shared module: data-generating process of the simulated runner datasets (Lectures 2 and 3).

One generator, two presets (see PRESETS below):

    "runner_pace"        Lecture 2: pace vs. distance only
    "runner_pace_multi"  Lecture 3: pace vs. distance, weekly volume and terrain

Generative model
----------------
Everything is expressed in pace space (min/km). Remember the sign
convention: pace is time per km, so FASTER = SMALLER number.

World-record running speed decays with race distance according to a power
law (Kennelly 1906; Riegel 1981):

    v(d) = k * d^(-gamma)

where v = average speed (km/h), d = race distance (km), k = speed at
d = 1 km (scale parameter) and gamma = small, positive "fatigue" exponent
(speed decreases slowly as distance grows). The datasets express this in
pace terms, the unit runners actually think in:

    pace_true(d) = 60 / v(d)        (true_pace() below)

so pace *increases* (runners slow down) as distance grows.

- "runner_pace" (distance only): observed pace = pace_true(d) + noise.
  The true regression function is pace_true(d).

- "runner_pace_multi" (distance, weekly volume, terrain):

      pace = pace_true(d)
             + beta_weekly * (weekly_km - weekly_ref)
             + beta_trail  * is_trail
             + noise

  weekly_km = weekly training volume (km/week): more training -> faster ->
  smaller pace, so beta_weekly is NEGATIVE (min/km per extra weekly km);
  weekly_ref is the reference volume at which this term vanishes.
  is_trail = 1 if the race is on trail, 0 if on road; trail is slower, so
  beta_trail is POSITIVE (min/km). The true regression function is the
  whole noise-free right-hand side (true_mean_pace() below); pace_true(d)
  alone is only its road, weekly_ref slice.

In both datasets the column true_pace_min_per_km holds the true regression
function of THAT dataset (the oracle's view: unknown in practice): pace_true(d) in
runner_pace.csv, the full conditional mean in runner_pace_multi.csv.

Sampling of the regressors
--------------------------
- distance: a two-component mixture of uniforms that oversamples the
  [dense_min_km, dense_max_km] sub-range of the full
  [dist_min_km, dist_max_km] range, mimicking the fact that most real-world
  race data clusters around common distances.
- terrain (multi only): Bernoulli with probability p_trail, independent of
  everything else.
- weekly_km (multi only): moderately correlated with log(distance) (people
  who race longer distances tend to train more). With z = standardized
  log(distance) and eps ~ N(0, 1) independent,

      weekly_km = weekly_mean + weekly_sd * (rho * z + sqrt(1 - rho^2) * eps)

  so that corr(weekly_km, log(distance)) = rho = volume_distance_corr
  (rho = 0 gives independent regressors). The result is clipped to
  [weekly_min, weekly_max], which slightly alters the realized correlation.
  z is standardized with a FIXED mean/sd, computed once from a large
  auxiliary sample of the distance sampler (with its own seeded RNG), so
  train and test use exactly the same mapping.

Reproducibility: the order of the random draws is part of the dataset
definition. Within one split it is distance, then (multi only) weekly_km and
terrain, then noise. The distance-only preset must NOT draw weekly_km or
terrain: those draws would shift the noise stream and change
runner_pace.csv.

This module is teaching material: every design choice is a tunable field of
Config, so the datasets can be regenerated with different noise
levels, sample sizes, correlations, etc. The script that writes the CSVs is
scripts/make_runner.py.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
# The two supported regressor sets. Any other set would introduce a new,
# never-validated order of random draws, so it is rejected.
DISTANCE_ONLY = ("distance",)
DISTANCE_WEEKLY_TRAIL = ("distance", "weekly", "trail")

TERRAIN_LABELS = {0: "road", 1: "trail"}


@dataclass
class Config:
    # Preset-specific fields (no defaults: every preset sets them)
    regressors: tuple       # DISTANCE_ONLY or DISTANCE_WEEKLY_TRAIL
    n_train: int            # sample sizes
    n_test: int
    random_seed: int        # train uses random_seed, test random_seed + 1, aux random_seed + 2

    # Power-law parameters: v(d) = k * d^(-gamma)
    k: float = 15.0          # speed (km/h) at d = 1 km
    gamma: float = 0.10      # fatigue exponent

    # Overall distance range to sample from (km)
    dist_min_km: float = 1.0
    dist_max_km: float = 42.0

    # Sub-range that should be oversampled (km)
    dense_min_km: float = 1.0
    dense_max_km: float = 10.0

    # Probability that a sampled distance falls inside the dense range
    # (must be in (0, 1); e.g. 0.8 means 80% of points land in
    # [dense_min_km, dense_max_km] even though it covers a small share
    # of the full [dist_min_km, dist_max_km] range)
    dense_weight: float = 0.5

    # Noise model (applied in pace space, i.e. min/km)
    noise_type: str = "additive"   # which noise function to use (see NOISE_FUNCS)
    noise_sd: float = 0.2          # standard deviation of the noise (min/km)

    # Weekly training volume regressor (km/week); used only with "weekly"
    weekly_mean: float = 40.0
    weekly_sd: float = 15.0
    weekly_min: float = 10.0            # clipping range
    weekly_max: float = 100.0
    volume_distance_corr: float = 0.3   # target corr(weekly_km, log(distance)); 0 = independent
    beta_weekly: float = -0.012         # min/km per extra weekly km (NEGATIVE: more training = faster)
    weekly_ref: float = 40.0            # weekly volume at which the weekly term is zero

    # Terrain regressor (categorical: road / trail); used only with "trail"
    p_trail: float = 0.4                # probability of a trail race
    beta_trail: float = 0.40            # min/km added on trail (POSITIVE: trail = slower)

    # Size of the auxiliary distance sample used to fix the standardization
    # of log(distance) (see _log_distance_standardization); "weekly" only
    n_aux_standardization: int = 1_000_000


# Presets, keyed by the stem of the CSV each one produces in data/.
PRESETS = {
    # Lecture 2: pace vs. distance
    "runner_pace": Config(
        regressors=DISTANCE_ONLY, n_train=12, n_test=88, random_seed=24092026,
    ),
    # Lecture 3: pace vs. distance, weekly volume and terrain
    "runner_pace_multi": Config(
        regressors=DISTANCE_WEEKLY_TRAIL, n_train=30, n_test=100, random_seed=29092026,
    ),
}


def is_distance_only(cfg: Config) -> bool:
    """True for the distance-only preset, False for distance + weekly + trail
    (raises ValueError for any other regressor set)."""
    regressors = tuple(cfg.regressors)
    if regressors == DISTANCE_ONLY:
        return True
    if regressors == DISTANCE_WEEKLY_TRAIL:
        return False
    raise ValueError(f"unsupported regressors {regressors}; use {DISTANCE_ONLY} or {DISTANCE_WEEKLY_TRAIL}")


# ----------------------------------------------------------------------
# Deterministic part of the model
# ----------------------------------------------------------------------
def true_speed(d: np.ndarray, cfg: Config) -> np.ndarray:
    """Deterministic power-law speed curve: v(d) = k * d^(-gamma), in km/h."""
    return cfg.k * np.power(d, -cfg.gamma)


def true_pace(d: np.ndarray, cfg: Config) -> np.ndarray:
    """
    Deterministic pace curve, in min/km: pace_true(d) = 60 / v(d).

    This is the true regression function of the distance-only dataset; in
    the multi-regressor dataset it is only the road, weekly_ref slice of the
    regression function (see true_mean_pace).
    """
    return 60.0 / true_speed(d, cfg)


def true_mean_pace(d: np.ndarray, weekly_km: np.ndarray, is_trail: np.ndarray, cfg: Config) -> np.ndarray:
    """
    True regression function of the multi-regressor dataset,
    E[pace | distance, weekly_km, terrain], in min/km:

        pace_true(d) + beta_weekly * (weekly_km - weekly_ref) + beta_trail * is_trail
    """
    return (
        true_pace(d, cfg)
        + cfg.beta_weekly * (np.asarray(weekly_km) - cfg.weekly_ref)
        + cfg.beta_trail * np.asarray(is_trail)
    )


# ----------------------------------------------------------------------
# Sampling the regressors
# ----------------------------------------------------------------------
def sample_distances(n: int, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """
    Draw n race distances with higher density inside [dense_min_km, dense_max_km].

    Implemented as a two-component mixture of uniform distributions:
    each draw falls in the dense sub-range with probability
    cfg.dense_weight, and uniformly over the full range otherwise.
    """
    in_dense = rng.random(n) < cfg.dense_weight
    dense_draws = rng.uniform(cfg.dense_min_km, cfg.dense_max_km, size=n)
    full_draws = rng.uniform(cfg.dist_min_km, cfg.dist_max_km, size=n)
    return np.where(in_dense, dense_draws, full_draws)


def _log_distance_standardization(cfg: Config) -> tuple[float, float]:
    """
    Fixed (mean, sd) of log(distance) under the distance sampler.

    Estimated once from a large auxiliary sample drawn with its own RNG
    (seeded from cfg.random_seed, but offset so it never coincides with the
    train/test streams). Using fixed values, rather than the mean/sd of each
    split, means train and test map log(distance) -> z identically.
    """
    rng_aux = np.random.default_rng(cfg.random_seed + 2)
    log_d = np.log(sample_distances(cfg.n_aux_standardization, cfg, rng_aux))
    return float(log_d.mean()), float(log_d.std())


def sample_weekly_km(
    d: np.ndarray, cfg: Config, rng: np.random.Generator, log_d_mean: float, log_d_sd: float
) -> np.ndarray:
    """
    Draw weekly training volume (km/week), correlated with log(distance).

    z = (log(d) - log_d_mean) / log_d_sd is standardized log-distance; mixing
    it with independent N(0, 1) noise eps as rho * z + sqrt(1 - rho^2) * eps
    gives a unit-variance variable with correlation rho to log(d), which is
    then rescaled to (weekly_mean, weekly_sd) and clipped to
    [weekly_min, weekly_max].
    """
    rho = cfg.volume_distance_corr
    z = (np.log(d) - log_d_mean) / log_d_sd
    eps = rng.standard_normal(d.shape)
    weekly = cfg.weekly_mean + cfg.weekly_sd * (rho * z + np.sqrt(1.0 - rho ** 2) * eps)
    return np.clip(weekly, cfg.weekly_min, cfg.weekly_max)


def sample_is_trail(n: int, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """Draw terrain indicators: 1 (trail) with probability p_trail, else 0 (road)."""
    return (rng.random(n) < cfg.p_trail).astype(int)


# ----------------------------------------------------------------------
# Noise
# ----------------------------------------------------------------------
def _additive_noise(mean_pace: np.ndarray, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """observed pace = mean_pace + N(0, noise_sd)."""
    return mean_pace + rng.normal(0.0, cfg.noise_sd, size=mean_pace.shape)


# Registry of pluggable noise functions, keyed by cfg.noise_type.
# To add e.g. multiplicative/log-normal noise, write a new function with
# the same signature (mean_pace, cfg, rng) -> observed_pace and register it here.
NOISE_FUNCS = {
    "additive": _additive_noise,
}


def add_noise(mean_pace: np.ndarray, cfg: Config, rng: np.random.Generator) -> np.ndarray:
    """Apply the noise function selected by cfg.noise_type."""
    return NOISE_FUNCS[cfg.noise_type](mean_pace, cfg, rng)


# ----------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------
def generate_dataset(
    n: int, cfg: Config, rng: np.random.Generator, log_d_stats: tuple[float, float] = None
) -> pd.DataFrame:
    """
    Generate n rows of one split.

    Distance-only preset: columns distance_km, pace_min_per_km,
    true_pace_min_per_km. Draws: distance, then noise.

    Multi-regressor preset: columns distance_km, weekly_km, terrain,
    is_trail, pace_min_per_km, true_pace_min_per_km. Draws: distance, then
    weekly_km, then terrain, then noise. log_d_stats = (mean, sd) of
    log(distance) from _log_distance_standardization() is required.
    """
    distance_km = sample_distances(n, cfg, rng)

    if is_distance_only(cfg):
        # No weekly/terrain draws here: they would shift the noise stream.
        mean_pace = true_pace(distance_km, cfg)
        pace_min_per_km = add_noise(mean_pace, cfg, rng)
        return pd.DataFrame({
            "distance_km": distance_km,
            "pace_min_per_km": pace_min_per_km,
            "true_pace_min_per_km": mean_pace,
        })

    log_d_mean, log_d_sd = log_d_stats
    weekly_km = sample_weekly_km(distance_km, cfg, rng, log_d_mean, log_d_sd)
    is_trail = sample_is_trail(n, cfg, rng)
    mean_pace = true_mean_pace(distance_km, weekly_km, is_trail, cfg)
    pace_min_per_km = add_noise(mean_pace, cfg, rng)
    return pd.DataFrame({
        "distance_km": distance_km,
        "weekly_km": weekly_km,
        "terrain": [TERRAIN_LABELS[t] for t in is_trail],
        "is_trail": is_trail,
        "pace_min_per_km": pace_min_per_km,
        "true_pace_min_per_km": mean_pace,
    })


def generate_splits(cfg: Config) -> dict[str, pd.DataFrame]:
    """
    Generate the train and test DataFrames for a given config.

    Separate RNGs (both seeded from cfg.random_seed) so train and test are
    independent samples that are still reproducible run-to-run. The
    log(distance) standardization (its own RNG, see
    _log_distance_standardization) is only computed when weekly_km is drawn.
    """
    log_d_stats = None if is_distance_only(cfg) else _log_distance_standardization(cfg)
    rng_train = np.random.default_rng(cfg.random_seed)
    rng_test = np.random.default_rng(cfg.random_seed + 1)
    return {
        "train": generate_dataset(cfg.n_train, cfg, rng_train, log_d_stats),
        "test": generate_dataset(cfg.n_test, cfg, rng_test, log_d_stats),
    }


def to_csv_text(datasets: dict[str, pd.DataFrame]) -> str:
    """
    Stack the splits into one table with a leading "split" column (train
    rows first) and render it as CSV text, exactly as written to data/.
    """
    stacked = []
    for split, df in datasets.items():
        df = df.copy()
        df.insert(0, "split", split)
        stacked.append(df)
    return pd.concat(stacked, ignore_index=True).to_csv(index=False)
