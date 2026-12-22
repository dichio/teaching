"""
Shared module: load the Palmer Penguins data for the Lecture 5 (classification) scripts.

All penguins are kept with their real proportions (Adelie 151, Chinstrap
68, Gentoo 123 after cleaning), so the class priors are the real ones.
This is unlike the Lecture 2 data (scripts/make_penguins_chinstrap.py), which is
undersampled to a 1:1 balance.

The data are read from the local snapshot data/penguins_raw.csv, never
from the network: scripts/make_penguins_raw.py writes that snapshot
(see ../README.md for its source, download date and sha256).

Classes: each script picks 2 or 3 species with select_classes(), each
species being one class, k = 0, ..., K-1 in the order given. How to write
the class label symbolically (Y, G, t, ...) is not fixed in
docs/notations.md, so the code uses the column name `class_index` and the
species names only.

Lecture 9 (penguin sex): load_sex_data() keeps all three species, drops
the rows with a missing sex or a missing feature, and returns the
features, the label male = 1 / female = 0 and the species.

Synthetic noise features: check_features() also accepts columns noise_1,
noise_2, ... (N(0, 1) draws unrelated to the species) alongside the real
ones; no script of the course adds them.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

import warnings
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from common.data_io import file_sha256   # requires materials/ on sys.path, as every script sets

EXAMPLE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = EXAMPLE_DIR / "data"
RESULTS_DIR = EXAMPLE_DIR / "results"

# Raw snapshot of the upstream CSV, and the checksum of the version used for
# the slides (also recorded in ../README.md).
RAW_SOURCE_URL = (
    "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/"
    "main/inst/extdata/penguins.csv"
)
RAW_PATH = DATA_DIR / "penguins_raw.csv"
RAW_SHA256 = "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93"

SPECIES = ("Adelie", "Chinstrap", "Gentoo")

# A row is kept only if all four body measurements are present (this drops
# the same 2 rows whichever of the four is used; `sex` may still be missing).
# These are also the features a script can choose from.
MEASUREMENT_COLS = ("bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g")

# Column added by select_classes(): the class index k = 0, ..., K-1.
CLASS_COL = "class_index"

# Prefix of the synthetic pure-noise columns (Lecture 6 sweeps, removed; see the module docstring).
NOISE_FEATURE_PREFIX = "noise_"


def load_penguins(path: Path = RAW_PATH, verbose: bool = True) -> pd.DataFrame:
    """
    Read the raw snapshot and return the cleaned data, one row per penguin.

    Drops the rows with a missing value in any of MEASUREMENT_COLS
    (344 -> 342 rows) and resets the index; all original columns are kept.
    Warns if the snapshot's checksum is not the recorded one (e.g. after a
    new download). If verbose, prints the number of penguins per species,
    with their shares.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run scripts/make_penguins_raw.py first."
        )
    if file_sha256(path) != RAW_SHA256:
        warnings.warn(
            f"{path.name} does not match the recorded sha256 ({RAW_SHA256[:12]}...): "
            "the figures may differ from the slides."
        )

    raw = pd.read_csv(path)
    clean = raw.dropna(subset=list(MEASUREMENT_COLS)).reset_index(drop=True)

    if verbose:
        n = len(clean)
        print(f"=== penguins: n = {n} rows ({len(raw) - n} of {len(raw)} dropped "
              "for missing measurements) ===")
        print_class_counts(clean["species"], SPECIES)
    return clean


def print_class_counts(species: pd.Series, classes) -> None:
    """Print the count and share of each of `classes` in a column of species names."""
    n = len(species)
    for name in classes:
        count = int((species == name).sum())
        print(f"  {name:<10}: {count:>4}  ({count / n:.3f})")
    print()


def check_classes(classes) -> list:
    """Validate a list of 2 or 3 distinct species names and return it as a list."""
    classes = list(classes)
    unknown = [name for name in classes if name not in SPECIES]
    if unknown:
        raise ValueError(f"Unknown species {unknown}; choose from {list(SPECIES)}.")
    if len(set(classes)) != len(classes) or len(classes) not in (2, 3):
        raise ValueError(f"classes must be 2 or 3 distinct species, got {classes}.")
    return classes


def check_features(features) -> list:
    """
    Validate a list of measurement columns (any number; plotting limits it
    to 1 or 2). Synthetic columns noise_1, noise_2, ... are accepted too.
    """
    features = list(features)
    unknown = [col for col in features
               if col not in MEASUREMENT_COLS and not str(col).startswith(NOISE_FEATURE_PREFIX)]
    if unknown or not features or len(set(features)) != len(features):
        raise ValueError(f"features must be distinct columns from {list(MEASUREMENT_COLS)}, "
                         f"got {features}.")
    return features


def select_classes(df: pd.DataFrame, classes, verbose: bool = True) -> pd.DataFrame:
    """
    Keep only the penguins of the chosen species, one class per species.

    `classes` is a list of 2 or 3 species names; class k is classes[k]. The
    returned frame (fresh 0..n-1 index) has the extra integer column
    CLASS_COL holding k. If verbose, prints the class counts and shares
    (the empirical class priors).
    """
    classes = check_classes(classes)
    selected = df[df["species"].isin(classes)].reset_index(drop=True)
    selected[CLASS_COL] = selected["species"].map({name: k for k, name in enumerate(classes)})
    if verbose:
        print(f"=== classes: {', '.join(classes)} (n = {len(selected)}) ===")
        print_class_counts(selected["species"], classes)
    return selected


def split_train_test(df: pd.DataFrame, train_fraction: float, random_seed: int):
    """
    Random train/test split, stratified by species, so both parts keep the
    real class proportions.

    train_fraction in (0, 1] is the share of penguins used for training;
    train_fraction = 1.0 means fit on all the data: the test part is then
    None. Returns (train_df, test_df), each with a fresh 0..n-1 index. The
    same train_fraction and random_seed give the same split in every script.
    """
    if not 0.0 < train_fraction <= 1.0:
        raise ValueError(f"train_fraction must be in (0, 1], got {train_fraction}.")
    if train_fraction == 1.0:
        return df.reset_index(drop=True), None
    train_df, test_df = train_test_split(
        df, train_size=train_fraction, random_state=random_seed, stratify=df["species"],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# Lecture 9: the sex of the penguin, from two body measurements.
SEX_FEATURES = ("bill_length_mm", "body_mass_g")
SEX_LABELS = {"female": 0, "male": 1}


def load_sex_data(features=SEX_FEATURES, path: Path = RAW_PATH) -> tuple:
    """
    (X, labels, species) for Lecture 9: all three species of the cleaned
    snapshot (load_penguins()), the rows with a missing sex or a missing
    feature dropped (expect n = 333 with the default features), in file
    order. X is (n, p) in the original units, labels is 1 for male and 0
    for female, species the (n,) species names. The species is returned for
    plotting and reporting only; it is not a feature.
    """
    features = check_features(features)
    df = load_penguins(path, verbose=False).dropna(subset=["sex", *features]).reset_index(drop=True)
    unknown = sorted(set(df["sex"]) - set(SEX_LABELS))
    if unknown:
        raise ValueError(f"unexpected sex values {unknown} in {Path(path).name}.")
    return (df[list(features)].to_numpy(dtype=float), df["sex"].map(SEX_LABELS).to_numpy(dtype=int),
            df["species"].to_numpy(dtype=str))
