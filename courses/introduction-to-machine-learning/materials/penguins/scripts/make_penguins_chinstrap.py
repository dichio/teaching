"""
Data generator: prepare the Lecture 2 classification data (L2_penguins.py, slides 15 and
37-43): a class-balanced Chinstrap-vs-other dataset from the real Palmer
Penguins data, for the demo contrasting a linear classifier with a more
flexible one (k-NN).

Writes data/penguins_chinstrap_train.csv (20 penguins) and
data/penguins_chinstrap_test.csv (116 penguins), columns bill_length_mm,
bill_depth_mm, is_chinstrap, species. An existing file with the same
content is left alone ("Unchanged"); one with different content is
replaced only with OVERWRITE_DATA = True (common/data_io.py), since the
upstream CSV can change. Shows a train/test check plot on screen (not
saved). Run: python materials/penguins/scripts/make_penguins_chinstrap.py
(downloads the upstream CSV; falls back to a local cache if offline).

Why this dataset needs preprocessing
-------------------------------------
The raw Palmer Penguins data has three species (Adelie, Gentoo, Chinstrap)
in unequal numbers, with Chinstrap being the smallest group. A classifier
trained on the raw class proportions could get suspiciously high accuracy
by just always predicting the majority class — which would defeat the
point of a demo about *decision boundaries*. So we:
  1. collapse the problem to binary (Chinstrap vs. everything else), and
  2. balance the classes by undersampling, so both classes start at 50/50
     and any interesting behavior in the fitted boundary is about the
     classifiers, not about class-imbalance artifacts.

Undersampling vs. oversampling
--------------------------------
We undersample the majority class (rather than oversampling the minority)
because with real, non-synthetic data, oversampling would mean duplicating
real penguins, which distorts local density in a way that specifically
misleads a k-NN classifier (a core model this dataset is meant to
demonstrate). Undersampling just discards data, which is safe here since
the majority classes still leave us with a comfortably usable sample size
after balancing.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Make materials/ importable (for common.plot_style, the shared cm-based
# figure helper), whatever the working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import write_text_if_changed  # noqa: E402
from common.plot_style import new_figure  # noqa: E402


# ----------------------------------------------------------------------
# CONFIG — edit these values to change how the dataset is built
# ----------------------------------------------------------------------
@dataclass
class Config:
    # Where to get the raw data: the real, upstream Palmer Penguins CSV,
    # with a local cache as a fallback if the network/URL isn't available.
    source_url: str = (
        "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/"
        "main/inst/extdata/penguins.csv"
    )
    local_cache_path: Path = Path(__file__).resolve().parent.parent / "data" / "penguins_raw_cache.csv"

    # Columns that must be non-missing for a row to be usable.
    required_cols: tuple = ("bill_length_mm", "bill_depth_mm", "species")

    # Which species becomes the positive (1) class; tunable in case this
    # dataset gets repurposed for a different species split later.
    positive_species: str = "Chinstrap"

    # Reproducibility: one seed drives both the undersampling draw and the
    # train/test split.
    random_seed: int = 24092026

    # Absolute training-set size (rest goes to test) — deliberately small,
    # matching the runner example's (runner/src/generator.py) small-train/large-test
    # design (runner_pace: n_train=12), so a flexible model's (here, k-NN's) local
    # instability is visible on this slide too. 20 keeps ~10 per class given
    # the data is balanced 1:1, without stratification becoming unstable.
    n_train: int = 20

    # Script lives in scripts/; outputs go to the sibling data/ folder.
    out_dir: Path = Path(__file__).resolve().parent.parent / "data"
    train_filename: str = "penguins_chinstrap_train.csv"
    test_filename: str = "penguins_chinstrap_test.csv"


CONFIG = Config()

# Set to True to replace existing CSVs whose content differs from the new
# split (the L2 figures would then no longer match the slides).
OVERWRITE_DATA = False


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
def load_data(cfg: Config) -> pd.DataFrame:
    """
    Load the raw Palmer Penguins data from the upstream URL, falling back to
    a local cache file if the download fails. Raises a clear error if
    neither source is available — we never silently substitute fake data.
    """
    try:
        df = pd.read_csv(cfg.source_url)
        print(f"Loaded raw data from {cfg.source_url}")
    except Exception as exc:
        if cfg.local_cache_path.exists():
            df = pd.read_csv(cfg.local_cache_path)
            print(f"Download failed ({exc}); loaded local cache {cfg.local_cache_path}")
        else:
            raise RuntimeError(
                f"Could not download {cfg.source_url} ({exc}), and no local "
                f"cache was found at {cfg.local_cache_path}. Save a copy of "
                f"the Palmer Penguins CSV there to run offline."
            ) from exc

    n_raw = len(df)
    df = df.dropna(subset=list(cfg.required_cols)).reset_index(drop=True)
    print(f"n raw = {n_raw}  ->  n after dropping missing {cfg.required_cols} = {len(df)}")
    return df


# ----------------------------------------------------------------------
# Labeling
# ----------------------------------------------------------------------
def make_binary_label(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Add an is_chinstrap column: 1 if species == cfg.positive_species, else 0."""
    df = df.copy()
    df["is_chinstrap"] = (df["species"] == cfg.positive_species).astype(int)
    return df


# ----------------------------------------------------------------------
# Balancing
# ----------------------------------------------------------------------
def undersample_majority(df: pd.DataFrame, label_col: str, random_seed: int) -> pd.DataFrame:
    """
    Downsample the majority class to exactly match the minority class count,
    so the returned DataFrame is perfectly class-balanced. See the module
    docstring for why undersampling (not oversampling) is used here.
    """
    counts = df[label_col].value_counts()
    minority_label, minority_n = counts.idxmin(), counts.min()
    majority_label = counts.idxmax()

    minority_df = df[df[label_col] == minority_label]
    majority_df = df[df[label_col] == majority_label].sample(
        n=minority_n, random_state=random_seed
    )

    balanced = pd.concat([minority_df, majority_df]).sample(
        frac=1, random_state=random_seed
    )  # shuffle so rows aren't grouped by class
    balanced = balanced.reset_index(drop=True)
    print(f"n after undersampling majority class to {minority_n} per class = {len(balanced)}")
    return balanced


# ----------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------
def train_test_split_balanced(
    df: pd.DataFrame, label_col: str, n_train: int, random_seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split df into a small, fixed-size train set (n_train rows total) and a
    large test set, stratified by label_col so the small training set stays
    class-balanced rather than risking an all-one-class draw.

    Small, fixed n_train (rather than a train/test fraction) matches
    the runner example's design (runner_pace: n_train=12): a small training set makes
    a flexible model's (here, k-NN's) local instability — how much the
    fitted boundary swings from draw to draw — visible on this slide too.
    """
    train_df, test_df = train_test_split(
        df, train_size=n_train, stratify=df[label_col], random_state=random_seed
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ----------------------------------------------------------------------
# Saving + diagnostics
# ----------------------------------------------------------------------
def save_outputs(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config, overwrite: bool = OVERWRITE_DATA) -> None:
    """Save the train/test CSVs (never silently replacing different data) and print class-balance diagnostics."""
    keep_cols = ["bill_length_mm", "bill_depth_mm", "is_chinstrap", "species"]
    train_out = train_df[keep_cols]
    test_out = test_df[keep_cols]

    train_path = cfg.out_dir / cfg.train_filename
    test_path = cfg.out_dir / cfg.test_filename
    write_text_if_changed(train_out.to_csv(index=False), train_path, overwrite, f"{len(train_out)} training penguins")
    write_text_if_changed(test_out.to_csv(index=False), test_path, overwrite, f"{len(test_out)} test penguins")

    print(f"n train = {len(train_out)}, n test = {len(test_out)}")
    print("train class counts:")
    print(train_out["is_chinstrap"].value_counts().sort_index().to_string())
    print("test class counts:")
    print(test_out["is_chinstrap"].value_counts().sort_index().to_string())


# ----------------------------------------------------------------------
# Check plot
# ----------------------------------------------------------------------
def make_check_plot(train_df: pd.DataFrame, test_df: pd.DataFrame, cfg: Config):
    """
    Plot bill_depth_mm vs. bill_length_mm, colored by is_chinstrap, with
    train points filled and test points hollow — a quick visual check that
    both splits cover the same two clusters in similar proportions.
    """
    fig, ax = new_figure()

    label_colors = {0: "tab:blue", 1: "tab:orange"}
    label_names = {0: "other", 1: cfg.positive_species}

    for label, color in label_colors.items():
        train_sub = train_df[train_df["is_chinstrap"] == label]
        test_sub = test_df[test_df["is_chinstrap"] == label]

        ax.scatter(
            train_sub["bill_length_mm"], train_sub["bill_depth_mm"],
            facecolor=color, edgecolor="white", linewidth=0.6, s=40, zorder=3,
            label=f"{label_names[label]} (train)",
        )
        ax.scatter(
            test_sub["bill_length_mm"], test_sub["bill_depth_mm"],
            facecolor="none", edgecolor=color, linewidth=1.2, s=40, zorder=2,
            label=f"{label_names[label]} (test)",
        )

    ax.set_xlabel("bill length (mm)")
    ax.set_ylabel("bill depth (mm)")
    ax.set_title(f"{cfg.positive_species} vs. other — train/test check")
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(cfg: Config = CONFIG):
    df = load_data(cfg)
    df = make_binary_label(df, cfg)
    balanced_df = undersample_majority(df, "is_chinstrap", cfg.random_seed)
    train_df, test_df = train_test_split_balanced(
        balanced_df, "is_chinstrap", cfg.n_train, cfg.random_seed
    )
    save_outputs(train_df, test_df, cfg)

    # On-screen check only (nothing is saved).
    make_check_plot(train_df, test_df, cfg)
    import matplotlib.pyplot as plt
    plt.show()


if __name__ == "__main__":
    main()
