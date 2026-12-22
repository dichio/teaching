"""
Data generator of the AI-text detector example (Lecture 6).

Write the illustrative essay dataset of the AI-text detector example
to data/essays.csv: n = 1000, columns essay_id,
ai_written, detector_score, detector_logodds.

ILLUSTRATIVE ONLY: synthetic data from the model of src/model.py
(MODEL), not the scores of any real detector.

Columns:
    detector_score    the detector output x in (0, 1): logistic of the
                      log-odds, i.e. the probability of AI-written under
                      EQUAL priors (balanced training data). It is NOT the
                      probability that an essay is AI-written in this
                      population (base rate 5%);
    detector_logodds  the log-odds l = log-likelihood ratio, the argument
                      of logistic: score_separation z / score_std^2 -
                      score_separation^2 / (2 score_std^2), with z the
                      latent Gaussian score (not stored).

Class counts are FIXED, not Bernoulli draws: exactly
round(base_rate n) = 50 essays are AI-written (ai_written = 1), so the
realised base rate is exactly 5% and the realised sensitivity and
specificity differ from the model's only through the noise.

RNG call order (part of the dataset definition: do not reorder, or the
CSV changes), np.random.default_rng(random_seed):
    1. rng.permutation(labels)      order of the 50 ones and 950 zeros
    2. rng.standard_normal(n)       noise e, one per essay
Latent score z = mean of the essay's class + score_std e (0 for
human-written, score_separation for AI-written). Then, with no further
randomness, l = log-odds of z and x = logistic(l)
(DetectorModel.simulate_logodds()). Both columns are rounded to 8
decimals, in the CSV and in the summary alike.

Existing data files are never replaced silently: if the CSV already
exists and the generated one is identical, it is left untouched
("Unchanged"); if it differs, it is only replaced with OVERWRITE_DATA =
True below. Rerunning the script is therefore a reproducibility check of
the data.

Output: the CSV, and results/essays_summary.txt (also printed): the
generating parameters, the operating threshold, and what is computed from
the data: score range, realised base rate, sensitivity and specificity at
the operating threshold. No figure.

No CLI: edit the settings below and rerun the script.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make materials/ importable (for ai_detector/src/), whatever the working
# directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import write_text_if_changed  # noqa: E402
from ai_detector.src.metrics import confusion_counts, sensitivity, specificity  # noqa: E402
from ai_detector.src.model import (  # noqa: E402
    ESSAYS_CSV, LOGODDS_COL, MODEL, RESULTS_DIR, SCORE_COL, DetectorModel, format_threshold, logistic,
)

# ----------------------------------------------------------------------
# Settings — edit these values in place and rerun the script
# ----------------------------------------------------------------------
N_ESSAYS = 1000           # essays in the dataset
RANDOM_SEED = 20102026
DECIMALS = 8                # rounding of detector_score and detector_logodds
OVERWRITE_DATA = False      # True: replace an existing CSV that differs
SUMMARY_PATH = RESULTS_DIR / "essays_summary.txt"


# ----------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------
def fixed_labels(n_essays: int, model: DetectorModel) -> np.ndarray:
    """round(base_rate n) ones (AI-written) followed by zeros, before shuffling."""
    n_ai = int(round(model.base_rate * n_essays))
    return np.concatenate([np.ones(n_ai, dtype=int), np.zeros(n_essays - n_ai, dtype=int)])


def generate_essays(n_essays: int, random_seed: int, model: DetectorModel) -> pd.DataFrame:
    """The dataset (RNG calls: permutation, standard_normal)."""
    rng = np.random.default_rng(random_seed)
    ai_written = rng.permutation(fixed_labels(n_essays, model))
    noise = rng.standard_normal(n_essays)
    logodds = model.simulate_logodds(ai_written, noise)
    return pd.DataFrame({
        "essay_id": np.arange(1, n_essays + 1),
        "ai_written": ai_written,
        SCORE_COL: np.round(logistic(logodds), DECIMALS),
        LOGODDS_COL: np.round(logodds, DECIMALS),
    })


def to_csv_text(df: pd.DataFrame) -> str:
    """The CSV as text, with a fixed float format and line ending (byte-stable)."""
    return df.to_csv(index=False, float_format=f"%.{DECIMALS}f", lineterminator="\n")


# ----------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------
def format_model(model: DetectorModel) -> list:
    """The generating parameters (settings, like the seed) and the operating threshold."""
    return [
        f"  model (src/model.py): base_rate = {model.base_rate:g}, sensitivity = {model.sensitivity:g}, "
        f"specificity = {model.specificity:g}, score_std = {model.score_std:g}",
        format_threshold("operating threshold", model.logodds_threshold),
    ]


def summarise(df: pd.DataFrame, model: DetectorModel) -> list:
    """Score range, realised base rate, sensitivity and specificity at the threshold (lines)."""
    counts = confusion_counts(df["ai_written"], df[LOGODDS_COL], model.logodds_threshold)
    return [
        f"    detector_score range: {df[SCORE_COL].min():.8f} to {df[SCORE_COL].max():.8f} "
        f"(log-odds {df[LOGODDS_COL].min():.3f} to {df[LOGODDS_COL].max():.3f})",
        f"    realised base rate  : {df['ai_written'].mean():.4f}  "
        f"({int(df['ai_written'].sum())} AI-written of {len(df)})   [model {model.base_rate:g}]",
        f"    realised sensitivity: {sensitivity(counts):.4f}   [model {model.sensitivity:g}]",
        f"    realised specificity: {specificity(counts):.4f}   [model {model.specificity:g}]",
    ]


def format_summary(model: DetectorModel, essays: pd.DataFrame) -> str:
    lines = [
        "=== Illustrative AI-text detector: generated essays (NOT a real detector) ===",
        *format_model(model),
        "  class counts fixed (round(base_rate n) AI-written); "
        "flag if detector_score >= operating threshold",
        "",
        f"  --- {ESSAYS_CSV.name} (n = {len(essays)}, random_seed = {RANDOM_SEED}) ---",
        *summarise(essays, model),
    ]
    return "\n".join(lines)


def main(model: DetectorModel = MODEL, overwrite: bool = OVERWRITE_DATA) -> None:
    essays = generate_essays(N_ESSAYS, RANDOM_SEED, model)
    write_text_if_changed(to_csv_text(essays), ESSAYS_CSV, overwrite, f"{N_ESSAYS} essays")   # common/data_io.py
    # The summary describes the generated data (identical to the file on
    # disk unless the write was refused above).
    summary = format_summary(model, essays)
    print(summary)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(summary + "\n")
    print(f"Saved summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
