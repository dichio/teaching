"""
The illustrative model of an "AI-written text detector", shared by the
ai_detector scripts: the generating parameters, the operating threshold
derived from them, the logistic function, the data paths and the CSV
loader. The model is used to GENERATE the essays (scripts/
make_essays.py); the figures show only quantities computed from the
essays, never analytic curves.

ILLUSTRATIVE ONLY: the numbers are chosen for teaching, they are not the
performance of any real detector.

Model. The class is AI-written (1, positive) with probability base_rate =
pi, human-written (0) otherwise. Each essay has an unobserved latent
score z, Gaussian with the same standard deviation score_std in both
classes (the 1D LDA setting of Lecture 5):

    human-written:  Z ~ N(0, score_std^2)
    AI-written:     Z ~ N(score_separation, score_std^2)

z is used only inside the generator (DetectorModel.simulate_logodds()):
it is not stored and never shown. The detector OUTPUT, detector_score
x in (0, 1), is the logistic function of the log-likelihood ratio of the
two Gaussians at z:

    log-odds  l = log [f_AI(z) / f_human(z)]
                = score_separation z / score_std^2 - score_separation^2 / (2 score_std^2)
    score     x = logistic(l) = 1 / (1 + exp(-l))

i.e. the posterior probability of AI-written under EQUAL priors, as a
detector trained on balanced data would report it. It is NOT the
probability that a flagged essay is AI-written in a population with base
rate pi (that share is the precision, measured on the essays). l is
increasing in x, so a threshold on x and one on l are the same rule.

The detector flags an essay when x >= threshold. The model is specified by
the operating point: given sensitivity and specificity at the threshold,
the separation and the threshold are DERIVED (Phi^-1 = inverse standard
normal cdf):

    latent threshold = score_std Phi^-1(specificity)                       (1.7507)
    score_separation = latent threshold + score_std Phi^-1(sensitivity)    (2.5923)
    operating threshold: log-odds 1.1783, detector score x 0.7646

The parameters live in one place, DetectorModel below; MODEL is the
instance every script uses. To change the model, edit the defaults of
DetectorModel and rerun scripts/make_essays.py with OVERWRITE_DATA =
True (the CSV is generated from it).

Notation: the code says score_std, not sigma, and logistic(), not sigma()
(sigma is the sigmoid in the Lecture 5 deck). z (latent score) and l
(log-odds) appear only in docstrings and reports; the class-label symbol
and p(.) for densities are not fixed in docs/notations.md, so the code
and the figures use words for them.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-22
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit as _logit
from scipy.stats import norm

# ----------------------------------------------------------------------
# Paths (derived from this file: materials/ai_detector/src/model.py)
# ----------------------------------------------------------------------
EXAMPLE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = EXAMPLE_DIR / "data"
RESULTS_DIR = EXAMPLE_DIR / "results"
ESSAYS_CSV = DATA_DIR / "essays.csv"

# CSV columns: the detector output in (0, 1) and its log-odds. Every
# comparison with a threshold and every ranking (ROC, AUC) uses the
# log-odds column: same order as the score, but not squeezed against 0
# and 1 by the 8-decimal rounding of the CSV.
SCORE_COL = "detector_score"
LOGODDS_COL = "detector_logodds"


# ----------------------------------------------------------------------
# The logistic function and its inverse (the only copies)
# ----------------------------------------------------------------------
def logistic(t):
    """logistic(t) = 1 / (1 + exp(-t)), in (0, 1); numerically stable (scipy.special.expit)."""
    return expit(t)


def logit(x):
    """Inverse of logistic(): log(x / (1 - x)) for x in (0, 1) (scipy.special.logit)."""
    return _logit(x)


# ----------------------------------------------------------------------
# Model parameters (the single config block of the model)
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class DetectorModel:
    base_rate: float = 0.05           # pi = P(AI-written)
    sensitivity: float = 0.80         # P(flagged | AI-written) at the operating threshold
    specificity: float = 0.96         # P(not flagged | human-written) at the operating threshold
    score_std: float = 1.0            # standard deviation of the latent score z, both classes

    def __post_init__(self):
        for name in ("base_rate", "sensitivity", "specificity"):
            value = getattr(self, name)
            if not 0 < value < 1:
                raise ValueError(f"{name} must be in (0, 1), got {value}.")
        if self.score_std <= 0:
            raise ValueError(f"score_std must be positive, got {self.score_std}.")
        if self.score_separation <= 0:
            raise ValueError("sensitivity + specificity must exceed 1 (AI-written essays must score higher).")

    @property
    def _latent_threshold(self) -> float:
        """Latent score z at which the human-written essays have the given specificity."""
        return float(self.score_std * norm.ppf(self.specificity))

    @property
    def score_separation(self) -> float:
        """Mean latent score of AI-written essays (human-written: 0), giving the sensitivity."""
        return float(self._latent_threshold + self.score_std * norm.ppf(self.sensitivity))

    def _logodds_from_latent(self, latent):
        """Log-likelihood ratio l = score_separation z / score_std^2 - score_separation^2 / (2 score_std^2)."""
        slope = self.score_separation / self.score_std ** 2
        intercept = -self.score_separation ** 2 / (2 * self.score_std ** 2)
        return slope * np.asarray(latent) + intercept

    def simulate_logodds(self, ai_written, noise):
        """
        Log-odds of essays with the given classes (0/1) and standard normal
        noise e: z = class mean + score_std e (0 for human-written,
        score_separation for AI-written), then l from z. No randomness here:
        the generator draws the noise.
        """
        mean = np.where(np.asarray(ai_written) == 1, self.score_separation, 0.0)
        latent = mean + self.score_std * noise
        return self._logodds_from_latent(latent)

    @property
    def logodds_threshold(self) -> float:
        """Operating threshold on the log-odds (1.1783 for the defaults)."""
        return float(self._logodds_from_latent(self._latent_threshold))

    @property
    def score_threshold(self) -> float:
        """Operating threshold on the detector score x (0.7646 for the defaults)."""
        return float(logistic(self.logodds_threshold))


MODEL = DetectorModel()


def chosen_threshold(threshold) -> tuple:
    """
    (log-odds, name) of the threshold a figure script draws (its
    Config.threshold): the operating threshold if threshold is None,
    otherwise the threshold given on the detector output, in (0, 1).
    """
    if threshold is None:
        return MODEL.logodds_threshold, "operating threshold"
    if not 0 < threshold < 1:
        raise ValueError(f"threshold must be None or in (0, 1), got {threshold}.")
    return float(logit(threshold)), "threshold"


def threshold_token(threshold) -> list:
    """File-name token of Config.threshold: [] for the operating threshold, else ["thr<value>"]."""
    return [] if threshold is None else [f"thr{threshold:g}"]


def format_threshold(name: str, logodds_threshold: float) -> str:
    """Report line: a threshold on the log-odds and on the detector score x."""
    return (f"  {name:<20}: log-odds {logodds_threshold:.4f}, "
            f"detector score x {float(logistic(logodds_threshold)):.4f}")


# Report line on what the detector score means (see the module docstring).
SCORE_NOTE = ("  note: the detector score x is the probability of AI-written under EQUAL priors "
              "(balanced training data), not the probability that a flagged essay is AI-written "
              f"at the {MODEL.base_rate:.0%} base rate (that is the precision).")


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_essays() -> pd.DataFrame:
    """
    data/essays.csv, written by scripts/make_essays.py: columns
    essay_id, ai_written (0/1), detector_score (in (0, 1)),
    detector_logodds.
    """
    if not ESSAYS_CSV.exists():
        raise FileNotFoundError(f"{ESSAYS_CSV} not found: run scripts/make_essays.py first.")
    return pd.read_csv(ESSAYS_CSV)
