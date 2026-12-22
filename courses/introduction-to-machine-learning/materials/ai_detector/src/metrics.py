"""
Classifier-accuracy metrics of a one-score detector, shared by the
ai_detector scripts. Everything is counted on the essays.

Coding: class 1 (positive) = AI-written, class 0 (negative) =
human-written. An essay is flagged as AI-written when its score is at or
above the threshold (score >= threshold); with continuous scores the
choice of >= or > makes no difference. The scripts pass the log-odds
column as the score (src/model.py).

Everything here is written in terms of four counts (ConfusionCounts):

                      predicted human   predicted AI (flagged)
    true human              TN                  FP
    true AI                 FN                  TP

A ratio whose denominator is zero (e.g. the precision when no essay is
flagged) is NaN.

    sensitivity  TP / (TP + FN)   share of AI-written essays flagged (true positive rate)
    specificity  TN / (TN + FP)   share of human-written essays not flagged
    FPR          FP / (TN + FP)   = 1 - specificity (false positive rate)
    precision    TP / (TP + FP)   share of flagged essays that are AI-written (PPV)
    error rate   (FP + FN) / n

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from .model import format_threshold


# ----------------------------------------------------------------------
# Confusion counts
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ConfusionCounts:
    """The four cells of the 2 x 2 confusion matrix."""
    tp: int    # AI-written, flagged
    fn: int    # AI-written, not flagged
    fp: int    # human-written, flagged
    tn: int    # human-written, not flagged

    @property
    def n(self) -> int:
        return self.tp + self.fn + self.fp + self.tn

    @property
    def n_positive(self) -> int:
        """Number of AI-written essays."""
        return self.tp + self.fn

    @property
    def n_negative(self) -> int:
        """Number of human-written essays."""
        return self.fp + self.tn


def confusion_counts(ai_written, scores, threshold: float) -> ConfusionCounts:
    """Counts of the rule "flag if score >= threshold" against the true labels (0/1)."""
    ai_written = np.asarray(ai_written).astype(bool)
    flagged = np.asarray(scores) >= threshold
    return ConfusionCounts(
        tp=int(np.sum(ai_written & flagged)),
        fn=int(np.sum(ai_written & ~flagged)),
        fp=int(np.sum(~ai_written & flagged)),
        tn=int(np.sum(~ai_written & ~flagged)),
    )


# ----------------------------------------------------------------------
# Metrics of a set of counts
# ----------------------------------------------------------------------
def _ratio(numerator: float, denominator: float) -> float:
    """numerator / denominator, NaN if the denominator is zero."""
    return numerator / denominator if denominator > 0 else float("nan")


def sensitivity(c: ConfusionCounts) -> float:
    return _ratio(c.tp, c.tp + c.fn)


def specificity(c: ConfusionCounts) -> float:
    return _ratio(c.tn, c.tn + c.fp)


def false_positive_rate(c: ConfusionCounts) -> float:
    return _ratio(c.fp, c.tn + c.fp)


def precision(c: ConfusionCounts) -> float:
    """Positive predictive value (PPV)."""
    return _ratio(c.tp, c.tp + c.fp)


def error_rate(c: ConfusionCounts) -> float:
    return _ratio(c.fp + c.fn, c.n)


# ----------------------------------------------------------------------
# Many thresholds at once: threshold sweep, ROC, minimum-error threshold
# ----------------------------------------------------------------------
def _flag_counts(ai_written, scores, thresholds) -> tuple:
    """
    (tp, fp, n_ai, n_human): numbers of AI-written and human-written
    essays with score >= t, for every t in thresholds (arrays), from sorted
    scores (no loop over thresholds).
    """
    ai_written = np.asarray(ai_written).astype(bool)
    scores = np.asarray(scores, dtype=float)
    thresholds = np.asarray(thresholds, dtype=float)
    ai_scores = np.sort(scores[ai_written])
    human_scores = np.sort(scores[~ai_written])
    # Number of scores >= t: all those not strictly below t.
    tp = len(ai_scores) - np.searchsorted(ai_scores, thresholds, side="left")
    fp = len(human_scores) - np.searchsorted(human_scores, thresholds, side="left")
    return tp, fp, len(ai_scores), len(human_scores)


def rates_by_threshold(ai_written, scores, thresholds) -> dict:
    """
    Sensitivity, specificity and precision of the rule "flag if score >=
    t" for every t in thresholds (arrays, same length as thresholds).
    Precision is NaN where no essay is flagged.
    """
    tp, fp, n_ai, n_human = _flag_counts(ai_written, scores, thresholds)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "sensitivity": tp / n_ai,
            "specificity": 1 - fp / n_human,
            "precision": np.where(tp + fp > 0, tp / (tp + fp), np.nan),
        }


def roc_points(ai_written, scores) -> tuple:
    """
    Empirical ROC curve: (false positive rate, sensitivity) arrays, one
    point per distinct score used as threshold, from the strictest
    (nothing flagged, (0, 0)) to the loosest (everything flagged, (1, 1)).
    """
    distinct = np.unique(np.asarray(scores, dtype=float))[::-1]       # decreasing
    thresholds = np.concatenate([[np.inf], distinct])
    rates = rates_by_threshold(ai_written, scores, thresholds)
    return 1 - rates["specificity"], rates["sensitivity"]


def empirical_auc(ai_written, scores) -> float:
    """
    Area under the empirical ROC curve, computed as the probability that a
    random AI-written essay scores higher than a random human-written one
    (ties count 1/2): the Mann-Whitney U statistic over n_AI n_human,
    from the ranks of all scores.
    """
    ai_written = np.asarray(ai_written).astype(bool)
    ranks = rankdata(np.asarray(scores, dtype=float))                  # ties: average rank
    n_ai, n_human = int(ai_written.sum()), int((~ai_written).sum())
    u_statistic = ranks[ai_written].sum() - n_ai * (n_ai + 1) / 2
    return float(u_statistic / (n_ai * n_human))


def min_error_threshold(ai_written, scores) -> float:
    """
    The threshold that minimises the total error rate (FN + FP) / n counted
    on the essays. Candidates are the midpoints between consecutive
    distinct scores (every threshold between two scores gives the same
    counts); if several give the lowest error, the lowest one is returned.
    """
    distinct = np.unique(np.asarray(scores, dtype=float))
    candidates = (distinct[:-1] + distinct[1:]) / 2
    tp, fp, n_ai, _ = _flag_counts(ai_written, scores, candidates)
    n_errors = (n_ai - tp) + fp                                         # FN + FP
    return float(candidates[np.argmin(n_errors)])


# ----------------------------------------------------------------------
# Report lines
# ----------------------------------------------------------------------
def format_confusion_matrix(c: ConfusionCounts) -> list:
    """
    The 2 x 2 matrix as report lines, rows = true class, columns =
    predicted (the convention of the penguins reports), human first.
    """
    width = 14
    rows = [("human", c.tn, c.fp), ("AI", c.fn, c.tp)]
    lines = ["    confusion matrix (rows = true, columns = predicted):",
             "      " + " " * 8 + f"{'human':>{width}}{'AI (flagged)':>{width}}"]
    for name, predicted_human, predicted_ai in rows:
        lines.append("      " + f"{name:>8}" + f"{predicted_human:>{width}}{predicted_ai:>{width}}")
    lines.append(f"    TP = {c.tp}, FN = {c.fn}, FP = {c.fp}, TN = {c.tn}  (n = {c.n})")
    return lines


def format_min_error(ai_written, scores, threshold: float, threshold_name: str = "operating threshold") -> list:
    """Report lines: the minimum-error threshold, its error rate and that of the given threshold."""
    min_error = min_error_threshold(ai_written, scores)
    lowest = error_rate(confusion_counts(ai_written, scores, min_error))
    at_threshold = error_rate(confusion_counts(ai_written, scores, threshold))
    return [format_threshold("min-error threshold", min_error),
            f"  total error rate    : {lowest:.4f} at the min-error threshold, "
            f"{at_threshold:.4f} at the {threshold_name}"]
