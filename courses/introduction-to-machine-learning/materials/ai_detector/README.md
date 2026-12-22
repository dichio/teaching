# AI-text detector: an illustrative classifier (Lectures 6-7)

A fully synthetic "AI-written text detector", used in Lecture 6 (slides 20-26; recapped in Lecture 7, slide 4) to teach the confusion matrix, sensitivity, specificity, precision, why accuracy is not enough, the threshold trade-off, the base-rate effect and the ROC curve with its AUC.

**The numbers are illustrative.** They are chosen for teaching and are not the performance of any real detector. Class 1 (positive) = AI-written, class 0 = human-written. Each essay has one detector score x in (0, 1), and the detector flags an essay when x >= threshold.

**The figures show only the data.** Every figure and every number in the reports is counted on the 1000 simulated essays: no analytic curves. The model below exists only to generate the data.

**What the detector score means.** It is the probability that an essay is AI-written as computed by a detector trained on balanced data (equal priors). It is not the probability that a flagged essay is AI-written when 5% of essays are: that is the precision, about 0.51 at the operating threshold.

## The generating model

All parameters are in `DetectorModel` (`src/model.py`):

| Parameter | Value | Meaning |
|---|---|---|
| `base_rate` | 0.05 | share of AI-written essays |
| `sensitivity` | 0.80 | share of AI-written essays flagged, at the operating threshold |
| `specificity` | 0.96 | share of human-written essays not flagged, at the operating threshold |
| `score_std` | 1 | standard deviation of the latent score z in both classes |

Each essay has an unobserved latent score z: N(0, 1) for human-written essays, N(score_separation, 1) for AI-written ones (the 1D LDA setting of the lecture). The detector output is the logistic function of the log-likelihood ratio, x = logistic(l), l = score_separation z - score_separation^2 / 2. The model is specified by its operating point (Phi = standard normal cdf): latent threshold Phi^-1(0.96) = 1.7507, score_separation = 1.7507 + Phi^-1(0.80) = 2.5923, operating threshold x = 0.7646 (log-odds 1.1783). z is never stored or shown.

## Data

`data/essays.csv` (1000 rows, 29 kB): essay_id, ai_written (0/1), detector_score, detector_logodds, written by `scripts/make_essays.py` with seed 20102026. Exactly 50 essays are AI-written. Comparisons with a threshold and rankings (ROC, AUC) use the log-odds column, which orders the essays exactly like the score but is not squeezed against 0 and 1 by the rounding to 8 decimals. The generator leaves an identical CSV untouched ("Unchanged") and replaces a different one only with `OVERWRITE_DATA = True`.

At the operating threshold the data give (`results/essays_summary.txt`) TP 41, FN 9, FP 33, TN 917: sensitivity 0.82, specificity 0.9653, precision 0.554, accuracy 0.958 against 0.95 for a detector that never flags anything; empirical AUC 0.979. With only 50 AI-written essays these differ visibly from the generating values.

## Scripts and figures

| Script | Slide figure (`results/`) | Shows |
|---|---|---|
| `L6_detector_distributions.py` | `L6_detector_distributions_thr0.5_noshading_logodds_minimal.pdf` (L6 20), `L6_detector_distributions_thr0.5_logodds_minimal.pdf` (L6 21, L7 4) | histograms of the detector output by class, the threshold, the regions TP / FN / FP / TN (errors hatched) |
| `L6_detector_threshold_sweep.py` | `L6_detector_threshold_sweep_nothreshold_logodds_minimal.pdf` (L6 24-25) | sensitivity, specificity and precision against the threshold |
| `L6_detector_roc.py` | `L6_detector_roc_minimal.pdf` (L6 26) | the empirical ROC curve, the chance diagonal, the operating point, the AUC |

The confusion counts on L6 slides 21-26 (TP 47, FN 3, FP 86, TN 864, at threshold 0.5) are in the distributions reports. Each script writes a PDF and a report (`.txt`) with the same name; the name records the settings that differ from the defaults.

Settings (`Config` at the top of each script): `threshold` (on the detector output, e.g. 0.9 gives `_thr0.9`; `None`: the operating threshold 0.7646); `show_min_error_threshold` (the threshold with the lowest total error on the essays, x = 0.9088, error 2.5% against 4.2% at the operating threshold); `x_tick_labels` (`"probability"`: ticks at logit(p) labelled p; `"logodds"`); `minimal` (no text, `<name>_minimal.pdf`).

The distributions and the threshold sweep share one detector-output axis, the log-odds from -13 to 13, and fixed margins in cm, so they line up on a slide. Colours: human-written dark teal `#298C8C`, AI-written dark red `#8C2F3A`; sensitivity brown, precision orange, specificity dark teal. The tint and the hatch of the error regions are drawn as two separate fills, because PDF viewers based on Quartz (Preview) or poppler drop the hatch of a semi-transparent fill.

Shared code: `src/model.py` (the model, `logistic()` and `logit()`, loading), `src/metrics.py` (confusion counts, rates, threshold sweep, ROC, AUC, minimum-error threshold), `src/plotting.py` (the detector-output axis, regions, canvases).

Run `python materials/ai_detector/scripts/make_essays.py`, then any `L6_detector_*.py` script.

## Real-world anchors (context only, not used in the code)

- OpenAI's 2023 AI-text classifier identified 26% of AI-written text as "likely AI-written" and flagged 9% of human-written text; it was withdrawn in July 2023 for its low accuracy.
- A small study of GPTZero (arXiv 2506.23517) flagged 8 of 50 human-written essays.
