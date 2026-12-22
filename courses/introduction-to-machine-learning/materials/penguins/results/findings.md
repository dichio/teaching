# Lecture 5: checks of the plan's assumptions on the penguin data

Written by `checks/L5_check_assumptions.py` (diagnostics, not slide figures); data snapshot `data/penguins_raw.csv`, sha256 `f204db2c753b...`, 342 penguins after cleaning; random_seed 24092026. Rerunning the script rewrites this file identically.

## 1. Class counts and empirical priors

Adelie, Chinstrap, Gentoo (n = 342):

| species | count | prior (share) |
|---|---|---|
| Adelie | 151 | 0.4415 |
| Chinstrap | 68 | 0.1988 |
| Gentoo | 123 | 0.3596 |

Adelie, Chinstrap (n = 219):

| species | count | prior (share) |
|---|---|---|
| Adelie | 151 | 0.6895 |
| Chinstrap | 68 | 0.3105 |

## 2. Within-species distributions

Sample skewness (bias-corrected) and Shapiro-Wilk p-value per species and feature. Verdict "yes": |skewness| < 0.5 and p >= 0.05; "roughly": |skewness| < 0.5 but p < 0.05; "no": |skewness| >= 0.5. Sex difference: (male mean - female mean) / average within-sex sd, on the penguins with a recorded sex; a large value means a two-bump (male/female) mixture within the species. Histograms with the fitted Gaussian (maximum likelihood, 1/n_k): `diagnostics/check2_histograms.png`.

| species | feature | n | skewness | Shapiro-Wilk p | sex difference (sd) | roughly Gaussian? |
|---|---|---|---|---|---|---|
| Adelie | bill length | 151 | 0.162 | 0.7166 | 1.45 | yes |
| Chinstrap | bill length | 68 | -0.091 | 0.1941 | 1.84 | yes |
| Gentoo | bill length | 123 | 0.651 | 0.0135 | 1.62 | no (skewed) |
| Adelie | bill depth | 151 | 0.321 | 0.0925 | 1.48 | yes |
| Chinstrap | bill depth | 68 | 0.007 | 0.1418 | 2.16 | yes |
| Gentoo | bill depth | 123 | 0.324 | 0.0277 | 2.28 | roughly (symmetric, but Shapiro-Wilk rejects) |
| Adelie | flipper length | 151 | 0.087 | 0.7200 | 0.75 | yes |
| Chinstrap | flipper length | 68 | -0.009 | 0.8106 | 1.39 | yes |
| Gentoo | flipper length | 123 | 0.395 | 0.0016 | 1.82 | roughly (symmetric, but Shapiro-Wilk rejects) |

## 3. Shared variance and covariance (Adelie vs. Chinstrap)

Variances normalised by 1/(n_k - 1) per class and 1/(n - K) pooled (as LDA in `src/models.py`). Ratio = larger / smaller class variance. Levene test with median centring (Brown-Forsythe). "Shared variance reasonable": ratio < 2.0 and p >= 0.05.

| feature | var Adelie | var Chinstrap | pooled var | ratio (larger) | Levene p | shared variance reasonable? |
|---|---|---|---|---|---|---|
| bill length | 7.094 | 11.151 | 8.346 | 1.572 (Chinstrap) | 0.0338 | no |
| bill depth | 1.480 | 1.289 | 1.421 | 1.148 (Adelie) | 0.9279 | yes |
| flipper length | 42.765 | 50.864 | 45.265 | 1.189 (Chinstrap) | 0.4305 | yes |

Best p = 2 pair (check 4): bill length and bill depth. Per-class covariance matrices (1/(n_k - 1)), mm^2:

- Adelie: [[7.094, 1.269], [1.269, 1.480]], correlation 0.391
- Chinstrap: [[11.151, 2.478], [2.478, 1.289]], correlation 0.654

Determinant ratio Chinstrap / Adelie: 0.926. Correlation gap: 0.262. Box's M: chi-square 11.601, p = 0.0089 (Box's M is sensitive to non-normality, so a small p can also reflect non-Gaussian tails). "Shared covariance reasonable": Box's M p >= 0.05 and correlation gap < 0.2: **no**.

## 4. Which features separate the classes best

Repeated stratified 5-fold cross-validation, 10 repeats (50 folds, seed 24092026): mean and sd of the held-out error rate over the folds (the folds overlap across repeats, so the sd describes fold-to-fold variation, not the uncertainty of the mean). Logistic regression is unpenalised; the "warnings" and "separable" columns count the folds with a fit warning, and with a class linearly separable from the rest (no finite maximum-likelihood fit).

Adelie vs. Chinstrap:

| features | logistic error | LDA error | mean of both | warnings | separable |
|---|---|---|---|---|---|
| bill length | 0.0479 ± 0.0303 | 0.0411 ± 0.0235 | 0.0445 | 0/50 | 0/50 |
| bill length, bill depth | 0.0273 ± 0.0235 | 0.0306 ± 0.0219 | 0.0290 | 0/50 | 1/50 |
| bill length, flipper length | 0.0438 ± 0.0268 | 0.0411 ± 0.0235 | 0.0425 | 0/50 | 0/50 |

Best second predictor on top of bill length: **bill depth** (lowest mean of the two methods' errors; logistic regression and LDA agree on the ranking).

Adelie, Chinstrap, Gentoo (multinomial logistic regression):

| features | logistic error | LDA error | mean of both | warnings | separable |
|---|---|---|---|---|---|
| bill length, bill depth | 0.0380 ± 0.0231 | 0.0400 ± 0.0195 | 0.0390 | 0/50 | 1/50 |
| bill length, flipper length | 0.0450 ± 0.0235 | 0.0438 ± 0.0220 | 0.0444 | 0/50 | 0/50 |
| bill depth, flipper length | 0.1675 ± 0.0325 | 0.1690 ± 0.0345 | 0.1683 | 0/50 | 50/50 |

Ranking (mean of both methods): 1. bill length + bill depth (0.0390); 2. bill length + flipper length (0.0444); 3. bill depth + flipper length (0.1683).

## 5. Where Gentoo falls relative to Chinstrap and Adelie

Means and sds (1/(n_k - 1)) per species. Overlap = overlap coefficient of the two fitted Gaussians (integral of the smaller density; 1 = identical, 0 = disjoint). "Gentoo in C ± 1 sd": share of Gentoo penguins within the Chinstrap mean ± 1 sd; "Gentoo > C - 1 sd": share above the Chinstrap mean minus 1 sd. Plot: `diagnostics/check5_species_overlap.png`.

| feature | Adelie mean ± sd | Chinstrap mean ± sd | Gentoo mean ± sd | overlap G-C | overlap G-A | overlap A-C | Gentoo in C ± 1 sd | Gentoo > C - 1 sd |
|---|---|---|---|---|---|---|---|---|
| bill length | 38.79 ± 2.66 | 48.83 ± 3.34 | 47.50 ± 3.08 | 0.833 | 0.129 | 0.094 | 0.675 | 0.732 |
| bill depth | 18.35 ± 1.22 | 18.42 ± 1.14 | 14.98 ± 0.98 | 0.104 | 0.125 | 0.960 | 0.016 | 0.016 |
| flipper length | 189.95 ± 6.54 | 195.82 ± 7.13 | 217.19 ± 6.48 | 0.117 | 0.037 | 0.666 | 0.000 | 1.000 |

## 6. The four methods on Adelie vs. Chinstrap

Stratified split from `src/data.py`: train_fraction 0.7, seed 24092026 (153 train, 66 test). Empirical priors, no threshold (largest posterior).

### p = 1: bill length

| method | train error | test error |
|---|---|---|
| logistic | 0.0458 | 0.0303 |
| lda | 0.0458 | 0.0303 |
| qda | 0.0458 | 0.0303 |
| naive_bayes | 0.0458 | 0.0303 |

Fitted parameters:

```
[logistic]
  covariance normalisation: none: no covariance is estimated (the features are standardized with standard deviations divided by n before the fit, which does not change the unpenalised model)
  priors: do not apply to logistic regression (it models the posterior directly; the class proportions enter through the fit)
  log-odds of Chinstrap vs. Adelie = beta_0 + sum_j beta_j x_j:
    intercept -40.881; bill_length_mm 0.92634
  Chinstrap linearly separable from the rest (training data): no
  fit warnings: none
[lda]
  priors (empirical): Adelie 0.6863, Chinstrap 0.3137
  covariance normalisation: 1/(n - K): one pooled covariance, the within-class scatter summed over classes
  covariance: shared; features in the order bill_length_mm
  Adelie: mean 38.8781
  Chinstrap: mean 49.2875
  shared covariance:
             8.566
[qda]
  priors (empirical): Adelie 0.6863, Chinstrap 0.3137
  covariance normalisation: 1/(n_k - 1): one covariance per class
  covariance: per class; features in the order bill_length_mm
  Adelie: mean 38.8781
    covariance:
            6.5946
  Chinstrap: mean 49.2875
    covariance:
            12.928
[naive_bayes]
  priors (empirical): Adelie 0.6863, Chinstrap 0.3137
  covariance normalisation: 1/(n_k - 1): one variance per class and feature (diagonal covariance)
  covariance: diagonal; features in the order bill_length_mm
  Adelie: mean 38.8781
    covariance:
            6.5946
  Chinstrap: mean 49.2875
    covariance:
            12.928
```

Boundaries along bill length (mm), within the data range ± 50%: logistic 44.13; lda 44.73; qda 44.18; naive_bayes 44.18.

Logistic vs. LDA threshold: 0.595 mm apart.

### p = 2: bill length, bill depth

| method | train error | test error |
|---|---|---|
| logistic | 0.0131 | 0.0303 |
| lda | 0.0327 | 0.0455 |
| qda | 0.0261 | 0.0455 |
| naive_bayes | 0.0458 | 0.0303 |

Fitted parameters:

```
[logistic]
  covariance normalisation: none: no covariance is estimated (the features are standardized with standard deviations divided by n before the fit, which does not change the unpenalised model)
  priors: do not apply to logistic regression (it models the posterior directly; the class proportions enter through the fit)
  log-odds of Chinstrap vs. Adelie = beta_0 + sum_j beta_j x_j:
    intercept -18.41; bill_length_mm 5.4644, bill_depth_mm -12.293
  Chinstrap linearly separable from the rest (training data): no
  fit warnings: none
[lda]
  priors (empirical): Adelie 0.6863, Chinstrap 0.3137
  covariance normalisation: 1/(n - K): one pooled covariance, the within-class scatter summed over classes
  covariance: shared; features in the order bill_length_mm, bill_depth_mm
  Adelie: mean 38.8781, 18.4143
  Chinstrap: mean 49.2875, 18.4667
  shared covariance:
             8.566        1.7237
            1.7237        1.4835
[qda]
  priors (empirical): Adelie 0.6863, Chinstrap 0.3137
  covariance normalisation: 1/(n_k - 1): one covariance per class
  covariance: per class; features in the order bill_length_mm, bill_depth_mm
  Adelie: mean 38.8781, 18.4143
    covariance:
            6.5946        1.1302
            1.1302        1.5082
  Chinstrap: mean 49.2875, 18.4667
    covariance:
            12.928        3.0368
            3.0368        1.4291
[naive_bayes]
  priors (empirical): Adelie 0.6863, Chinstrap 0.3137
  covariance normalisation: 1/(n_k - 1): one variance per class and feature (diagonal covariance)
  covariance: diagonal; features in the order bill_length_mm, bill_depth_mm
  Adelie: mean 38.8781, 18.4143
    covariance:
            6.5946             0
                 0        1.5082
  Chinstrap: mean 49.2875, 18.4667
    covariance:
            12.928             0
                 0        1.4291
```

Logistic vs. LDA boundary (both straight lines; both features in mm, so the angle is meaningful):

- angle between the normal vectors: 17.30 degrees;
- intercept shift: at bill depth = 18.37 mm (the pair's mean), the lines cross bill length at 44.69 mm (logistic) and 44.50 mm (LDA), 0.194 mm apart; signed distance from the pair's mean point: -1.131 mm vs. -1.708 mm;
- share of a 500 x 500 grid over the data range classified differently: 0.0648; share of the test penguins: 0.0152.

### K = 3: logistic regression vs. LDA

Same split settings (239 train, 103 test); multinomial logistic regression. Best pair from check 4: bill length + bill depth.

| features | grid share classified differently | logistic test error | LDA test error | logistic fit warnings |
|---|---|---|---|---|
| bill length + bill depth | 0.0749 | 0.0388 | 0.0485 | none |
| bill length + flipper length | 0.0474 | 0.0194 | 0.0291 | none |
| bill depth + flipper length | 0.0610 | 0.1845 | 0.1845 | none |

## Contradictions

Each statement of the plan, answered with the criteria set in the script's Config (thresholds are judgement calls, stated so they can be changed).

- *LR and LDA agree closely on the clean pair (Adelie vs. Chinstrap)*: **no**. p = 1 thresholds 0.595 mm apart (criterion < 0.5); p = 2 normals 17.30 degrees apart (< 10.0), grid share classified differently 0.0648 (< 0.02), intercept shift 0.194 mm. On the data the two rules nearly coincide: they classify 0.0152 of the test penguins differently; the grid share counts empty parts of the plane, where the boundaries diverge.
- *Gentoo overlaps Chinstrap on bill length but not on flipper length*: **no**. Gentoo-Chinstrap Gaussian overlap: bill length 0.833 ("overlaps" needs >= 0.2: met), flipper length 0.117 ("does not overlap" needs < 0.05: not met). Share of Gentoo within the Chinstrap mean ± 1 sd: bill length 0.675, flipper length 0.000: on the data the flipper separation is much cleaner than the fitted Gaussians' tails suggest.
- *Bill length is roughly Gaussian within each species*: **no**. Adelie: yes; Chinstrap: yes; Gentoo: no (skewed).
- *A shared variance / covariance is reasonable (Adelie vs. Chinstrap)*: **no**. Variance (per feature, larger/smaller ratio, Levene p): bill length 1.57, p = 0.0338 (not ok); bill depth 1.15, p = 0.9279 (ok); flipper length 1.19, p = 0.4305 (ok). Covariance at p = 2: Box's M p = 0.0089, correlations 0.391 vs. 0.654 (gap 0.262), determinant ratio 0.926 (not ok).

Plan assumptions the data does not support (by these criteria): LR and LDA agree closely on the clean pair (Adelie vs. Chinstrap); Gentoo overlaps Chinstrap on bill length but not on flipper length; Bill length is roughly Gaussian within each species; A shared variance / covariance is reasonable (Adelie vs. Chinstrap).
