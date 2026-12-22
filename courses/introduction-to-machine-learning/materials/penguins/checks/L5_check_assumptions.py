"""
Lecture 5: check the assumptions behind the classification plan on the
real penguin data, and write the numbers to results/findings.md.

A check, not a figure script: it lives in penguins/checks/, and
materials/make_figures.py runs it in
check mode (CHECK_SCRIPTS) with out_dir set to a temporary folder and
compares findings.md (tracked) with the copy in results/. Run: python
materials/penguins/checks/L5_check_assumptions.py (from any working
directory).

Diagnostics only: the quick plots go to <out_dir>/diagnostics/ (PNG,
gitignored) and are not slide figures. Classes are species; the main pair
is Adelie vs. Chinstrap, the three-class case Adelie, Chinstrap, Gentoo;
at most p = 2 features per model.

Checks (one section of findings.md each):
    1. class counts and empirical priors (three species; the pair);
    2. per species and feature (bill length, bill depth, flipper length):
       histogram with a fitted Gaussian, skewness, Shapiro-Wilk p-value,
       and a "roughly Gaussian" verdict (criteria in Config); also the
       male - female mean difference, a likely cause of non-normality;
    3. Adelie vs. Chinstrap: per-class and pooled variance per feature,
       variance ratio and Levene (Brown-Forsythe) test; for the best p = 2
       pair, the per-class covariance matrices, correlations and Box's M;
    4. repeated stratified k-fold cross-validated error (mean and sd over
       folds) of unpenalised logistic regression and LDA: for the pair,
       bill length plus bill depth or flipper length; for K = 3, the three
       feature pairs (multinomial logistic regression and LDA);
    5. Gentoo vs. Chinstrap (and Adelie) per feature: means, sds, overlap
       of the fitted Gaussians, share of Gentoo within / above the
       Chinstrap mean - 1 sd;
    6. the four methods of src/models.py on the pair at p = 1 (bill length)
       and p = 2 (bill length + the winner of check 4), with the stratified
       train/test split of src/data.py; how far apart the logistic and LDA
       boundaries are; at K = 3, the share of a dense grid on which logistic
       regression and LDA predict different classes.
The file ends with a "Contradictions" section: yes/no, with evidence, for
the plan's statements, using the explicit criteria in Config.

Covariance normalisations: the variances and covariances reported in
checks 3 and 5 are normalised by 1/(n_k - 1) per class and 1/(n - K)
pooled, as in src/models.py; the Gaussians fitted in checks 2 and 5 use
the maximum-likelihood 1/n_k.

Randomness: the cross-validation folds and the train/test split, both
seeded by random_seed. Rerunning gives a byte-identical findings.md.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
import warnings
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.model_selection import RepeatedStratifiedKFold

# Make materials/ importable (for common/ and penguins/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from common.plot_style import SPECIES_COLORS, apply_style, figsize_cm, save_figure  # noqa: E402
from penguins.src.data import (  # noqa: E402
    CLASS_COL, RAW_SHA256, RESULTS_DIR, SPECIES, load_penguins, select_classes, split_train_test,
)
from penguins.src.models import error_rate, fit_classifier, format_parameters  # noqa: E402
from penguins.src.plotting import FEATURE_NAMES, boundaries_1d, feature_limits, grid_2d  # noqa: E402


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    random_seed: int = 24092026       # cross-validation folds and train/test split
    pair: list = field(default_factory=lambda: ["Adelie", "Chinstrap"])
    three: list = field(default_factory=lambda: ["Adelie", "Chinstrap", "Gentoo"])
    features: list = field(default_factory=lambda: ["bill_length_mm", "bill_depth_mm",
                                                    "flipper_length_mm"])
    base_feature: str = "bill_length_mm"   # the p = 1 feature, and the first of the p = 2 pair
    second_candidates: list = field(default_factory=lambda: ["bill_depth_mm", "flipper_length_mm"])
    cv_folds: int = 5
    cv_repeats: int = 10
    train_fraction: float = 0.7       # check 6
    n_grid_1d: int = 20001            # check 6, p = 1 boundaries
    n_grid_2d: int = 500              # check 6, grid disagreement (per axis)

    # Criteria for the verdicts (stated in findings.md next to each verdict).
    gauss_max_abs_skew: float = 0.5     # "roughly Gaussian": |skewness| below this ...
    gauss_min_shapiro_p: float = 0.05   # ... and Shapiro-Wilk p above this ("yes"); p below
                                        # with small skew is "roughly"; larger skew is "no"
    shared_max_variance_ratio: float = 2.0   # shared variance: larger/smaller variance below this
    shared_min_test_p: float = 0.05          # ... and Levene / Box's M p-value above this
    shared_max_correlation_gap: float = 0.2  # shared covariance: |r_1 - r_0| below this
    agree_max_threshold_mm: float = 0.5      # LR vs LDA, p = 1: thresholds closer than this
    agree_max_angle_deg: float = 10.0        # LR vs LDA, p = 2: normals closer than this
    agree_max_grid_share: float = 0.02       # ... and grid share classified differently below this
    overlap_min_ovl: float = 0.2      # "overlaps": Gaussian overlap coefficient at least this
    no_overlap_max_ovl: float = 0.05  # "does not overlap": overlap coefficient below this

    out_dir: Path = RESULTS_DIR
    diagnostics_dir: Path = None        # None: out_dir / "diagnostics"
    findings_name: str = "findings.md"
    figsize_histograms_cm: tuple = (30.0, 24.0)
    figsize_overlap_cm: tuple = (30.0, 10.0)
    figsize_boundaries_cm: tuple = (14.0, 10.0)


CONFIG = Config()

METHODS = ("logistic", "lda", "qda", "naive_bayes")


def short(col: str) -> str:
    """Display name of a feature, e.g. 'bill length'."""
    return FEATURE_NAMES[col][0]


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def table(header: list, rows: list) -> list:
    """Markdown table lines."""
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return lines


def save_png(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, path, dpi=100)
    plt.close(fig)
    print(f"Saved diagnostic plot to {path}")


# ----------------------------------------------------------------------
# Check 1: counts and priors
# ----------------------------------------------------------------------
def check_counts(df, cfg: Config) -> list:
    lines = ["## 1. Class counts and empirical priors", ""]
    for classes in (cfg.three, cfg.pair):
        sub = select_classes(df, classes, verbose=False)
        rows = [[name, int((sub[CLASS_COL] == k).sum()), fmt((sub[CLASS_COL] == k).mean())]
                for k, name in enumerate(classes)]
        lines += [f"{', '.join(classes)} (n = {len(sub)}):", ""]
        lines += table(["species", "count", "prior (share)"], rows) + [""]
    return lines


# ----------------------------------------------------------------------
# Check 2: within-species normality
# ----------------------------------------------------------------------
def gaussian_verdict(skewness: float, shapiro_p: float, cfg: Config) -> str:
    if abs(skewness) >= cfg.gauss_max_abs_skew:
        return "no (skewed)"
    if shapiro_p < cfg.gauss_min_shapiro_p:
        return "roughly (symmetric, but Shapiro-Wilk rejects)"
    return "yes"


def check_normality(df, cfg: Config) -> tuple:
    lines = ["## 2. Within-species distributions", "",
             f"Sample skewness (bias-corrected) and Shapiro-Wilk p-value per species and feature. "
             f"Verdict \"yes\": |skewness| < {cfg.gauss_max_abs_skew} and p >= "
             f"{cfg.gauss_min_shapiro_p}; \"roughly\": |skewness| < {cfg.gauss_max_abs_skew} but "
             f"p < {cfg.gauss_min_shapiro_p}; \"no\": |skewness| >= {cfg.gauss_max_abs_skew}. "
             "Sex difference: (male mean - female mean) / average within-sex sd, on the penguins "
             "with a recorded sex; a large value means a two-bump (male/female) mixture within "
             "the species. Histograms with the fitted Gaussian (maximum likelihood, 1/n_k): "
             "`diagnostics/check2_histograms.png`.", ""]
    verdicts, rows = {}, []
    fig, axes = plt.subplots(len(cfg.features), len(SPECIES), figsize=figsize_cm(*cfg.figsize_histograms_cm))
    for i, col in enumerate(cfg.features):
        for j, species in enumerate(SPECIES):
            values = df.loc[df["species"] == species, col].to_numpy(dtype=float)
            skewness = stats.skew(values, bias=False)
            shapiro_p = stats.shapiro(values).pvalue
            sexed = df[(df["species"] == species) & df["sex"].notna()]
            male = sexed.loc[sexed["sex"] == "male", col]
            female = sexed.loc[sexed["sex"] == "female", col]
            sex_d = (male.mean() - female.mean()) / np.sqrt((male.var() + female.var()) / 2)
            verdict = gaussian_verdict(skewness, shapiro_p, cfg)
            verdicts[(species, col)] = verdict
            rows.append([species, short(col), len(values), fmt(skewness, 3), fmt(shapiro_p, 4),
                         fmt(sex_d, 2), verdict])
            ax = axes[i, j]
            ax.hist(values, bins=20, density=True, color=SPECIES_COLORS[species], alpha=0.6)
            x = np.linspace(values.min(), values.max(), 200)
            ax.plot(x, stats.norm.pdf(x, values.mean(), values.std()), color="black", lw=1.5)
            ax.set_title(f"{species}, {short(col)}")
    fig.tight_layout()
    save_png(fig, cfg.diagnostics_dir / "check2_histograms.png")
    lines += table(["species", "feature", "n", "skewness", "Shapiro-Wilk p", "sex difference (sd)",
                    "roughly Gaussian?"], rows) + [""]
    return lines, verdicts


# ----------------------------------------------------------------------
# Check 3: shared variance / covariance (pair)
# ----------------------------------------------------------------------
def box_m_test(groups: list) -> tuple:
    """Box's M test of equal covariance matrices: (statistic, chi-square p-value)."""
    K, p = len(groups), groups[0].shape[1]
    n_k = np.array([len(g) for g in groups])
    n = n_k.sum()
    covs = [np.cov(g.T, ddof=1) for g in groups]
    pooled = sum((nk - 1) * c for nk, c in zip(n_k, covs)) / (n - K)
    m = (n - K) * np.log(np.linalg.det(pooled)) - sum((nk - 1) * np.log(np.linalg.det(c))
                                                     for nk, c in zip(n_k, covs))
    c = ((2 * p ** 2 + 3 * p - 1) / (6 * (p + 1) * (K - 1))) * (np.sum(1 / (n_k - 1)) - 1 / (n - K))
    chi2 = m * (1 - c)
    dof = p * (p + 1) * (K - 1) / 2
    return chi2, stats.chi2.sf(chi2, dof)


def check_shared_variance(df, cfg: Config, best_second: str) -> tuple:
    pair_df = select_classes(df, cfg.pair, verbose=False)
    a, b = cfg.pair
    lines = ["## 3. Shared variance and covariance (" + " vs. ".join(cfg.pair) + ")", "",
             "Variances normalised by 1/(n_k - 1) per class and 1/(n - K) pooled (as LDA in "
             "`src/models.py`). Ratio = larger / smaller class variance. Levene test with median "
             f"centring (Brown-Forsythe). \"Shared variance reasonable\": ratio < "
             f"{cfg.shared_max_variance_ratio} and p >= {cfg.shared_min_test_p}.", ""]
    rows, var_ok = [], {}
    for col in cfg.features:
        groups = [pair_df.loc[pair_df[CLASS_COL] == k, col].to_numpy(dtype=float) for k in (0, 1)]
        v = [g.var(ddof=1) for g in groups]
        pooled = sum((len(g) - 1) * vi for g, vi in zip(groups, v)) / (len(pair_df) - 2)
        ratio = max(v) / min(v)
        larger = cfg.pair[int(np.argmax(v))]
        levene_p = stats.levene(*groups, center="median").pvalue
        ok = ratio < cfg.shared_max_variance_ratio and levene_p >= cfg.shared_min_test_p
        var_ok[col] = (ok, ratio, levene_p)
        rows.append([short(col), fmt(v[0], 3), fmt(v[1], 3), fmt(pooled, 3), f"{fmt(ratio, 3)} ({larger})",
                     fmt(levene_p, 4), "yes" if ok else "no"])
    lines += table(["feature", f"var {a}", f"var {b}", "pooled var", "ratio (larger)", "Levene p",
                    "shared variance reasonable?"], rows) + [""]

    features = [cfg.base_feature, best_second]
    groups = [pair_df.loc[pair_df[CLASS_COL] == k, features].to_numpy(dtype=float) for k in (0, 1)]
    covs = [np.cov(g.T, ddof=1) for g in groups]
    corrs = [c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]) for c in covs]
    chi2, box_p = box_m_test(groups)
    det_ratio = np.linalg.det(covs[1]) / np.linalg.det(covs[0])
    corr_gap = abs(corrs[1] - corrs[0])
    cov_ok = box_p >= cfg.shared_min_test_p and corr_gap < cfg.shared_max_correlation_gap
    lines += [f"Best p = 2 pair (check 4): {short(features[0])} and {short(features[1])}. "
              "Per-class covariance matrices (1/(n_k - 1)), mm^2:", ""]
    for name, c, r in zip(cfg.pair, covs, corrs):
        lines.append(f"- {name}: [[{fmt(c[0, 0], 3)}, {fmt(c[0, 1], 3)}], [{fmt(c[1, 0], 3)}, "
                     f"{fmt(c[1, 1], 3)}]], correlation {fmt(r, 3)}")
    lines += ["",
              f"Determinant ratio {b} / {a}: {fmt(det_ratio, 3)}. Correlation gap: {fmt(corr_gap, 3)}. "
              f"Box's M: chi-square {fmt(chi2, 3)}, p = {fmt(box_p, 4)} (Box's M is sensitive to "
              "non-normality, so a small p can also reflect non-Gaussian tails). \"Shared covariance "
              f"reasonable\": Box's M p >= {cfg.shared_min_test_p} and correlation gap < "
              f"{cfg.shared_max_correlation_gap}: **{'yes' if cov_ok else 'no'}**.", ""]
    return lines, {"variance": var_ok, "covariance": (cov_ok, box_p, corr_gap, corrs, det_ratio)}


# ----------------------------------------------------------------------
# Check 4: cross-validated error of the feature choices
# ----------------------------------------------------------------------
def cv_errors(df, classes, features, method: str, cfg: Config) -> tuple:
    """Error rates over repeated stratified k-fold CV: (mean, sd, n folds with warnings, n with separation)."""
    splitter = RepeatedStratifiedKFold(n_splits=cfg.cv_folds, n_repeats=cfg.cv_repeats,
                                       random_state=cfg.random_seed)
    errors, n_warned, n_separable = [], 0, 0
    for train_idx, test_idx in splitter.split(df, df[CLASS_COL]):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        with warnings.catch_warnings():
            # Re-issued fit warnings are counted below instead of printed per fold.
            warnings.filterwarnings("ignore", message="logistic regression fit:")
            fitted = fit_classifier(method, train, classes, features)
        n_warned += bool(fitted.fit_warnings)
        n_separable += bool(fitted.separable and any(fitted.separable.values()))
        errors.append(error_rate(test[CLASS_COL], fitted.predict(test[features].to_numpy(dtype=float))))
    return float(np.mean(errors)), float(np.std(errors, ddof=1)), n_warned, n_separable


def check_feature_choice(df, cfg: Config) -> tuple:
    n_folds = cfg.cv_folds * cfg.cv_repeats
    lines = ["## 4. Which features separate the classes best", "",
             f"Repeated stratified {cfg.cv_folds}-fold cross-validation, {cfg.cv_repeats} repeats "
             f"({n_folds} folds, seed {cfg.random_seed}): mean and sd of the held-out error rate over "
             "the folds (the folds overlap across repeats, so the sd describes fold-to-fold "
             "variation, not the uncertainty of the mean). Logistic regression is unpenalised; the "
             "\"warnings\" and \"separable\" columns count the folds with a fit warning, and with "
             "a class linearly separable from the rest (no finite maximum-likelihood fit).", ""]
    header = ["features", "logistic error", "LDA error", "mean of both", "warnings", "separable"]

    def evaluate(data, classes, features):
        lr = cv_errors(data, classes, features, "logistic", cfg)
        lda = cv_errors(data, classes, features, "lda", cfg)
        row = [", ".join(short(c) for c in features), f"{fmt(lr[0])} ± {fmt(lr[1])}",
               f"{fmt(lda[0])} ± {fmt(lda[1])}", fmt((lr[0] + lda[0]) / 2),
               f"{lr[2]}/{n_folds}", f"{lr[3]}/{n_folds}"]
        return row, (lr[0] + lda[0]) / 2, lr[0], lda[0]

    pair_df = select_classes(df, cfg.pair, verbose=False)
    rows, scores = [], {}
    row, *_ = evaluate(pair_df, cfg.pair, [cfg.base_feature])
    rows.append(row)
    for second in cfg.second_candidates:
        row, mean_both, lr, lda = evaluate(pair_df, cfg.pair, [cfg.base_feature, second])
        rows.append(row)
        scores[second] = (mean_both, lr, lda)
    best_second = min(scores, key=lambda c: scores[c][0])
    lines += [" vs. ".join(cfg.pair) + ":", ""] + table(header, rows) + [""]
    agree = (min(scores, key=lambda c: scores[c][1]) == min(scores, key=lambda c: scores[c][2]))
    lines += [f"Best second predictor on top of {short(cfg.base_feature)}: **{short(best_second)}** "
              "(lowest mean of the two methods' errors; logistic regression and LDA "
              f"{'agree' if agree else 'disagree'} on the ranking).", ""]

    three_df = select_classes(df, cfg.three, verbose=False)
    rows3, scores3 = [], {}
    for features in combinations(cfg.features, 2):
        row, mean_both, lr, lda = evaluate(three_df, cfg.three, list(features))
        rows3.append(row)
        scores3[features] = (mean_both, lr, lda)
    ranking = sorted(scores3, key=lambda f: scores3[f][0])
    lines += [", ".join(cfg.three) + " (multinomial logistic regression):", ""]
    lines += table(header, rows3) + [""]
    lines += ["Ranking (mean of both methods): " + "; ".join(
        f"{i + 1}. {short(f[0])} + {short(f[1])} ({fmt(scores3[f][0])})" for i, f in enumerate(ranking))
        + ".", ""]
    return lines, best_second, list(ranking[0])


# ----------------------------------------------------------------------
# Check 5: where Gentoo falls
# ----------------------------------------------------------------------
def gaussian_overlap(m1, s1, m2, s2) -> float:
    """Overlap coefficient, integral of min of two Gaussian densities, on a fine grid."""
    x = np.linspace(min(m1 - 8 * s1, m2 - 8 * s2), max(m1 + 8 * s1, m2 + 8 * s2), 200001)
    return float(np.trapezoid(np.minimum(stats.norm.pdf(x, m1, s1), stats.norm.pdf(x, m2, s2)), x))


def check_gentoo(df, cfg: Config) -> tuple:
    lines = ["## 5. Where Gentoo falls relative to Chinstrap and Adelie", "",
             "Means and sds (1/(n_k - 1)) per species. Overlap = overlap coefficient of the two "
             "fitted Gaussians (integral of the smaller density; 1 = identical, 0 = disjoint). "
             "\"Gentoo in C ± 1 sd\": share of Gentoo penguins within the Chinstrap mean ± 1 sd; "
             "\"Gentoo > C - 1 sd\": share above the Chinstrap mean minus 1 sd. Plot: "
             "`diagnostics/check5_species_overlap.png`.", ""]
    stats_by = {(s, c): (df.loc[df["species"] == s, c].mean(), df.loc[df["species"] == s, c].std(ddof=1))
                for s in SPECIES for c in cfg.features}
    rows, overlaps, within = [], {}, {}
    fig, axes = plt.subplots(1, len(cfg.features), figsize=figsize_cm(*cfg.figsize_overlap_cm))
    for ax, col in zip(axes, cfg.features):
        gentoo = df.loc[df["species"] == "Gentoo", col].to_numpy(dtype=float)
        mc, sc = stats_by[("Chinstrap", col)]
        ovl = {other: gaussian_overlap(*stats_by[("Gentoo", col)], *stats_by[(other, col)])
               for other in ("Chinstrap", "Adelie")}
        ovl_ac = gaussian_overlap(*stats_by[("Adelie", col)], *stats_by[("Chinstrap", col)])
        overlaps[col] = ovl["Chinstrap"]
        within[col] = float(np.mean(np.abs(gentoo - mc) <= sc))
        rows.append([short(col)] + [f"{fmt(stats_by[(s, col)][0], 2)} ± {fmt(stats_by[(s, col)][1], 2)}"
                                    for s in SPECIES]
                    + [fmt(ovl["Chinstrap"], 3), fmt(ovl["Adelie"], 3), fmt(ovl_ac, 3),
                       fmt(np.mean(np.abs(gentoo - mc) <= sc), 3), fmt(np.mean(gentoo > mc - sc), 3)])
        for species in SPECIES:
            values = df.loc[df["species"] == species, col].to_numpy(dtype=float)
            ax.hist(values, bins=20, density=True, color=SPECIES_COLORS[species], alpha=0.45, label=species)
        ax.set_xlabel(f"{short(col)} ({FEATURE_NAMES[col][1]})")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_png(fig, cfg.diagnostics_dir / "check5_species_overlap.png")
    lines += table(["feature"] + [f"{s} mean ± sd" for s in SPECIES]
                   + ["overlap G-C", "overlap G-A", "overlap A-C", "Gentoo in C ± 1 sd",
                      "Gentoo > C - 1 sd"], rows) + [""]
    return lines, (overlaps, within)


# ----------------------------------------------------------------------
# Check 6: the four methods, and logistic vs. LDA boundaries
# ----------------------------------------------------------------------
def lda_linear_boundary(fitted) -> tuple:
    """(w, b) with LDA's log posterior odds of class 1 vs. class 0 = w . x + b (shared covariance)."""
    inverse = np.linalg.inv(fitted.covariances[0])
    diff = fitted.means[1] - fitted.means[0]
    w = inverse @ diff
    b = -0.5 * (fitted.means[1] + fitted.means[0]) @ w + np.log(fitted.priors[1] / fitted.priors[0])
    return w, b


def check_methods(df, cfg: Config, best_second: str, best_three: list) -> tuple:
    pair_df = select_classes(df, cfg.pair, verbose=False)
    train_df, test_df = split_train_test(pair_df, cfg.train_fraction, cfg.random_seed)
    lines = ["## 6. The four methods on " + " vs. ".join(cfg.pair), "",
             f"Stratified split from `src/data.py`: train_fraction {cfg.train_fraction}, seed "
             f"{cfg.random_seed} ({len(train_df)} train, {len(test_df)} test). Empirical priors, "
             "no threshold (largest posterior).", ""]
    facts = {}
    for features in ([cfg.base_feature], [cfg.base_feature, best_second]):
        p = len(features)
        lines += [f"### p = {p}: " + ", ".join(short(c) for c in features), ""]
        fits, rows = {}, []
        for method in METHODS:
            fitted = fit_classifier(method, train_df, cfg.pair, features)
            fits[method] = fitted
            errors = [error_rate(part[CLASS_COL], fitted.predict(part[features].to_numpy(dtype=float)))
                      for part in (train_df, test_df)]
            rows.append([method, fmt(errors[0]), fmt(errors[1])])
        lines += table(["method", "train error", "test error"], rows) + [""]
        lines += ["Fitted parameters:", "", "```"]
        for method in METHODS:
            lines += [f"[{method}]"] + format_parameters(fits[method])
        lines += ["```", ""]

        if p == 1:
            lim = feature_limits(pair_df, features, pad_fraction=0.5)[0]
            x = np.linspace(*lim, cfg.n_grid_1d)
            thresholds = {m: [b[0] for b in boundaries_1d(x, fits[m].decision_scores(x[:, None]))]
                          for m in METHODS}
            lines += ["Boundaries along bill length (mm), within the data range ± 50%: " + "; ".join(
                f"{m} {', '.join(fmt(t, 2) for t in thresholds[m]) or 'none'}" for m in METHODS) + ".", ""]
            gap = abs(thresholds["logistic"][0] - thresholds["lda"][0])
            facts["threshold_gap_mm"] = gap
            lines += [f"Logistic vs. LDA threshold: {fmt(gap, 3)} mm apart.", ""]
        else:
            w_lr, b_lr = fits["logistic"].weights[0], fits["logistic"].intercepts[0]
            w_lda, b_lda = lda_linear_boundary(fits["lda"])
            cos = abs(w_lr @ w_lda) / (np.linalg.norm(w_lr) * np.linalg.norm(w_lda))
            angle = float(np.degrees(np.arccos(np.clip(cos, -1, 1))))
            centre = pair_df[features].to_numpy(dtype=float).mean(axis=0)
            offsets = [(b + w @ centre) / np.linalg.norm(w) for w, b in ((w_lr, b_lr), (w_lda, b_lda))]
            crossings = [-(b + w[1] * centre[1]) / w[0] for w, b in ((w_lr, b_lr), (w_lda, b_lda))]
            xlim, ylim = feature_limits(pair_df, features)
            _, _, points = grid_2d(xlim, ylim, cfg.n_grid_2d)
            grid_share = float(np.mean(fits["logistic"].predict(points) != fits["lda"].predict(points)))
            X_test = test_df[features].to_numpy(dtype=float)
            test_share = float(np.mean(fits["logistic"].predict(X_test) != fits["lda"].predict(X_test)))
            facts.update(angle=angle, grid_share=grid_share, test_share=test_share,
                         crossing_gap=abs(crossings[0] - crossings[1]))
            lines += [
                "Logistic vs. LDA boundary (both straight lines; both features in mm, so the angle "
                "is meaningful):", "",
                f"- angle between the normal vectors: {fmt(angle, 2)} degrees;",
                f"- intercept shift: at {short(features[1])} = {fmt(centre[1], 2)} mm (the pair's "
                f"mean), the lines cross {short(features[0])} at {fmt(crossings[0], 2)} mm (logistic) "
                f"and {fmt(crossings[1], 2)} mm (LDA), {fmt(abs(crossings[0] - crossings[1]), 3)} mm "
                f"apart; signed distance from the pair's mean point: {fmt(offsets[0], 3)} mm vs. "
                f"{fmt(offsets[1], 3)} mm;",
                f"- share of a {cfg.n_grid_2d} x {cfg.n_grid_2d} grid over the data range classified "
                f"differently: {fmt(grid_share)}; share of the test penguins: {fmt(test_share)}.", ""]
            plot_pair_boundaries(pair_df, features, fits, cfg)

    three_df = select_classes(df, cfg.three, verbose=False)
    train3, test3 = split_train_test(three_df, cfg.train_fraction, cfg.random_seed)
    lines += ["### K = 3: logistic regression vs. LDA", "",
              f"Same split settings ({len(train3)} train, {len(test3)} test); multinomial logistic "
              f"regression. Best pair from check 4: {short(best_three[0])} + {short(best_three[1])}.", ""]
    rows = []
    for features in combinations(cfg.features, 2):
        features = list(features)
        lr = fit_classifier("logistic", train3, cfg.three, features)
        lda = fit_classifier("lda", train3, cfg.three, features)
        xlim, ylim = feature_limits(three_df, features)
        _, _, points = grid_2d(xlim, ylim, cfg.n_grid_2d)
        share = float(np.mean(lr.predict(points) != lda.predict(points)))
        if features == best_three:
            facts["k3_grid_share"] = share
        X_test = test3[features].to_numpy(dtype=float)
        rows.append([" + ".join(short(c) for c in features), fmt(share),
                     fmt(error_rate(test3[CLASS_COL], lr.predict(X_test))),
                     fmt(error_rate(test3[CLASS_COL], lda.predict(X_test))),
                     "; ".join(lr.fit_warnings) or "none"])
    lines += table(["features", "grid share classified differently", "logistic test error",
                    "LDA test error", "logistic fit warnings"], rows) + [""]
    return lines, facts


def plot_pair_boundaries(pair_df, features, fits, cfg: Config) -> None:
    """Quick look: the pair at p = 2 with the logistic (solid) and LDA (dashed) boundaries."""
    fig, ax = plt.subplots(figsize=figsize_cm(*cfg.figsize_boundaries_cm))
    for k, name in enumerate(cfg.pair):
        sub = pair_df[pair_df[CLASS_COL] == k]
        ax.scatter(sub[features[0]], sub[features[1]], s=15, color=SPECIES_COLORS[name], label=name)
    xlim, ylim = feature_limits(pair_df, features)
    xx, yy, points = grid_2d(xlim, ylim, 300)
    for method, style in (("logistic", "-"), ("lda", "--")):
        prob = fits[method].predict_proba(points)[:, 1].reshape(xx.shape)
        ax.contour(xx, yy, prob, levels=[0.5], colors="black", linestyles=style)
    ax.set_xlabel(f"{short(features[0])} (mm)")
    ax.set_ylabel(f"{short(features[1])} (mm)")
    ax.set_title("logistic solid, LDA dashed")
    ax.legend(frameon=False)
    fig.tight_layout()
    save_png(fig, cfg.diagnostics_dir / "check6_pair_boundaries.png")


# ----------------------------------------------------------------------
# Contradictions
# ----------------------------------------------------------------------
def contradictions(cfg: Config, verdicts, shared, overlaps, facts) -> list:
    yes_no = lambda flag: "**yes**" if flag else "**no**"
    unsupported = []

    agree = (facts["threshold_gap_mm"] < cfg.agree_max_threshold_mm
             and facts["angle"] < cfg.agree_max_angle_deg
             and facts["grid_share"] < cfg.agree_max_grid_share)
    lr_lda = (f"{yes_no(agree)}. p = 1 thresholds {fmt(facts['threshold_gap_mm'], 3)} mm apart "
              f"(criterion < {cfg.agree_max_threshold_mm}); p = 2 normals {fmt(facts['angle'], 2)} "
              f"degrees apart (< {cfg.agree_max_angle_deg}), grid share classified differently "
              f"{fmt(facts['grid_share'])} (< {cfg.agree_max_grid_share}), intercept shift "
              f"{fmt(facts['crossing_gap'], 3)} mm. On the data the two rules nearly coincide: "
              f"they classify {fmt(facts['test_share'])} of the test penguins differently; the "
              "grid share counts empty parts of the plane, where the boundaries diverge.")

    overlaps, within = overlaps
    bl, fl = overlaps.get("bill_length_mm"), overlaps.get("flipper_length_mm")
    gentoo = bl >= cfg.overlap_min_ovl and fl < cfg.no_overlap_max_ovl
    gentoo_text = (f"{yes_no(gentoo)}. Gentoo-Chinstrap Gaussian overlap: bill length {fmt(bl, 3)} "
                   f"(\"overlaps\" needs >= {cfg.overlap_min_ovl}: "
                   f"{'met' if bl >= cfg.overlap_min_ovl else 'not met'}), flipper length {fmt(fl, 3)} "
                   f"(\"does not overlap\" needs < {cfg.no_overlap_max_ovl}: "
                   f"{'met' if fl < cfg.no_overlap_max_ovl else 'not met'}). Share of Gentoo "
                   f"within the Chinstrap mean ± 1 sd: bill length {fmt(within['bill_length_mm'], 3)}, "
                   f"flipper length {fmt(within['flipper_length_mm'], 3)}: on the data the flipper "
                   "separation is much cleaner than the fitted Gaussians' tails suggest.")

    bill = {s: verdicts[(s, "bill_length_mm")] for s in SPECIES}
    gaussian = all(not v.startswith("no") for v in bill.values())
    gauss_text = f"{yes_no(gaussian)}. " + "; ".join(f"{s}: {v}" for s, v in bill.items()) + "."

    var_ok = shared["variance"]
    cov_ok, box_p, corr_gap, corrs, det_ratio = shared["covariance"]
    shared_flag = all(v[0] for v in var_ok.values()) and cov_ok
    shared_text = (f"{yes_no(shared_flag)}. Variance (per feature, larger/smaller ratio, Levene p): "
                   + "; ".join(f"{short(c)} {fmt(r, 2)}, p = {fmt(p, 4)} ({'ok' if ok else 'not ok'})"
                               for c, (ok, r, p) in var_ok.items())
                   + f". Covariance at p = 2: Box's M p = {fmt(box_p, 4)}, correlations "
                   f"{fmt(corrs[0], 3)} vs. {fmt(corrs[1], 3)} (gap {fmt(corr_gap, 3)}), determinant "
                   f"ratio {fmt(det_ratio, 3)} ({'ok' if cov_ok else 'not ok'}).")

    statements = [
        ("LR and LDA agree closely on the clean pair (" + " vs. ".join(cfg.pair) + ")", agree, lr_lda),
        ("Gentoo overlaps Chinstrap on bill length but not on flipper length", gentoo, gentoo_text),
        ("Bill length is roughly Gaussian within each species", gaussian, gauss_text),
        ("A shared variance / covariance is reasonable (" + " vs. ".join(cfg.pair) + ")",
         shared_flag, shared_text),
    ]
    lines = ["## Contradictions", "",
             "Each statement of the plan, answered with the criteria set in the script's Config "
             "(thresholds are judgement calls, stated so they can be changed).", ""]
    for statement, flag, text in statements:
        lines.append(f"- *{statement}*: {text}")
        if not flag:
            unsupported.append(statement)
    lines += ["", "Plan assumptions the data does not support (by these criteria): "
              + ("none." if not unsupported else "; ".join(unsupported) + "."), ""]
    return lines


def main(cfg: Config = CONFIG) -> None:
    if cfg.diagnostics_dir is None:
        cfg = replace(cfg, diagnostics_dir=cfg.out_dir / "diagnostics")
    apply_style()
    df = load_penguins()
    lines = ["# Lecture 5: checks of the plan's assumptions on the penguin data", "",
             "Written by `checks/L5_check_assumptions.py` (diagnostics, not slide figures); "
             f"data snapshot `data/penguins_raw.csv`, sha256 `{RAW_SHA256[:12]}...`, "
             f"{len(df)} penguins after cleaning; random_seed {cfg.random_seed}. Rerunning the "
             "script rewrites this file identically.", ""]
    lines += check_counts(df, cfg)
    normality_lines, verdicts = check_normality(df, cfg)
    lines += normality_lines
    choice_lines, best_second, best_three = check_feature_choice(df, cfg)
    shared_lines, shared = check_shared_variance(df, cfg, best_second)
    lines += shared_lines + choice_lines
    gentoo_lines, overlaps = check_gentoo(df, cfg)
    lines += gentoo_lines
    method_lines, facts = check_methods(df, cfg, best_second, best_three)
    lines += method_lines
    lines += contradictions(cfg, verdicts, shared, overlaps, facts)

    log = Report()
    log("\n".join(lines))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / cfg.findings_name)
    plt.show()


if __name__ == "__main__":
    main()
