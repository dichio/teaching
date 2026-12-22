"""
Lecture 8, section Selection/Assessment: checks of the cross-validation
and model-selection helpers (common/fitting.py, runner/src/selection.py)
used by every L8_* script (and, for the shared pieces, by the Lecture 7
Part I scripts). No figures.

Checks (each PASS or FAIL in the report; the script exits with code 1 if
any check fails):
    1. knn_regress_all_k() equals knn_regress() for every k (1 and 2
       features), and refuses a k larger than the training set;
    2. kfold_indices() gives a partition of range(n) into folds whose sizes
       differ by at most one, for several (n, K), leave-one-out included;
    3. cv_fold_mse() for OLS equals a hand-coded loop over the folds;
    4. oracle_mse() = sigma^2 + mean (f_hat - f)^2, and for a constant
       prediction c the identity mean (c - f)^2 = (c - mean f)^2 + var f
       (ddof = 0), on a toy example; a Monte Carlo average of the squared
       error on fresh noisy responses agrees with it within 4 standard
       errors;
    5. one_se_choice() on hand-made examples (a k-NN within one SE, an OLS
       tie broken by the CV mean, nothing within one SE);
    6. leave-one-out CV (n_folds = n) of OLS on distance agrees with the
       closed form e_i / (1 - h_ii) (PRESS / n) to numerical precision;
    7. draw_dataset(): sizes, the dev and test parts are a split of one
       sample, and the same seed gives the same dataset; the default k
       grid (n_dev = 100, K = 10);
    8. predict_candidates() with the showcase specs (OLS d, k-NN k = 1 and
       5, OLS log d) equals the matching rows of candidates_predict_all()
       exactly;
    9. CV with specs (cross_validate, SHOWCASE_FOUR) equals CV with the
       old candidate list (cv_fold_mse over candidates_predict_all with
       ks = (1, 5)) on the matching columns, and run_protocol() given the
       specs agrees with run_protocol() given the k grid (CV, winner,
       oracle errors), on the same folds.

Data: the distance-only runner model (runner/src/selection.py),
generated in memory with np.random.default_rng([random_seed, 0, 0]) and
following generators (see each check); nothing is written to
runner/data/.

Output: results/L8_selection_checks.txt (runner/results/, tracked).

A check, not a figure script: it lives in runner/checks/ and
materials/make_figures.py runs it in
check mode (CHECK_SCRIPTS), with out_dir set to a temporary folder, and
compares its report with the copy in results/.
Run: python materials/runner/checks/L8_check_selection.py (from any
working directory).

Notation: n observations, K = n_folds folds, k neighbours; the target
(pace, Y) is pace_min_per_km in code.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Make materials/ importable (for common/ and runner/src/), whatever the
# working directory the script is run from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.fitting import (  # noqa: E402
    cv_fold_mse, cv_summary, design_matrix, kfold_indices, knn_regress, knn_regress_all_k, ols_fit_predict,
    one_se_choice,
)
from common.data_io import Report  # noqa: E402
from runner.src.analysis import RESULTS_DIR  # noqa: E402
from runner.src.selection import (  # noqa: E402
    SHOWCASE_FOUR, SelectionSetup, candidate_list, candidates_predict_all, cross_validate, draw_dataset, draw_oracle,
    draw_sample, oracle_mse, predict_candidates, rngs_for, run_protocol,
)


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    random_seed: int = 29102026          # the lecture date
    n_points: int = 100                  # sample size of checks 1, 3 and 6
    fold_cases: list = field(default_factory=lambda: [(100, 10), (100, 5), (97, 10), (30, 30), (2000, 10)])
    n_monte_carlo: int = 200_000         # fresh noisy responses in check 4
    tolerance: float = 1e-12
    out_dir: Path = RESULTS_DIR


CONFIG = Config()

STEM = "L8_selection_checks"


def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def within(worst: float, tolerance: float) -> str:
    """The text '< tolerance' if worst is within it, else the value (round-off depends on numpy's BLAS/LAPACK)."""
    return f"< {tolerance:g}" if worst <= tolerance else f"{worst:.2e} (above the tolerance {tolerance:g})"


# ----------------------------------------------------------------------
# Checks: each returns (ok, report lines)
# ----------------------------------------------------------------------
def check_knn_all_k(setup: SelectionSetup, cfg: Config) -> tuple:
    rng = np.random.default_rng([cfg.random_seed, 1])
    distance, pace, _ = draw_sample(cfg.n_points, setup, rng)
    distance_eval, _, _ = draw_sample(500, setup, rng)
    ks = setup.k_grid(cfg.n_points)
    all_k = knn_regress_all_k(distance, pace, distance_eval, ks)
    worst_1d = max(np.max(np.abs(all_k[j] - knn_regress(distance, pace, distance_eval, k)))
                   for j, k in enumerate(ks))
    # Two features (distance and a synthetic N(0, 1) column): the helper is not 1D-only.
    X = np.column_stack([distance, rng.standard_normal(cfg.n_points)])
    X_eval = np.column_stack([distance_eval, rng.standard_normal(len(distance_eval))])
    all_k_2d = knn_regress_all_k(X, pace, X_eval, ks)
    worst_2d = max(np.max(np.abs(all_k_2d[j] - knn_regress(X, pace, X_eval, k))) for j, k in enumerate(ks))
    try:
        knn_regress_all_k(distance, pace, distance_eval, [1, cfg.n_points + 1])
        refused, message = False, "no error raised"
    except ValueError as error:
        refused, message = True, str(error)
    ok = worst_1d <= cfg.tolerance and worst_2d <= cfg.tolerance and refused
    return ok, [f"1. knn_regress_all_k vs knn_regress, n = {cfg.n_points}, 500 evaluation points, "
                f"k = {', '.join(map(str, ks))}: {verdict(ok)}",
                f"   max |difference|: 1 feature {within(worst_1d, cfg.tolerance)}, 2 features "
                f"{within(worst_2d, cfg.tolerance)}",
                f"   k = {cfg.n_points + 1} > n refused: {refused} ({message})"]


def check_folds(cfg: Config) -> tuple:
    lines, all_ok = [], True
    for case, (n, n_folds) in enumerate(cfg.fold_cases):
        folds = kfold_indices(n, n_folds, np.random.default_rng([cfg.random_seed, 2, case]))
        joined = np.concatenate(folds)
        sizes = [len(f) for f in folds]
        ok = (len(folds) == n_folds and len(joined) == n and np.array_equal(np.sort(joined), np.arange(n))
              and max(sizes) - min(sizes) <= 1)
        all_ok &= ok
        lines.append(f"   n = {n:>4}, K = {n_folds:>3}{' (LOO)' if n_folds == n else '      '}: fold sizes "
                     f"{min(sizes)}..{max(sizes)}, union = range(n) without repeats: {verdict(ok)}")
    return all_ok, [f"2. kfold_indices is a partition of range(n): {verdict(all_ok)}"] + lines


def check_cv_ols(setup: SelectionSetup, cfg: Config) -> tuple:
    distance, pace, _ = draw_sample(cfg.n_points, setup, np.random.default_rng([cfg.random_seed, 3]))
    folds = kfold_indices(cfg.n_points, setup.n_folds, np.random.default_rng([cfg.random_seed, 3, 1]))
    helper = cv_fold_mse(lambda Xt, yt, Xv: ols_fit_predict(Xt[:, None], yt, Xv[:, None])[None, :],
                         distance, pace, folds)[:, 0]
    by_hand = []
    for val_idx in folds:
        train_mask = np.ones(cfg.n_points, dtype=bool)
        train_mask[val_idx] = False
        X1 = np.column_stack([np.ones(train_mask.sum()), distance[train_mask]])
        beta = np.linalg.solve(X1.T @ X1, X1.T @ pace[train_mask])          # normal equations, by hand
        by_hand.append(np.mean((beta[0] + beta[1] * distance[val_idx] - pace[val_idx]) ** 2))
    worst = float(np.max(np.abs(helper - np.array(by_hand))))
    ok = worst <= 1e-10
    return ok, [f"3. cv_fold_mse for OLS on distance vs a hand-coded loop (normal equations), n = "
                f"{cfg.n_points}, K = {setup.n_folds}: {verdict(ok)}",
                f"   max |difference| over folds: {within(worst, 1e-10)} (lstsq and the normal "
                "equations round differently)"]


def check_oracle(setup: SelectionSetup, cfg: Config) -> tuple:
    f = np.array([4.0, 4.2, 4.5, 5.0, 5.6])                         # toy true values at 5 points
    c = 4.6                                                          # a constant prediction
    sigma = setup.noise_sd
    value = float(oracle_mse(np.full_like(f, c), f, sigma))
    by_formula = sigma ** 2 + (c - f.mean()) ** 2 + f.var()          # ddof = 0
    pred_rows = np.vstack([np.full_like(f, c), f + 0.1])
    rows_value = oracle_mse(pred_rows, f, sigma)
    rows_ok = np.allclose(rows_value, [value, sigma ** 2 + 0.01], atol=cfg.tolerance, rtol=0)
    # Monte Carlo: the squared error of the constant on fresh noisy responses y = f + eps.
    eps = np.random.default_rng([cfg.random_seed, 4]).normal(0.0, sigma, size=(cfg.n_monte_carlo, len(f)))
    squared = ((f + eps - c) ** 2).mean(axis=1)
    mc_mean, mc_se = squared.mean(), squared.std(ddof=1) / np.sqrt(cfg.n_monte_carlo)
    ok = abs(value - by_formula) <= cfg.tolerance and rows_ok and abs(mc_mean - value) <= 4 * mc_se
    return ok, [f"4. oracle_mse on a toy example (f = {f.tolist()}, constant prediction c = {c}, sigma = "
                f"{sigma}): {verdict(ok)}",
                f"   oracle_mse = {value:.6f}; sigma^2 + (c - mean f)^2 + var f (ddof = 0) = {by_formula:.6f}",
                f"   two prediction rows at once: {np.round(rows_value, 6).tolist()} (second: f + 0.1, "
                f"expected sigma^2 + 0.01 = {sigma ** 2 + 0.01:.6f})",
                f"   Monte Carlo, {cfg.n_monte_carlo} fresh noisy responses: {mc_mean:.6f} (se {mc_se:.6f})"]


def check_one_se(cfg: Config) -> tuple:
    # Candidates: OLS d, OLS log d, k-NN k = 30, 10, 3 (ranks 0, 0, 1, 2, 3).
    rank = [0, 0, 1, 2, 3]
    cases = [
        ("a k-NN within one SE of the best", [0.060, 0.050, 0.047, 0.045, 0.049],
         [0.004, 0.004, 0.003, 0.003, 0.003], 2),
        ("OLS tie: both within one SE, lower CV wins", [0.0430, 0.0420, 0.0440, 0.0410, 0.0450],
         [0.003, 0.003, 0.003, 0.003, 0.003], 1),
        ("nothing within one SE: the minimum itself", [0.090, 0.080, 0.070, 0.050, 0.060],
         [0.005, 0.005, 0.005, 0.005, 0.005], 3),
    ]
    lines, all_ok = [], True
    for name, cv_mean, cv_se, expected in cases:
        chosen = one_se_choice(cv_mean, cv_se, rank)
        all_ok &= chosen == expected
        lines.append(f"   {name}: CV {cv_mean}, SE {cv_se} -> index {chosen} (expected {expected}): "
                     f"{verdict(chosen == expected)}")
    return all_ok, ["5. one_se_choice on hand-made examples (candidates OLS d, OLS log d, k-NN k = 30, 10, 3; "
                    "complexity ranks 0, 0, 1, 2, 3): " + verdict(all_ok)] + lines


def check_loo_press(setup: SelectionSetup, cfg: Config) -> tuple:
    distance, pace, _ = draw_sample(cfg.n_points, setup, np.random.default_rng([cfg.random_seed, 5]))
    folds = kfold_indices(cfg.n_points, cfg.n_points, np.random.default_rng([cfg.random_seed, 5, 1]))
    fold_mse = cv_fold_mse(lambda Xt, yt, Xv: ols_fit_predict(Xt[:, None], yt, Xv[:, None])[None, :],
                           distance, pace, folds)
    loo_cv, _ = cv_summary(fold_mse)
    X1 = design_matrix(distance[:, None])
    hat = X1 @ np.linalg.solve(X1.T @ X1, X1.T)
    residuals = pace - hat @ pace
    press_residuals = residuals / (1.0 - np.diag(hat))
    press_mean = float(np.mean(press_residuals ** 2))
    # Fold by fold: fold j holds one point, its squared LOO residual.
    order = np.array([f[0] for f in folds])
    worst = float(np.max(np.abs(fold_mse[:, 0] - press_residuals[order] ** 2)))
    ok = worst <= 1e-10 and abs(float(loo_cv[0]) - press_mean) <= 1e-12
    return ok, [f"6. leave-one-out CV of OLS on distance vs PRESS, n = {cfg.n_points}: {verdict(ok)}",
                f"   LOO CV = {float(loo_cv[0]):.10f}, PRESS / n = mean (e_i / (1 - h_ii))^2 = {press_mean:.10f}",
                f"   max |difference| per point: {within(worst, 1e-10)}"]


def check_dataset(setup: SelectionSetup, cfg: Config) -> tuple:
    data = draw_dataset(setup, rngs_for(cfg.random_seed, 0)[0])
    again = draw_dataset(setup, rngs_for(cfg.random_seed, 0)[0])
    distance, _, _ = draw_sample(setup.n_dev + setup.n_test, setup, rngs_for(cfg.random_seed, 0)[0])
    same = all(np.array_equal(getattr(data, name), getattr(again, name)) for name in data.__dataclass_fields__)
    split_of_one = np.array_equal(np.sort(np.concatenate([data.distance_dev, data.distance_test])),
                                  np.sort(distance))
    sizes = (len(data.distance_dev), len(data.distance_test)) == (setup.n_dev, setup.n_test)
    grid = setup.k_grid()
    candidates = candidate_list(grid)
    n_rows = candidates_predict_all(data.distance_dev, data.pace_dev, data.distance_test, grid).shape[0]
    ok = same and split_of_one and sizes and n_rows == len(candidates.names) and max(grid) == 75
    return ok, [f"7. draw_dataset (n_dev = {setup.n_dev}, n_test = {setup.n_test}) and the k grid: {verdict(ok)}",
                f"   sizes right: {sizes}; dev + test = one sample of {setup.n_dev + setup.n_test}: {split_of_one}; "
                f"same seed, same dataset: {same}",
                f"   k grid for n_dev = {setup.n_dev}, K = {setup.n_folds} (smallest training fold "
                f"{setup.smallest_training_fold()}): {', '.join(map(str, grid))}",
                f"   candidates ({len(candidates.names)}, rows of candidates_predict_all: {n_rows}): "
                + ", ".join(f"{name} [rank {rank}]" for name, rank in zip(candidates.names,
                                                                           candidates.complexity_rank))]


# Rows of candidate_list(SPEC_KS) (OLS d, OLS log d, k-NN k = 1, k-NN k = 5) matching SHOWCASE_FOUR (OLS d,
# k-NN k = 1, k-NN k = 5, OLS log d).
SPEC_KS = (1, 5)
SPEC_ROWS = [0, 2, 3, 1]


def check_specs_predict(setup: SelectionSetup, cfg: Config) -> tuple:
    rng = np.random.default_rng([cfg.random_seed, 6])
    distance, pace, _ = draw_sample(cfg.n_points, setup, rng)
    distance_eval, _, _ = draw_sample(500, setup, rng)
    new = predict_candidates(SHOWCASE_FOUR, distance, pace, distance_eval)
    old = candidates_predict_all(distance, pace, distance_eval, SPEC_KS)[SPEC_ROWS]
    ok = np.array_equal(new, old)
    return ok, [f"8. predict_candidates (showcase specs) vs the matching rows of candidates_predict_all, n = "
                f"{cfg.n_points}, 500 evaluation points: {verdict(ok)}",
                f"   specs {', '.join(s.key for s in SHOWCASE_FOUR)} = rows {SPEC_ROWS} of candidate_list({SPEC_KS}); "
                f"max |difference| {float(np.max(np.abs(new - old))):.1e} (exact equality required)"]


def check_specs_cv(setup: SelectionSetup, cfg: Config) -> tuple:
    data = draw_dataset(setup, np.random.default_rng([cfg.random_seed, 6]))
    folds = kfold_indices(setup.n_dev, setup.n_folds, np.random.default_rng([cfg.random_seed, 6, 1]))
    fold_new, mean_new, se_new = cross_validate(SHOWCASE_FOUR, data.distance_dev, data.pace_dev, folds)
    fold_old = cv_fold_mse(lambda Xt, yt, Xv: candidates_predict_all(Xt, yt, Xv, SPEC_KS), data.distance_dev,
                           data.pace_dev, folds)[:, SPEC_ROWS]
    cv_ok = np.array_equal(fold_new, fold_old) and np.array_equal((mean_new, se_new), cv_summary(fold_old))
    oracle = draw_oracle(SelectionSetup(n_oracle=500), np.random.default_rng([cfg.random_seed, 6, 2]))
    by_specs = run_protocol(data, folds, SHOWCASE_FOUR, *oracle, setup.noise_sd)
    by_ks = run_protocol(data, folds, SPEC_KS, *oracle, setup.noise_sd)
    protocol_ok = (np.array_equal(by_specs.cv_mean, by_ks.cv_mean[SPEC_ROWS])
                   and np.array_equal(by_specs.oracle, by_ks.oracle[SPEC_ROWS])
                   and SPEC_ROWS[by_specs.winner] == by_ks.winner
                   and np.array_equal(by_specs.test_sq_errors, by_ks.test_sq_errors))
    ok = cv_ok and protocol_ok
    return ok, [f"9. CV with specs vs CV with the old candidate list (same folds, n_dev = {setup.n_dev}, K = "
                f"{setup.n_folds}): {verdict(ok)}",
                f"   cross_validate(SHOWCASE_FOUR) = cv_fold_mse over candidates_predict_all(ks = {SPEC_KS}), columns "
                f"{SPEC_ROWS}, fold by fold, and its mean and SE: {cv_ok}",
                f"   run_protocol with the specs vs with the k grid: the same CV, oracle errors, winner "
                f"({by_specs.candidates.names[by_specs.winner]}) and test errors: {protocol_ok}"]


def main(cfg: Config = CONFIG) -> None:
    setup = SelectionSetup()
    results = [check_knn_all_k(setup, cfg), check_folds(cfg), check_cv_ols(setup, cfg), check_oracle(setup, cfg),
               check_one_se(cfg), check_loo_press(setup, cfg), check_dataset(setup, cfg),
               check_specs_predict(setup, cfg), check_specs_cv(setup, cfg)]
    all_ok = all(ok for ok, _ in results)
    lines = ["=== L8 checks of the CV and model-selection helpers (common/fitting.py, runner/src/selection.py) ===",
             f"  random_seed    : {cfg.random_seed}; data from the distance-only runner model, noise sd "
             f"{setup.noise_sd} min/km, generated in memory",
             f"  overall        : {verdict(all_ok)}"]
    for _, check_lines in results:
        lines += [""] + check_lines
    log = Report()
    log("\n".join(lines))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / f"{STEM}.txt")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
