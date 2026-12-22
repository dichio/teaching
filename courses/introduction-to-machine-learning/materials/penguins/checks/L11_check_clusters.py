"""
Check (Lecture 11): the clustering code of penguins/src/clustering.py and
penguins/src/cluster_figures.py (K-means, the cluster numbering, the
hierarchical cuts), used by the L11 penguin scripts, on the penguin data,
and the numbers the Lecture 11 slides quote. No figures.

Checks (each PASS or FAIL in the report; the script exits with code 1 if
any check fails):
    1. ISL 12.17 = 12.18: sum_k W(C_k) computed from the pairs equals
       2 sum_k sum_{i in C_k} ||x_i - xbar_k||^2, within a relative 1e-12,
       for the random partition of the steps run (slide 25, left) and for
       the best partition (slide 25, right);
    2. K = 1: W = 2 n p for standardised data (each of the p features has
       variance 1 with the divisor n), i.e. W = 2 * 342 * 2 = 1368, within
       a relative 1e-12;
    3. the objective J(C, xbar) = sum_i ||x_i - xbar_{c(i)}||^2 never
       increases along a run: every half-step of all n_starts starts of
       K = 3 (within a relative 1e-12), and every run converges;
    4. the best K = 3 partition (best of n_starts) is that of
       sklearn.cluster.KMeans(n_clusters=3, n_init=n_starts) up to
       relabelling, with the same WCSS within a relative 1e-9;
    5. the numbers of slide 29 and the K-means animation (slide 27): the
       best partition has W = 315.63 and is reached by 96 of the 100 starts,
       the local optima by the other 4 (W = 412.12 and 412.19); cluster
       sizes 151, 64, 127; the run of start 0 changes the cluster of 210,
       37, 2 and 0 penguins at its steps 2(b);
    6. the cluster numbering (relabel_by_centroids) is deterministic: the
       best partition with its labels permuted in every one of the 3! ways
       is renumbered to the same labels, and C_1, C_2, C_3 have increasing
       centroid flipper length;
    7. complete linkage on all 342 penguins (slides 35, 36): the cut for
       K = 2 gives sizes 151, 191 and the cut for K = 3 gives 151, 57, 134
       (fcluster maxclust, numbered by centroid); the K windows of
       cut_heights (any cut strictly inside gives K clusters, checked at
       the midpoint and just inside both ends), printed to 4 decimals;
    8. complete linkage recomputed by brute force (at each step, the two
       groups with the smallest largest pairwise distance) gives scipy's
       fusions, groups and heights (within 1e-12), on the 9 penguins of the
       steps build (slide 34) and on the 40-penguin subsample.
The report prints the settings and the verdicts, and the slide numbers to
the precision of the slides; no round-off values.

Data: penguins/src/cluster_figures.py load_data() (the cleaned snapshot, n
= 342, bill length and flipper length standardised with 1/n), as every L11
penguin script; the subsamples of penguins/src/hierarchy.py.

Output: results/L11_cluster_checks.txt (penguins/results/, tracked).

A check, not a figure script: materials/make_figures.py runs it in check
mode (CHECK_SCRIPTS), with out_dir set to a temporary folder, and compares
its report with the copy in results/. Randomness: the K-means starts (start
s from np.random.default_rng([random_seed, K, s]), as the scripts) and the
subsamples (penguins/src/hierarchy.py); random_seed = 5122026.
Run: python materials/penguins/checks/L11_check_clusters.py (from any
working directory; about 5 s).

Notation (docs/notations.md, ISL 12.4, the Lecture 11 slides): x_i the
i-th penguin, n = 342, p = 2, K the number of clusters, C_k the k-th
cluster, xbar_k its centroid, W(C_k) the within-cluster variation and W =
sum_k W(C_k).

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

import sys
from dataclasses import dataclass
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans

# Make materials/ importable (for common/ and penguins/src/), whatever the working directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.data_io import Report  # noqa: E402
from penguins.src.cluster_figures import (  # noqa: E402
    ORDER_COLUMNS, best_kmeans, hierarchical_labels, load_data, start_seed,
)
from penguins.src.clustering import (  # noqa: E402
    cut_heights, isl_w, kmeans, relabel_by_centroids, same_partition, within_cluster_ss,
)
from penguins.src.data import RESULTS_DIR  # noqa: E402
from penguins.src.hierarchy import N_STEPS_POINTS, N_SUBSAMPLE, STEPS_MIN_DISTANCE, steps_subset, subsample  # noqa: E402

STEM = "L11_cluster_checks"


# ----------------------------------------------------------------------
# CONFIG — edit these values in place and re-run the script
# ----------------------------------------------------------------------
@dataclass
class Config:
    K: int = 3
    n_starts: int = 100                      # as the L11 scripts
    random_seed: int = 5122026               # as the L11 scripts
    steps_start: int = 0                     # the run of the steps build and of the animation (slides 27, 28)
    window_ks: tuple = (2, 3, 4, 5)          # check 7: the K windows printed
    relative_tolerance: float = 1e-12        # checks 1-3
    sklearn_tolerance: float = 1e-9          # check 4 (relative WCSS)
    height_tolerance: float = 1e-12          # check 8
    out_dir: Path = RESULTS_DIR


CONFIG = Config()


def verdict(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def tol(x: float) -> str:
    """A tolerance as written in the reports: 1e-12, 1e-9."""
    return f"{x:.0e}".replace("e-0", "e-")


def sizes(labels: np.ndarray, K: int) -> list:
    return np.bincount(labels, minlength=K).tolist()


# ----------------------------------------------------------------------
# Brute-force complete linkage (check 8), independent of scipy
# ----------------------------------------------------------------------
def brute_force_complete(P: np.ndarray) -> list:
    """Every fusion of complete linkage from all pairwise distances: [(members a, members b, height)]."""
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2))
    groups = [[i] for i in range(len(P))]
    out = []
    while len(groups) > 1:
        h, ia, ib = min((D[np.ix_(a, b)].max(), ia, ib)
                        for (ia, a), (ib, b) in combinations(enumerate(groups), 2))
        out.append((sorted(groups[ia]), sorted(groups[ib]), float(h)))
        merged = groups[ia] + groups[ib]
        groups = [g for k, g in enumerate(groups) if k not in (ia, ib)] + [merged]
    return out


def scipy_fusions(L: np.ndarray) -> list:
    """The fusions of a scipy linkage matrix as [(members a, members b, height)]."""
    n = len(L) + 1
    members = {i: [i] for i in range(n)}
    out = []
    for f, (a, b, h, _) in enumerate(L):
        out.append((sorted(members[int(a)]), sorted(members[int(b)]), float(h)))
        members[n + f] = members[int(a)] + members[int(b)]
    return out


def same_fusions(mine: list, theirs: list, tol: float) -> bool:
    return len(mine) == len(theirs) and all(
        {tuple(a1), tuple(a2)} == {tuple(b1), tuple(b2)} and abs(ha - hb) <= tol
        for (a1, a2, ha), (b1, b2, hb) in zip(mine, theirs))


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------
def main(cfg: Config = CONFIG) -> None:
    data, n_dropped = load_data()
    Z, n, p, K = data.Z, data.n, data.Z.shape[1], cfg.K
    rel = cfg.relative_tolerance
    starts, labels, centroids = best_kmeans(Z, K, cfg.n_starts, cfg.random_seed)
    results = []                                             # (ok, report lines) per check

    # 1. ISL 12.17 = 12.18, on the random partition of the steps run and on the best partition
    run0 = kmeans(Z, K, np.random.default_rng(start_seed(cfg.random_seed, K, cfg.steps_start)))
    random_labels = run0.history[0][1]
    lines, ok = [], True
    for name, lab in (("random (step 1 of start 0)", random_labels), ("best", labels)):
        w_pairs, w_centroids = isl_w(Z, lab, K), 2 * within_cluster_ss(Z, lab, K)
        good = abs(w_pairs - w_centroids) <= rel * w_pairs
        ok &= good
        lines.append(f"     {name}: W from the pairs = 2 WCSS, W = {w_pairs:.2f}: {verdict(good)}")
    results.append((ok, [f"  1. ISL 12.17 = 12.18 (sum_k W(C_k) from the pairs = 2 sum_k sum_(i in C_k) "
                         f"||x_i - xbar_k||^2), relative {tol(rel)}: {verdict(ok)}", *lines]))

    # 2. K = 1: W = 2 n p for standardised data
    w1 = isl_w(Z, np.zeros(n, dtype=int), 1)
    ok = abs(w1 - 2 * n * p) <= rel * 2 * n * p
    results.append((ok, [f"  2. K = 1: W = 2 n p = 2 * {n} * {p} = {2 * n * p} for standardised data (each feature of "
                         f"variance 1, divisor n), relative {tol(rel)}: {verdict(ok)}"]))

    # 3. J never increases along a run; every run converges
    increases, unconverged = 0, 0
    for run in starts.runs:
        J = [float(((Z - c[lab]) ** 2).sum()) for what, lab, c in run.history if what != "init"]
        increases += sum(b > a * (1 + rel) for a, b in zip(J, J[1:]))
        unconverged += not run.converged
    ok = increases == 0 and unconverged == 0
    results.append((ok, [f"  3. J(C, xbar) never increases (every half-step of the {len(starts.runs)} starts of K = {K}, "
                         f"relative {tol(rel)}) and every run converges: {verdict(ok)} ({increases} increases, "
                         f"{unconverged} unconverged runs)"]))

    # 4. scikit-learn
    km = KMeans(n_clusters=K, n_init=cfg.n_starts, random_state=cfg.random_seed).fit(Z)
    wcss = within_cluster_ss(Z, labels, K)
    ok = same_partition(km.labels_, labels) and abs(km.inertia_ - wcss) <= cfg.sklearn_tolerance * wcss
    results.append((ok, [f"  4. best of {cfg.n_starts} starts = sklearn KMeans(n_clusters={K}, n_init={cfg.n_starts}, "
                         f"random_state={cfg.random_seed}): same partition up to relabelling, WCSS within a relative "
                         f"{tol(cfg.sklearn_tolerance)}: {verdict(ok)}"]))

    # 5. the numbers of slides 27 and 29
    (_, w_best, n_best, _), local = starts.partitions[0], starts.partitions[1:]
    n_local = sum(count for _, _, count, _ in local)
    w_local = sorted(round(2 * w, 2) for _, w, _, _ in local)
    changes = []
    for (what_a, lab_a, _), (what_b, lab_b, _) in zip(run0.history, run0.history[1:]):
        if what_b == "assign":
            changes.append(int((lab_a != lab_b).sum()))
    checks5 = {
        "best W = 315.63": round(2 * w_best, 2) == 315.63,
        f"96 of {cfg.n_starts} starts reach it": n_best == 96,
        "the other 4 reach local optima with W = 412.12 and 412.19": n_local == 4 and w_local == [412.12, 412.19],
        "cluster sizes 151, 64, 127": sizes(labels, K) == [151, 64, 127],
        "start 0 changes 210, 37, 2, 0 penguins at its steps 2(b)": changes == [210, 37, 2, 0],
    }
    ok = all(checks5.values())
    results.append((ok, [f"  5. the numbers of slides 27 and 29: {verdict(ok)}",
                         *[f"     {name}: {verdict(good)}" for name, good in checks5.items()]]))

    # 6. the numbering is deterministic and ordered by centroid flipper length
    renumbered = [relabel_by_centroids(Z, np.array(perm)[labels], K, ORDER_COLUMNS)[np.array(perm)[labels]]
                  for perm in permutations(range(K))]
    same = all(np.array_equal(r, labels) for r in renumbered)
    increasing = bool(np.all(np.diff(centroids[:, ORDER_COLUMNS[0]]) > 0))
    ok = same and increasing
    results.append((ok, [f"  6. cluster numbering: the best partition under all {len(renumbered)} permutations of its labels "
                         f"is renumbered to the same labels: {verdict(same)}; C_1..C_{K} by increasing centroid "
                         f"flipper length: {verdict(increasing)}"]))

    # 7. complete linkage on all penguins: cut sizes and K windows
    L = linkage(Z, "complete")
    expected = {2: [151, 191], 3: [151, 57, 134]}
    lines, ok = [], True
    for k, want in expected.items():
        got = sizes(hierarchical_labels(Z, L, k), k)
        ok &= got == want
        lines.append(f"     K = {k}: sizes {got} (slides 35, 36: {want}): {verdict(got == want)}")
    lines.append("     K windows (a cut strictly inside gives K clusters; checked at the midpoint and 1e-9 inside "
                 "each end):")
    for k in cfg.window_ks:
        low, high = cut_heights(L, k)
        inside = [low + 1e-9, (low + high) / 2, high - 1e-9]
        good = all(len(np.unique(fcluster(L, t, criterion="distance"))) == k for t in inside)
        ok &= good
        lines.append(f"       K = {k}: {low:.4f} .. {high:.4f} (width {high - low:.4f}): {verdict(good)}")
    results.append((ok, [f"  7. complete linkage, all {n} penguins (fcluster maxclust, numbered by centroid): "
                         f"{verdict(ok)}", *lines]))

    # 8. brute force = scipy (complete linkage)
    idx = subsample(data, N_SUBSAMPLE, cfg.random_seed)
    P40 = Z[idx]
    pos, draw = steps_subset(P40, N_STEPS_POINTS, cfg.random_seed, STEPS_MIN_DISTANCE)
    lines, ok = [], True
    for name, P in ((f"the {N_STEPS_POINTS} penguins of the steps build (draw t = {draw})", P40[pos]),
                    (f"the {N_SUBSAMPLE}-penguin subsample", P40)):
        good = same_fusions(brute_force_complete(P), scipy_fusions(linkage(P, "complete")), cfg.height_tolerance)
        ok &= good
        lines.append(f"     {name}: all {len(P) - 1} fusions: {verdict(good)}")
    results.append((ok, [f"  8. complete linkage by brute force = scipy (groups, heights within "
                         f"{tol(cfg.height_tolerance)}): {verdict(ok)}", *lines]))

    all_ok = all(ok for ok, _ in results)
    report = ["=== L11 checks of the clustering code (penguins/src/clustering.py, cluster_figures.py, hierarchy.py) ===",
              f"  data           : penguins_raw.csv, cleaned (load_penguins), n = {n} ({n_dropped} more dropped); bill "
              f"length and flipper length, standardised with 1/n (p = {p}); the three species pooled",
              f"  K-means        : K = {K}, {cfg.n_starts} starts, seeds [{cfg.random_seed}, K, s]",
              f"  overall        : {verdict(all_ok)}", ""]
    for _, check_lines in results:
        report += check_lines
    log = Report()
    log("\n".join(report))
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log.write(cfg.out_dir / f"{STEM}.txt")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
