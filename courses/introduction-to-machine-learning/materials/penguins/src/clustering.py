"""
Shared module (penguins, Lecture 11): the clustering algorithms, used by
scripts/L11_penguin_kmeans.py (with its animation), L11_penguin_hierarchical.py,
L11_penguin_reveal.py and src/cluster_figures.py. Not a figure script.

    kmeans(X, K, rng)                 one run of K-means (ISL Algorithm 12.2),
                                      with the whole history of the run
    kmeans_best(X, K, n_starts, ...)  many seeded runs, the best one and the
                                      distinct final partitions
    relabel_by_centroids(...)         a deterministic cluster numbering
    within_cluster_ss(X, labels, K)   sum_k sum_{i in C_k} ||x_i - xbar_k||^2
    isl_w(X, labels, K)               ISL's W(C_1) + ... + W(C_K) (12.17)
    same_partition(a, b)              equal up to the names of the clusters
    crosstab(rows, labels, ...)       counts of a categorical variable x cluster
    cut_heights(Z, K)                 the heights at which a dendrogram has K
                                      clusters

K-means (ISL 12.4.1, Algorithm 12.2), in the notation of the course: the n
observations x_1, ..., x_n (rows of X, n x p) are split into K clusters
C_1, ..., C_K; xbar_k is the centroid (mean) of C_k. The within-cluster
variation of ISL (12.17) is W(C_k) = (1/|C_k|) sum_{i, i' in C_k}
||x_i - x_i'||^2, which equals 2 sum_{i in C_k} ||x_i - xbar_k||^2 (ISL
12.18). K-means looks for the partition that minimises sum_k W(C_k), i.e.
the within-cluster sum of squares WCSS = sum_k sum_{i in C_k} ||x_i -
xbar_k||^2 (half of it). The algorithm:
    1. assign a number from 1 to K at random to each observation (the
       initial clusters);
    2. iterate until the cluster assignments stop changing:
       (a) for each cluster, compute its centroid xbar_k;
       (b) assign each observation to the cluster whose centroid is closest
           (Euclidean distance).
Both half-steps can only lower J(C, xbar) = sum_i ||x_i - xbar_{c(i)}||^2 (c(i)
the cluster of x_i): (a) because the mean minimises the sum of squared
distances of a group, (b) because each point moves to its closest centroid.
So J decreases monotonically, and since there are finitely many partitions
the algorithm stops, at a LOCAL minimum that depends on the random start:
run it from many starts and keep the best.

Details fixed here (they are not in ISL's description):
    - ties in (b) (two centroids at exactly the same distance) go to the
      cluster with the smaller index (np.argmin);
    - an empty cluster after (b) (all its points left) is re-seeded with
      the observation farthest from its own centroid, as scikit-learn does;
      the run records every such event (KMeansRun.empty_events). With a
      random-assignment start and K much smaller than n this is rare;
    - the run stops when (b) changes no assignment, or after max_iter
      iterations (KMeansRun.converged says which); an iteration is one
      (a) + (b), the last one being the pass in which nothing changes.
Randomness: only step 1, from the numpy Generator passed in (rng.integers).

Hierarchical clustering itself is scipy.cluster.hierarchy (linkage,
fcluster, dendrogram); cut_heights() reads the heights of a K-cluster cut
off its linkage matrix.

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL
Last modified: 2026-12-21
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class KMeansRun:
    """One run of K-means. history[t] = (labels, centroids, what): the state after each half-step, in order."""
    labels: np.ndarray            # final cluster of each observation, 0..K-1
    centroids: np.ndarray         # K x p, the centroids of the final clusters
    wcss: float                   # within-cluster sum of squares of the final partition
    n_iter: int                   # iterations (a) + (b), the last one being the pass with no change
    converged: bool
    history: list = field(default_factory=list)
    empty_events: int = 0


def centroids_of(X: np.ndarray, labels: np.ndarray, K: int) -> np.ndarray:
    """Step (a): the K centroids (NaN for an empty cluster)."""
    out = np.full((K, X.shape[1]), np.nan)
    for k in range(K):
        members = labels == k
        if members.any():
            out[k] = X[members].mean(axis=0)
    return out


def nearest(X: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Step (b): the index of the closest centroid of each row (ties: the smaller index)."""
    d2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def within_cluster_ss(X: np.ndarray, labels: np.ndarray, K: int) -> float:
    """WCSS = sum_k sum_{i in C_k} ||x_i - xbar_k||^2 (xbar_k the mean of C_k)."""
    total = 0.0
    for k in range(K):
        members = X[labels == k]
        if len(members):
            total += float(((members - members.mean(axis=0)) ** 2).sum())
    return total


def isl_w(X: np.ndarray, labels: np.ndarray, K: int) -> float:
    """sum_k W(C_k), W(C_k) = (1/|C_k|) sum_{i, i' in C_k} ||x_i - x_i'||^2 (ISL 12.17), computed from the pairs."""
    total = 0.0
    for k in range(K):
        members = X[labels == k]
        if len(members):
            d2 = ((members[:, None, :] - members[None, :, :]) ** 2).sum(axis=2)
            total += float(d2.sum()) / len(members)
    return total


def kmeans(X: np.ndarray, K: int, rng: np.random.Generator, max_iter: int = 300) -> KMeansRun:
    """
    One run of ISL Algorithm 12.2 from a random assignment drawn with rng. history: ("init", labels, None), then
    for each iteration ("centroids", labels, centroids) after (a) and ("assign", labels, centroids) after (b).
    """
    X = np.asarray(X, dtype=float)
    labels = rng.integers(0, K, size=len(X))              # step 1: a random cluster for each observation
    history = [("init", labels.copy(), None)]
    empty_events = 0
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        centroids = centroids_of(X, labels, K)             # (a)
        for k in np.flatnonzero(np.isnan(centroids[:, 0])):  # an empty cluster: re-seed it (see the module docstring)
            empty_events += 1
            own = np.nan_to_num(centroids)[labels]         # each point's own centroid (no point is in cluster k)
            far = int(np.argmax(((X - own) ** 2).sum(axis=1)))
            labels[far] = k
            centroids = centroids_of(X, labels, K)
        history.append(("centroids", labels.copy(), centroids.copy()))
        new = nearest(X, centroids)                        # (b)
        history.append(("assign", new.copy(), centroids.copy()))
        if np.array_equal(new, labels):
            converged = True
            break
        labels = new
    centroids = centroids_of(X, labels, K)
    return KMeansRun(labels, centroids, within_cluster_ss(X, labels, K), n_iter, converged, history, empty_events)


def canonical(labels: np.ndarray) -> tuple:
    """A label-free key of a partition: the clusters renamed in the order of their first observation."""
    names, out = {}, []
    for v in labels.tolist():
        out.append(names.setdefault(v, len(names)))
    return tuple(out)


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """True if a and b are the same partition, whatever the cluster names."""
    return canonical(a) == canonical(b)


def relabel_by_centroids(X: np.ndarray, labels: np.ndarray, K: int, order_columns=(1, 0)) -> np.ndarray:
    """
    The permutation perm (old label -> new label) that numbers the clusters by their centroid: ascending in
    column order_columns[0], ties broken by order_columns[1], ... (the penguins: flipper length, then bill
    length). Apply it as perm[labels]. Empty clusters go last.
    """
    centroids = centroids_of(X, labels, K)
    keys = [tuple([np.isnan(centroids[k, 0])]
                  + [centroids[k, c] if not np.isnan(centroids[k, c]) else 0.0 for c in order_columns])
            for k in range(K)]
    order = sorted(range(K), key=lambda k: keys[k])
    perm = np.empty(K, dtype=int)
    perm[order] = np.arange(K)
    return perm


@dataclass
class Starts:
    """The result of many runs: the runs, the best, and the distinct final partitions."""
    runs: list
    best_index: int
    partitions: list              # [(key, wcss, count, first start index)], by increasing wcss


def kmeans_best(X: np.ndarray, K: int, n_starts: int, seed_of, max_iter: int = 300) -> Starts:
    """
    n_starts runs of kmeans(), run s from np.random.default_rng(seed_of(s)); the best is the one with the smallest
    WCSS (the first such start). partitions groups the final partitions up to relabelling.
    """
    runs = [kmeans(X, K, np.random.default_rng(seed_of(s)), max_iter) for s in range(n_starts)]
    found = {}
    for s, run in enumerate(runs):
        key = canonical(run.labels)
        if key not in found:
            found[key] = [run.wcss, 0, s]
        found[key][1] += 1
    partitions = sorted(((key, w, c, s) for key, (w, c, s) in found.items()), key=lambda t: (t[1], t[3]))
    best_index = partitions[0][3]
    return Starts(runs, best_index, partitions)


def crosstab(rows: np.ndarray, labels: np.ndarray, row_names, K: int) -> np.ndarray:
    """counts[r, k]: observations with rows == row_names[r] in cluster k (labels 0..K-1)."""
    return np.array([[int(np.sum((rows == name) & (labels == k))) for k in range(K)] for name in row_names])


def cut_heights(Z: np.ndarray, K: int) -> tuple:
    """
    (low, high): a horizontal cut of the dendrogram of the linkage matrix Z at any height strictly between low and
    high gives K clusters (low = the height of the (n - K)-th fusion, high = that of the next one). Valid when the
    heights are monotone (no inversion).
    """
    heights = np.sort(Z[:, 2])
    n = len(Z) + 1
    return float(heights[n - K - 1]), float(heights[n - K])
