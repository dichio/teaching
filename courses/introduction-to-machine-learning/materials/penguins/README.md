# Penguins: real data from classification to clustering (Lectures 2-11)

The Palmer Penguins data (Adelie, Chinstrap, Gentoo): K. B. Gorman, T. D. Williams and W. R. Fraser, "Ecological sexual dimorphism and environmental variability within a community of Antarctic penguins (genus *Pygoscelis*)", *PLoS ONE* 9(3), e90081, 2014, distributed by the [palmerpenguins](https://allisonhorst.github.io/palmerpenguins/) package.

## Data

| File | Used by | Content |
|---|---|---|
| `data/penguins_raw.csv` | Lectures 5-11 | the upstream CSV as downloaded (`scripts/make_penguins_raw.py`): 344 rows; the scripts read this file, never the network |
| `data/penguins_chinstrap_train.csv`, `_test.csv` | Lectures 2-3 | a class-balanced subset, Chinstrap against the other two species on bill length and bill depth: 136 rows, 20 train and 116 test (`scripts/make_penguins_chinstrap.py`, seed 24092026) |

The raw snapshot:

| | |
|---|---|
| source | `https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv` |
| downloaded | 2026-10-17 |
| sha256 | `f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93` |
| size | 15 241 bytes, 344 rows + header |

`src/data.py` `load_penguins()` checks the sha256, drops the 2 rows with missing body measurements and keeps 342 penguins (Adelie 151, Chinstrap 68, Gentoo 123). The upstream file can change: `make_penguins_raw.py` never replaces the snapshot without `OVERWRITE_DATA = True`. `make_penguins_chinstrap.py` downloads the upstream file itself rather than reading the snapshot (it falls back to a local cache, which does not exist); the download currently reproduces the tracked CSVs exactly.

## Scripts

| Script | Slides | Does |
|---|---|---|
| `scripts/L2_penguins.py` | L2 15, 37-43; L3 4 | Chinstrap against the others: the scatter, logistic regression and k-NN decision maps, train and test, the k-NN flexibility sweep. Uses matplotlib's default font sizes, as on the slides. |
| `scripts/L5_classifier_explorer.py` | L5 27-28, 32-33; L6 5, 15-16, 28-29; L7 3, 5 | Logistic regression, LDA, QDA and naive Bayes with p = 1 or 2 features and 2 or 3 species: decision regions and boundaries, optional class means and covariance ellipses, posterior maps, train and test errors. |
| `scripts/L5_bayes_idealised.py` | L5 8-16; L6 3 | The Bayes classifier of a smooth class model (Gaussian or KDE) fitted on all the data: the regions where prior × density is largest, coloured by the posterior; the report gives the model's Bayes error. Labelled "illustrative": it is the Bayes classifier of the fitted model, not of the true distributions. |
| `scripts/L5_logistic_1d.py` | L5 20-22, 25-26 | Adelie against Chinstrap on bill length as a 0/1 target (as in ISL Fig. 4.2), with the fitted logistic curve. |
| `scripts/L5_lda_1d.py` | L5 37-38; L6 8, 12-14 | Its LDA counterpart: the class histograms, the fitted Gaussian densities, the posterior, the boundary, in layers. |
| `scripts/L6_classifier_comparison.py` | L6 34; L7 6 | k-NN with k = 1 and 5 (fixed, not tuned) on the layout of the explorer, so the figures overlay. |
| `scripts/L9_sex_basis.py` | L9 17-20; L10 5 | The sex of a penguin (male = 1) from bill length and body mass, all species (`load_sex_data()`: 333 penguins): logistic regression on polynomial and Gaussian bases, the log-odds and decision maps, 5-fold CV cross-entropy against the degree. |
| `scripts/L9_sex_ridge.py` | L9 31 | Penalised logistic regression on the degree-10 basis: the maps at lambda = 0, lambda_hat = 0.562 and lambda = 100, and the coefficient path. |
| `scripts/L10_penguin_pca.py` | L10 16-34; L11 5-13 | PCA in two dimensions on bill length and flipper length (mm, centred, not standardised): the scatter, the mean, the scores, the PVE, the variance of the projections against the angle of the line; raw against standardised on flipper length and body mass. |
| `scripts/L11_penguin_kmeans.py` | L11 21-30 | K-means (ISL Algorithm 12.2) with K = 3 on bill length and flipper length, standardised: a random against the best partition, the reconstruction by the centroids, one run step by step and as a GIF, the best partition against a local optimum, raw against standardised units. |
| `scripts/L11_penguin_hierarchical.py` | L11 32-37 | Complete-linkage clustering (ISL 12.4.2): the 8 fusions of 9 penguins as GIFs and layers, the dendrogram of all 342 penguins cut at K = 2 and 3, the four linkages. |
| `scripts/L11_penguin_reveal.py` | L11 38 | The reveal: K-means clusters, complete-linkage clusters and the species side by side; the cross-tables in `results/L11_penguin_reveal_crosstables.csv`. |
| `scripts/make_penguins_raw.py`, `scripts/make_penguins_chinstrap.py` | | The data generators (they download). |
| `checks/L5_check_assumptions.py` | | Checks the assumptions of the Lecture 5 methods on the data (normality, shared covariances, separability); report `results/findings.md`. |
| `checks/L10_check_pca.py` | | Checks `common/pca.py` on the penguin data (orthonormal V, diagonal V^T S V, eigenvalues summing to the trace, agreement with scikit-learn). |
| `checks/L11_check_clusters.py` | | Checks the clustering code (ISL 12.17 = 12.18, the objective never increasing, agreement with scikit-learn, complete linkage against brute force) and the numbers the slides quote. |

The exact slide of every figure is in the figure index of `../README.md`.

## Methods and layout

- `src/models.py` `fit_classifier()`: one interface for logistic regression (binary or multinomial, unpenalised), LDA, QDA, naive Bayes (Gaussian) and k-NN (features standardised with the training statistics, a fixed k). LDA, QDA and naive Bayes use the textbook estimates (ESL 4.3), so the ellipses drawn are the covariances the classifier uses: LDA pooled with 1/(n - K), QDA and naive Bayes per class with 1/(n_k - 1). Priors are the empirical class shares unless `priors = "equal"`.
- `src/plotting.py`: a square plot area of fixed size, the same limits and ticks for a feature in every figure (from all three species), fixed margins in cm, so the figures of a lecture overlay. `minimal = True` keeps the plot area and drops all text.
- Species colours (`SPECIES_COLORS` in `common/plot_style.py`): Adelie `#ff6e02`, Chinstrap `#bf5cca`, Gentoo `#0f7274`. The pale region tints of two species can be hard to tell apart under colour-vision deficiency, so every shaded region also has its boundary drawn as a black line.
- `src/sex.py` (Lecture 9): the inputs standardised with the training statistics, a polynomial or Gaussian basis, logistic regression minimising -log L + lambda ||beta||^2 with an unpenalised intercept (`common/basis.py`), 5-fold CV (`[19112026, 9, 2]`), and the maps: P(male | x) or the log-odds, the boundary P = 1/2, penguins coloured by sex with a marker per species, map points far from every penguin masked in white.
- `src/clustering.py` (Lecture 11): K-means, W(C_k), the cross-table, the cut heights of a dendrogram; `src/cluster_figures.py` the data (standardised with the 1/n standard deviation, drawn on -3..3), the drawing and the GIF writer; `src/hierarchy.py` the subsamples and the dendrogram drawing.

## Main results (details in each report)

- Lecture 9: unpenalised polynomials have their minimum CV cross-entropy at degree 3 (0.513); fits from degree 7 on do not converge (the classes become separable). Ridge on degree 10: lambda_hat = 0.562, CV cross-entropy 0.459, CV error rate 0.150.
- Lecture 10, bill length and flipper length: correlation 0.656; PC1 at 74.5 degrees from the bill-length axis; eigenvalues 211.1 and 15.8 mm^2 (S = (1/n) X^T X), PVE 93.0 % and 7.0 %. On flipper length (mm) and body mass (g), PC1 is 0.88 degrees from the body-mass axis with PVE 99.99 %; standardised, the PCs are at ±45 degrees. The `scores` report works through the example of L10 slide 32 (penguin row 337: z_i1 = 9.03 mm).
- Lecture 11: K-means with K = 3 and 100 starts (start s from `default_rng([5122026, 3, s])`): 96 starts reach the best partition, W = 315.63, sizes 151, 64, 127; the others end in two local optima (W = 412.12 and 412.19). Clusters are numbered by their centroid's flipper length. Complete linkage on all 342 penguins: 151, 191 (K = 2) and 151, 57, 134 (K = 3). Against the species, 15 penguins (4.4 %) are not in the majority species of their K-means cluster, 23 (6.7 %) for complete linkage, 55 (16.1 %) for K-means on the raw units.

Randomness: the Lecture 2 subset and split (seed 24092026), the train/test splits of the Lecture 5-6 scripts when `train_fraction` < 1, the small vertical jitter of the 1D figures, the Lecture 9 folds, the Lecture 10 subset of projected penguins and the Lecture 11 starts and subsamples, each with a `random_seed` in the script's `Config`.
