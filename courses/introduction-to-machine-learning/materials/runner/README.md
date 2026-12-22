# Runner: simulated pace against distance (Lectures 2-8) and against age (Lecture 9)

Synthetic running data. Pace (min/km) follows a power law in race distance (Kennelly/Riegel), plus, in the Lecture 3 version, an effect of weekly training volume and of terrain (road or trail), plus Gaussian noise. For Lecture 9, pace against age. The generating model is documented in `src/generator.py` (distance) and `scripts/make_runner_age.py` (age).

## Data

| File | Lecture | Written by | Columns |
|---|---|---|---|
| `data/runner_pace.csv` | 2 | `scripts/make_runner.py`, preset `runner_pace`: 12 train + 88 test, seed 24092026 | split, distance_km, pace_min_per_km, true_pace_min_per_km |
| `data/runner_pace_multi.csv` | 3 | `scripts/make_runner.py`, preset `runner_pace_multi`: 30 train + 100 test, seed 29092026 | split, distance_km, weekly_km, terrain, is_trail, pace_min_per_km, true_pace_min_per_km |
| `data/runner_age.csv` | 9 | `scripts/make_runner_age.py`: 150 runners, no split, generator `[19112026, 9]` | age_years, pace_min_per_km, true_pace_min_per_km |

`true_pace_min_per_km` is the true regression function of that dataset, the oracle's view (unknown in practice): the power law alone in `runner_pace.csv`, the full conditional mean (distance, weekly volume, terrain) in `runner_pace_multi.csv`, the illustrative age curve in `runner_age.csv` (the Lecture 9 scripts never read that column). Fit models on the other columns only.

Ages are a mixture of juniors (12 % uniform on 12-22), veterans (10 % uniform on 60-80) and adults (18 + Gamma(4, 6) years, redrawn above 80), continuous; pace = f(age) + N(0, 0.5^2) min/km, with f slower for the youngest and the oldest. The order of the random draws is part of each dataset's definition (see the generators' docstrings). The generators leave an identical file untouched ("Unchanged") and replace a different one only with `OVERWRITE_DATA = True`, so rerunning them checks reproducibility.

The Lecture 7 and 8 scripts write no data: they draw the distance-only model (pace = 4 d^0.1 + N(0, 0.2^2) min/km) in memory, from `np.random.default_rng([random_seed, *indices])`, default `random_seed` = 29102026. The streams are listed in each script's docstring and report; the showcase reports check that their streams coincide with no other.

## Scripts

| Script | Slides | Does |
|---|---|---|
| `scripts/L2_runner_fits.py` | L2 14-35; L3 4-6, 21-32; L4 4, 16, 32-34 | The least-squares line and smoothing splines on `runner_pace.csv`: the training runners alone, with the line, with splines of increasing flexibility, with the test runners, with the true curve; the flexibility sweep (training and test error against the spline penalty). 12 × 8 cm. The slides show these figures in an earlier style (fonts); on the slides, the pace ticks of `L2_runner_train_only` are decimal (4.00 ... 5.50), the script's M:SS. |
| `scripts/L3_joint_density.py` | L3 8-19; L4 3 | The exact joint density p(d, y) as a heatmap, and its colour bar as a separate file; the report checks the normalisation. |
| `scripts/L4_runner_ols.py` | L4 17-26 (recapped in L5-L7) | Least squares in matrix form on `runner_pace_multi.csv`: pace on distance and weekly volume, the fitted plane and the residuals in 3D (14 × 12 cm). The report gives the coefficients with their standard errors, sigma_hat, the rank and condition number of X. Other fits (2D, log distance, terrain) are commented entries. |
| `scripts/L6_runner_knn.py` | L6 32; L7 6 | k-NN regression on `runner_pace.csv` with k = 1 and 5 (fixed, not tuned): step functions drawn over the Lecture 2 scatter, 16 × 10 cm. |
| `scripts/L6_runner_knn_2d.py` | L6 33 | k-NN with two features, distance and weekly volume, standardised: maps of the predicted pace for k = 1 and 5, the training runners on the same colour scale. |
| `scripts/L7_three_datasets.py` | L7 10-15; L8 4-5 | Three datasets of 12 runners from the same model, each with its least-squares line: another D gives another f_hat_D. The report also gives a new pair's squared error under each line and each line's oracle error. |
| `scripts/L7_bias_variance_fits.py` | L7 19-21 | 30 fits on independent training sets of 50 runners, their mean and the true f, for k-NN with k = 1 and 25 and for the line; the report gives the bias and variance at 5 and 35 km. |
| `scripts/L7_bias_variance_knn.py` | L7 22-23; L8 7 | Squared bias, variance and total error of k-NN against 1/k (500 training sets), with the OLS totals as lines; also the closed forms of ESL 7.3 (commented entries). |
| `scripts/L8_split_fraction.py` | L8 12 | What holding out data costs: one pool of 200 runners, k-NN with k = 5, 200 random splits per held-out fraction (10 % to 90 %); the median test error and its 10-90 % band against the fraction. |
| `scripts/L8_showcase.py` | L8 21-28, 32-34; L9 5-6, 9 | Showcase, Act 1, our view only: one dataset (D = 150 runners, D_test = 50 set aside), the line against k-NN with k chosen by 5-fold CV on a grid (k_hat = 15), training and CV error against 1/k with the one-SE rule, the assessment of k-NN(k_hat) on D_test (used once), the residuals of the line and OLS on log distance. The script never touches the true f: its source is scanned for oracle helpers and every use of D_test is logged. Other families (scoreboard, per-fold CV, refolds, subsets) are commented out. `candidates = "three"` runs the same protocol with the Lecture 6 candidates (the line, k-NN with k = 1 and 5). |
| `scripts/L8_showcase_oracle.py` | L8 29-31 | Showcase, Act 2, the oracle's view: the same dataset and fits, now with the true f, sigma and the generalisation error R(f_hat_D). The slide figures show all 200 runners with f ± sigma, and the k_hat fit with the true f and D_test. The report compares the four estimates (training, CV, test, truth), repeats the protocol for n = 12 ... 1000, and checks how typical the test set is. Other families (estimates, curves, learning curve, k_hat against n, optimism, and those of the three-candidate protocol) are commented out. |
| `scripts/L9_age_basis.py` | L9 11-16, 22; L10 4 | Basis functions on `runner_age.csv`: steps (equally spaced intervals), polynomials (degree 1 to 20 of the standardised age) and Gaussian bumps, with training error and 5-fold CV against the number of intervals, the degree and the number of Gaussians. With the defaults CV chooses 15 intervals, degree 6 and M = 7 Gaussians (the slide shows M = 15, set in its `FIGURE_SET` entry). Fits are coloured by role: rigid, chosen, flexible. |
| `scripts/L9_regularisation.py` | L9 25-28; L10 6 | Ridge and the lasso on the degree-20 polynomial basis: the fit at three penalties (lambda = 0, the CV choice lambda_hat = 17.78, and lambda = 1000 with about 2 effective degrees of freedom), training and CV error against lambda, the coefficient paths. Outputs named `L9_age_ridge_*` and `L9_age_lasso_*`. |
| `scripts/make_runner.py`, `scripts/make_runner_age.py` | | The data generators (see above). |
| `checks/L8_check_selection.py` | | Checks of the cross-validation and model-selection code (`common/fitting.py`, `src/selection.py`) against hand-coded versions and closed forms. |
| `checks/L9_check_basis.py` | | Checks of `common/basis.py`: the bases, ridge against least squares and the normal equations, the effective degrees of freedom, penalised logistic regression. |

The exact slide of every figure is in the figure index of `../README.md`.

Shared code in `src/`: `generator.py` (the data-generating process and its presets), `analysis.py` (paths, loading, metrics, pace formatting, figure size, plot styles), `ols.py` (least squares on the multi-feature data, the 2D figure), `plot3d.py` (the 3D figure box), `selection.py` (Lectures 7-8: the in-memory datasets, the candidate models, the oracle error, the cross-validation protocol), `showcase.py` (the code shared by the two showcase scripts, with D_test sealed), `age.py` (Lecture 9: the age data, basis models and their scores).

## Results

Every output name starts with the prefix of its script and records the settings that produced it. Figures are PDF (plus PNG for the joint density and the 3D figures); reports are `.txt` with the same name, tables `.csv`. Fitted curves take their colours from `FIT_COLOR_CYCLE` in `src/analysis.py` (the line orange, then blue, brown, sky blue).
