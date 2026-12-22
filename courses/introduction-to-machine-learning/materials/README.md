# Course materials: code, data and figures

Every figure on the slides that was made by code is made by one script in this folder. Find the figure in the **figure index** at the end of this file (lecture, slide, file, script); the script's docstring then says how the figure is built, from which data, with which settings.

| Example | Lectures | What it is |
|---|---|---|
| [`paris_trees/`](paris_trees/README.md) | 1, 2 | The City of Paris tree inventory (downloaded, not included): sum and product rules, Bayes' theorem, independence. |
| [`runner/`](runner/README.md) | 2-10 | Simulated runners: pace against race distance (with weekly volume and terrain), and pace against age. Regression, k-NN, bias and variance, cross-validation, basis functions, ridge and lasso. |
| [`penguins/`](penguins/README.md) | 2-11 | Palmer Penguins: classification (k-NN, logistic regression, LDA, Bayes classifier), basis functions for the sex of a penguin, PCA, K-means and hierarchical clustering. |
| [`fish/`](fish/README.md) | 11 | Midlines of a swimming larval *Danionella cerebrum*, data from Coraggioso et al. (2026): PCA of the posture ("eigenshapes"). |
| [`ai_detector/`](ai_detector/README.md) | 6, 7 | A synthetic, illustrative "AI-written text detector" (not a real detector): thresholds, confusion matrix, ROC curve. |
| [`curse/`](curse/README.md) | 6 | The geometry of the curse of dimensionality. |
| [`slide_graphics/`](slide_graphics/README.md) | 1-9 | Slide graphics not tied to a dataset: Gaussians, the squared loss, the logistic function, feature maps, small illustrations. |
| [`assets/`](assets/README.md) | 5, 9, 12 | Slide figures that no script makes, kept as files. |

## Layout

```
materials/
├── README.md             this file, with the figure index
├── make_figures.py       rebuilds (or, with CHECK = True, checks) the slide figures of selected lectures
├── figures_manifest.csv  every slide figure made by code: lecture, slides, output, script, variant, sha256, notes
├── lectures.csv          lecture number, title and slide file
├── tools/                figure_index.py (writes the figure index below), template_script.py (skeleton of a figure script)
├── assets/               fixed slide figures that no script makes
├── common/               code shared by every example:
│                         plot_style.py  figure sizes in cm, fonts, colour palettes, canvases with fixed margins, saving
│                         data_io.py     data files never overwritten without a flag, sha256, text reports
│                         fitting.py     least squares, k-NN, standardisation, cross-validation, the one-SE rule
│                         basis.py       polynomial, Gaussian and step bases, ridge, effective degrees of freedom,
│                                        penalised logistic regression (Lecture 9)
│                         pca.py         PCA by SVD, reconstruction, comparison with scikit-learn (Lectures 10-11)
└── <example>/
    ├── README.md         the example: data, scripts, figures
    ├── src/              code shared by several scripts of the example
    ├── scripts/          L<n>_*.py figure scripts (n = the lecture that first uses the figure), make_*.py data generators
    ├── checks/           checks of the shared code (runner, penguins)
    ├── data/             input data
    └── results/          figures, reports (.txt) and tables (.csv) written by the scripts
```

## Environment

Python 3.11 with the versions of `requirements.txt` (at the top of the repository):

```
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

or, with conda-forge:

```
conda create -n ml-course -c conda-forge --override-channels python=3.11 numpy=2.4.6 scipy=1.17.1 pandas=3.0.5 matplotlib-base=3.11.1 scikit-learn=1.9.1 fonttools=4.65.0 pillow=12.3.0 "libblas=*=*openblas" pip
conda activate ml-course
pip install cmcrameri==1.8
```

The recorded sha256 (in `figures_manifest.csv`) and the reports in `results/` come from the conda-forge environment above (OpenBLAS) on macOS, which reproduces them byte for byte. With pip, or on another operating system, the figures look the same, but files can differ in bytes and reports in their last digits, so check mode lists them as different. The files in `results/` are the reference. With other versions the same holds. The Paris trees data (about 109 MB) are not included: `paris_trees/README.md` says how to download them.

## Running a script

Run any script directly, from any folder:

```
python materials/runner/scripts/L4_runner_ols.py
```

Settings are in the config block at the top of each script (`Config` and, for figure scripts, `FIGURE_SET`); there are no command-line arguments. The defaults make exactly the figures on the slides; other figures are listed in `FIGURE_SET`, commented out. Each script puts `materials/` on `sys.path`, so it can import the shared code:

```python
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # materials/
from common.plot_style import new_figure
from runner.src.generator import PRESETS
```

To use the same code in a notebook, add that `sys.path` line (with the path to `materials/`) first.

Scripts end with `plt.show()`, which waits until the plot windows are closed. To run without windows (no display, a batch):

```
MPLBACKEND=Agg python materials/runner/scripts/make_runner.py
```

## Rebuilding and checking the slide figures

`make_figures.py` runs the scripts behind the figures of `figures_manifest.csv`. Edit its config block, then run `python materials/make_figures.py`.

| Setting | Meaning |
|---|---|
| `LECTURES` | lectures to process, e.g. `[5]` or `[1, 2, 3]`; empty: every lecture |
| `CHECK = False` | rebuild: run each script with its defaults, writing to its `results/` folder, and say whether every figure has the manifest's sha256 |
| `CHECK = True` | check: run the same scripts into a temporary folder (`results/` untouched); compare every figure's sha256 with the manifest and every report and table with the copy in `results/`; run the checks of `CHECK_SCRIPTS` and the data generators of `DATA_SCRIPTS` (each must report its data "Unchanged"); check that the figure index is up to date. Exits with code 1 if anything differs or fails |

A full check takes about 5 minutes. The penguins data generators (they download) and `fish/scripts/make_fish.py` (it reads the paper's raw data) are not run by it.

## Conventions

- One script per figure family, `L<n>_<name>.py`, after the lecture that first uses it; data generators are `make_<dataset>.py`; checks are in `<example>/checks/`. `tools/template_script.py` is the skeleton of a figure script.
- The module docstring names the lecture and slides of every figure the script makes, then the data, the method, the layout, the outputs, the randomness and the notation.
- Figure sizes are in cm (`common/plot_style.py`). The figures of a family share one canvas, so they overlay on the slides; `minimal = True` writes the same figure without any text (`<stem>_minimal.pdf`), and the slide adds its own.
- Every script with randomness has a `random_seed`; rerunning with the same settings and versions writes identical files.
- Data files are never overwritten without a flag (`OVERWRITE_DATA`); a rerun that would write identical data says "Unchanged". Figures and reports in `results/` are overwritten.
- Names and labels follow `docs/notations.md`.

## Figure index

Every slide figure made by code, one table per lecture: the slides, the file (under `materials/`), the script, the entry of the script's default figure list that makes it, and notes (how the slide version differs, where it does). Generated from `figures_manifest.csv` by `tools/figure_index.py`. Slide figures that no script makes are listed in `assets/README.md`.

<!-- figure-index:start (generated by tools/figure_index.py from figures_manifest.csv; do not edit) -->

### Lecture 1: Introduction

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 20-23 | `paris_trees/results/L1_trees_marginal_location.pdf` | `paris_trees/scripts/L1_trees_probability.py` | `(Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 22-23, 32-36 | `paris_trees/results/L1_trees_marginal_circumference.pdf` | `paris_trees/scripts/L1_trees_probability.py` | `(Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 24-30 | `paris_trees/results/L1_trees_joint_and_marginals.pdf` | `paris_trees/scripts/L1_trees_probability.py` | `(Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 28-29 | `paris_trees/results/L1_trees_conditionals.pdf` | `paris_trees/scripts/L1_trees_probability.py` | `(Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 37 | `slide_graphics/results/L1_gaussian_fancy_teal.png` | `slide_graphics/scripts/L1_gaussian.py` | `FIGURE_SET: figure='fancy', name='fancy_teal', curve_color='#298C8C', formats=('png',)` |  |

### Lecture 2: Statistical Learning

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 4 | `paris_trees/results/L1_trees_joint_and_marginals.pdf` | `paris_trees/scripts/L1_trees_probability.py` | `(Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 5 | `paris_trees/results/L1_trees_marginal_circumference.pdf` | `paris_trees/scripts/L1_trees_probability.py` | `(Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 6 | `slide_graphics/results/L1_gaussian_fancy_teal.png` | `slide_graphics/scripts/L1_gaussian.py` | `FIGURE_SET: figure='fancy', name='fancy_teal', curve_color='#298C8C', formats=('png',)` |  |
| 14-15, 17-25 | `runner/results/L2_runner_train_only.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: (Config defaults)` | the slide shows this figure in an earlier style; same data and numbers; the slide's pace ticks are decimal (4.00 ... 5.50), the script's M:SS |
| 15, 37-39 | `penguins/results/L2_scatter_only.pdf` | `penguins/scripts/L2_penguins.py` | `FIGURE_SET: model=None` | default matplotlib fonts |
| 18 | `slide_graphics/results/L1_gaussian_fancy_black.png` | `slide_graphics/scripts/L1_gaussian.py` | `FIGURE_SET: figure='fancy', name='fancy_black', curve_color='k', formats=('png',)` |  |
| 26 | `runner/results/L2_runner_train_linear.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: show_linear=True` | the slide shows this figure in an earlier style; same data and numbers |
| 27 | `runner/results/L2_runner_train_splines-lam0.01-75.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: spline_lam=[0.01, 75]` | the slide shows this figure in an earlier style; same data and numbers |
| 28 | `runner/results/L2_runner_train_linear_splines-lam0.01-75.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: show_linear=True, spline_lam=[0.01, 75]` | the slide shows this figure in an earlier style; same data and numbers |
| 29 | `runner/results/L2_runner_train_test_linear_splines-lam0.01-75.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: show_test=True, show_linear=True, spline_lam=[0.01, 75]` | the slide shows this figure in an earlier style; same data and numbers |
| 30-34 | `runner/results/L2_runner_train_test_linear_splines-lam0.01-75_fullaxes.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: show_test=True, show_linear=True, spline_lam=[0.01, 75], axes_from_all=True` | the slide shows this figure in an earlier style; same data and numbers |
| 34-35 | `runner/results/L2_runner_flexibility_sweep.pdf` | `runner/scripts/L2_runner_fits.py` | `(written by every run of the script)` | the slide shows this figure in an earlier style; same data and numbers |
| 40 | `penguins/results/L2_logistic.pdf` | `penguins/scripts/L2_penguins.py` | `FIGURE_SET: model={'kind': 'logistic'}` | default matplotlib fonts |
| 41 | `penguins/results/L2_knn-k5.pdf` | `penguins/scripts/L2_penguins.py` | `FIGURE_SET: model={'kind': 'knn', 'k': 5}` | default matplotlib fonts |
| 42-43 | `penguins/results/L2_knn-k1_test.pdf` | `penguins/scripts/L2_penguins.py` | `FIGURE_SET: model={'kind': 'knn', 'k': 1}, show_test=True` | default matplotlib fonts |
| 42-43 | `penguins/results/L2_knn-k5_test.pdf` | `penguins/scripts/L2_penguins.py` | `FIGURE_SET: model={'kind': 'knn', 'k': 5}, show_test=True` | default matplotlib fonts |
| 42-43 | `penguins/results/L2_logistic_test.pdf` | `penguins/scripts/L2_penguins.py` | `FIGURE_SET: model={'kind': 'logistic'}, show_test=True` | default matplotlib fonts |
| 43 | `penguins/results/L2_flexibility_sweep.pdf` | `penguins/scripts/L2_penguins.py` | `(written by every run of the script)` | default matplotlib fonts |

### Lecture 3: Regression, Part I

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 4 | `penguins/results/L2_scatter_only.pdf` | `penguins/scripts/L2_penguins.py` | `FIGURE_SET: model=None` | default matplotlib fonts |
| 4, 21-23, 27-28 | `runner/results/L2_runner_train_only.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: (Config defaults)` | the slide shows this figure in an earlier style; same data and numbers; the slide's pace ticks are decimal (4.00 ... 5.50), the script's M:SS |
| 5 | `runner/results/L2_runner_train_test_linear_splines-lam0.01-75_fullaxes.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: show_test=True, show_linear=True, spline_lam=[0.01, 75], axes_from_all=True` | the slide shows this figure in an earlier style; same data and numbers |
| 6 | `runner/results/L2_runner_flexibility_sweep.pdf` | `runner/scripts/L2_runner_fits.py` | `(written by every run of the script)` | the slide shows this figure in an earlier style; same data and numbers |
| 8-9, 12-13, 15-19 | `runner/results/L3_joint_density.pdf` | `runner/scripts/L3_joint_density.py` | `FIGURE_SET: (Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 8-9, 12-13, 15-19 | `runner/results/L3_joint_density_colorbar.pdf` | `runner/scripts/L3_joint_density.py` | `FIGURE_SET: (Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 11 | `slide_graphics/results/L3_squared_loss.pdf` | `slide_graphics/scripts/L3_squared_loss.py` | `(Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 27-32 | `slide_graphics/results/L1_gaussian_fancy_black.png` | `slide_graphics/scripts/L1_gaussian.py` | `FIGURE_SET: figure='fancy', name='fancy_black', curve_color='k', formats=('png',)` |  |
| 29-32 | `runner/results/L2_runner_train_true.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: show_true_curve=True` | the slide shows this figure in an earlier style; same data and numbers |

### Lecture 4: Regression, Part II

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 3 | `runner/results/L3_joint_density.pdf` | `runner/scripts/L3_joint_density.py` | `FIGURE_SET: (Config defaults)` | the slide shows this figure in an earlier style; same data and numbers |
| 4 | `runner/results/L2_runner_train_only.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: (Config defaults)` | the slide shows this figure in an earlier style; same data and numbers; the slide's pace ticks are decimal (4.00 ... 5.50), the script's M:SS |
| 16, 32-33 | `runner/results/L2_runner_train_linear.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: show_linear=True` | the slide shows this figure in an earlier style; same data and numbers |
| 17-19, 25-26 | `runner/results/L4_runner_ols_train_distance-weekly_raw_3d_fit_resid_view1.pdf` | `runner/scripts/L4_runner_ols.py` | `FIGURE_SET: regressors=['distance', 'weekly'], distance_transform='raw', show_residuals=True, view_presets={'view1': (20.0, -130.0)}` | the slide shows this figure in an earlier style; same data and numbers |
| 34 | `runner/results/L2_runner_train_linear_true.pdf` | `runner/scripts/L2_runner_fits.py` | `FIGURE_SET: show_linear=True, show_true_curve=True` | the slide shows this figure in an earlier style; same data and numbers |

### Lecture 5: Classification

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 4-5 | `runner/results/L4_runner_ols_train_distance-weekly_raw_3d_fit_resid_view1.pdf` | `runner/scripts/L4_runner_ols.py` | `FIGURE_SET: regressors=['distance', 'weekly'], distance_transform='raw', show_residuals=True, view_presets={'view1': (20.0, -130.0)}` | the slide shows this figure in an earlier style; same data and numbers |
| 8-9, 15 | `penguins/results/L5_idealised_kde-bw2_Adelie-Chinstrap-Gentoo_bl-bd_nodata_minimal.pdf` | `penguins/scripts/L5_bayes_idealised.py` | `FIGURE_SET: show_data=False, show_regions=True, show_curves=True, show_boundaries=True, map_mode='regions', minimal=True` |  |
| 10-14 | `penguins/results/L5_idealised_kde-bw2_Adelie-Chinstrap-Gentoo_bl-bd_nodata_noboundaries_blend-s0.6_minimal.pdf` | `penguins/scripts/L5_bayes_idealised.py` | `FIGURE_SET: show_data=False, show_regions=True, show_curves=True, show_boundaries=False, minimal=True` |  |
| 16 | `penguins/results/L5_idealised_kde-bw2_Adelie-Chinstrap-Gentoo_bl-bd_noregions_nocurves_noboundaries_blend-s0.6_minimal.pdf` | `penguins/scripts/L5_bayes_idealised.py` | `FIGURE_SET: show_data=True, show_regions=False, show_curves=False, show_boundaries=False, minimal=True` |  |
| 20-22 | `penguins/results/L5_logistic1d_Adelie-Chinstrap_bl_nosigmoid_minimal.pdf` | `penguins/scripts/L5_logistic_1d.py` | `FIGURE_SET: show_sigmoid=False, show_threshold=False` |  |
| 23-24 | `slide_graphics/results/L5_logistic_vary_intercept.pdf` | `slide_graphics/scripts/L5_logistic_parameters.py` | `FIGURE_SET: figure='intercept', intercepts=[-4.0, -2.0, 0.0, 2.0], minimal=False` |  |
| 23-24 | `slide_graphics/results/L5_logistic_vary_intercept_minimal.pdf` | `slide_graphics/scripts/L5_logistic_parameters.py` | `FIGURE_SET: figure='intercept', intercepts=[0.0], minimal=True` |  |
| 23-24 | `slide_graphics/results/L5_logistic_vary_slope.pdf` | `slide_graphics/scripts/L5_logistic_parameters.py` | `FIGURE_SET: figure='slope', slopes=[0.5, 1.0, 2.0, 5.0], minimal=False` |  |
| 25-26 | `penguins/results/L5_logistic1d_Adelie-Chinstrap_bl_minimal.pdf` | `penguins/scripts/L5_logistic_1d.py` | `FIGURE_SET: show_threshold=False` |  |
| 27 | `penguins/results/L5_explorer_logistic_Adelie-Chinstrap_bl-bd_trainall_noregions_noboundaries_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='logistic', classes=['Adelie', 'Chinstrap'], show_regions=False, show_boundaries=False` |  |
| 28 | `penguins/results/L5_explorer_logistic_Adelie-Chinstrap_bl-bd_trainall_confidence_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='logistic', classes=['Adelie', 'Chinstrap']` |  |
| 32 | `penguins/results/L5_explorer_lda_Adelie-Chinstrap-Gentoo_bl-bd_trainall_priors-empirical_noregions_noboundaries_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='lda', show_regions=False, show_boundaries=False, show_overlay=False` |  |
| 33 | `penguins/results/L5_explorer_logistic_Adelie-Chinstrap-Gentoo_bl-bd_trainall_confidence_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='logistic'` |  |
| 37-38 | `penguins/results/L5_lda1d_Adelie-Chinstrap_bl_nofitted_noposterior_noboundary_minimal.pdf` | `penguins/scripts/L5_lda_1d.py` | `FIGURE_SET: show_fitted=False, show_posterior=False, show_boundary=False` |  |

### Lecture 6: Local Methods

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 3 | `penguins/results/L5_idealised_kde-bw2_Adelie-Chinstrap-Gentoo_bl-bd_nodata_minimal.pdf` | `penguins/scripts/L5_bayes_idealised.py` | `FIGURE_SET: show_data=False, show_regions=True, show_curves=True, show_boundaries=True, map_mode='regions', minimal=True` |  |
| 5 | `penguins/results/L5_explorer_logistic_Adelie-Chinstrap_bl-bd_trainall_confidence_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='logistic', classes=['Adelie', 'Chinstrap']` |  |
| 8, 12 | `penguins/results/L5_lda1d_Adelie-Chinstrap_bl_nofitted_noposterior_noboundary_minimal.pdf` | `penguins/scripts/L5_lda_1d.py` | `FIGURE_SET: show_fitted=False, show_posterior=False, show_boundary=False` |  |
| 11 | `slide_graphics/results/L1_gaussian_vary_mean_bare.pdf` | `slide_graphics/scripts/L1_gaussian.py` | `FIGURE_SET: figure='vary_mean', bare=True` |  |
| 13 | `penguins/results/L5_lda1d_Adelie-Chinstrap_bl_noposterior_noboundary_minimal.pdf` | `penguins/scripts/L5_lda_1d.py` | `FIGURE_SET: show_posterior=False, show_boundary=False` |  |
| 14 | `penguins/results/L5_lda1d_Adelie-Chinstrap_bl_noboundary_minimal.pdf` | `penguins/scripts/L5_lda_1d.py` | `FIGURE_SET: show_boundary=False` |  |
| 15 | `penguins/results/L5_explorer_lda_Adelie-Chinstrap_bl-bd_trainall_priors-empirical_overlay_confidence_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='lda', classes=['Adelie', 'Chinstrap']` |  |
| 16 | `penguins/results/L5_explorer_lda_Adelie-Chinstrap-Gentoo_bl-bd_trainall_priors-empirical_overlay_confidence_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='lda'` |  |
| 20 | `ai_detector/results/L6_detector_distributions_thr0.5_noshading_logodds_minimal.pdf` | `ai_detector/scripts/L6_detector_distributions.py` | `FIGURE_SET: threshold=0.5, show_shading=False` |  |
| 21 | `ai_detector/results/L6_detector_distributions_thr0.5_logodds_minimal.pdf` | `ai_detector/scripts/L6_detector_distributions.py` | `FIGURE_SET: threshold=0.5` |  |
| 24-25 | `ai_detector/results/L6_detector_threshold_sweep_nothreshold_logodds_minimal.pdf` | `ai_detector/scripts/L6_detector_threshold_sweep.py` | `FIGURE_SET: show_threshold=False` |  |
| 26 | `ai_detector/results/L6_detector_roc_minimal.pdf` | `ai_detector/scripts/L6_detector_roc.py` | `FIGURE_SET: (Config defaults)` |  |
| 28-29 | `penguins/results/L5_explorer_logistic_Adelie-Chinstrap-Gentoo_bl-bd_trainall_confidence_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='logistic'` |  |
| 28-29 | `runner/results/L4_runner_ols_train_distance-weekly_raw_3d_fit_resid_view1.pdf` | `runner/scripts/L4_runner_ols.py` | `FIGURE_SET: regressors=['distance', 'weekly'], distance_transform='raw', show_residuals=True, view_presets={'view1': (20.0, -130.0)}` | the slide shows this figure in an earlier style; same data and numbers |
| 32 | `runner/results/L6_runner_knn-k1-5.pdf` | `runner/scripts/L6_runner_knn.py` | `FIGURE_SET: knn_k=[1, 5]` |  |
| 33 | `runner/results/L6_runner_knn_2d-k1_std_minimal.pdf` | `runner/scripts/L6_runner_knn_2d.py` | `knn_k=[1], scalings=['std']` |  |
| 33 | `runner/results/L6_runner_knn_2d-k5_std_minimal.pdf` | `runner/scripts/L6_runner_knn_2d.py` | `knn_k=[5], scalings=['std']` |  |
| 34 | `penguins/results/L6_compare_knn-k1_Adelie-Chinstrap_bl-bd_trainall_minimal.pdf` | `penguins/scripts/L6_classifier_comparison.py` | `FIGURE_SET: method='knn', k=1` |  |
| 34 | `penguins/results/L6_compare_knn-k5_Adelie-Chinstrap_bl-bd_trainall_minimal.pdf` | `penguins/scripts/L6_classifier_comparison.py` | `FIGURE_SET: method='knn', k=5` |  |
| 35 | `curse/results/L7_curse_boundary.pdf` | `curse/scripts/L7_curse_geometry.py` | `figure_set: 'boundary'` |  |
| 35 | `curse/results/L7_curse_nearest_distance.pdf` | `curse/scripts/L7_curse_geometry.py` | `figure_set: 'nearest_distance'` | the legend entry "half the radius" overlaps the dashed line |
| 35 | `curse/results/L7_curse_side_length.pdf` | `curse/scripts/L7_curse_geometry.py` | `figure_set: 'side_length'` |  |

### Lecture 7: Generalisation, Part I

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 3 | `penguins/results/L5_explorer_lda_Adelie-Chinstrap-Gentoo_bl-bd_trainall_priors-empirical_overlay_confidence_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='lda'` |  |
| 4 | `ai_detector/results/L6_detector_distributions_thr0.5_logodds_minimal.pdf` | `ai_detector/scripts/L6_detector_distributions.py` | `FIGURE_SET: threshold=0.5` |  |
| 5 | `penguins/results/L5_explorer_logistic_Adelie-Chinstrap-Gentoo_bl-bd_trainall_confidence_minimal.pdf` | `penguins/scripts/L5_classifier_explorer.py` | `FIGURE_SET: method='logistic'` |  |
| 5 | `runner/results/L4_runner_ols_train_distance-weekly_raw_3d_fit_resid_view1.pdf` | `runner/scripts/L4_runner_ols.py` | `FIGURE_SET: regressors=['distance', 'weekly'], distance_transform='raw', show_residuals=True, view_presets={'view1': (20.0, -130.0)}` | the slide shows this figure in an earlier style; same data and numbers |
| 6 | `penguins/results/L6_compare_knn-k1_Adelie-Chinstrap_bl-bd_trainall_minimal.pdf` | `penguins/scripts/L6_classifier_comparison.py` | `FIGURE_SET: method='knn', k=1` |  |
| 6 | `penguins/results/L6_compare_knn-k5_Adelie-Chinstrap_bl-bd_trainall_minimal.pdf` | `penguins/scripts/L6_classifier_comparison.py` | `FIGURE_SET: method='knn', k=5` |  |
| 6 | `runner/results/L6_runner_knn-k1-5.pdf` | `runner/scripts/L6_runner_knn.py` | `FIGURE_SET: knn_k=[1, 5]` |  |
| 10-12 | `runner/results/L7_three_datasets_D_minimal.pdf` | `runner/scripts/L7_three_datasets.py` | `figure_set: 'D'` |  |
| 12-15 | `runner/results/L7_three_datasets_Dprime_minimal.pdf` | `runner/scripts/L7_three_datasets.py` | `figure_set: 'Dprime'` |  |
| 12 | `runner/results/L7_three_datasets_Dsecond_minimal.pdf` | `runner/scripts/L7_three_datasets.py` | `figure_set: 'Dsecond'` |  |
| 19-21 | `runner/results/L7_bv_fits-knn1-fits-mean-true_minimal.pdf` | `runner/scripts/L7_bias_variance_fits.py` | `models: 'knn_1'` |  |
| 19-20 | `runner/results/L7_bv_fits-knn25-fits-mean-true_minimal.pdf` | `runner/scripts/L7_bias_variance_fits.py` | `models: 'knn_25'` |  |
| 21 | `runner/results/L7_bv_fits-olsdistance-fits-mean-true_minimal.pdf` | `runner/scripts/L7_bias_variance_fits.py` | `models: 'ols_distance'` |  |
| 22-23 | `runner/results/L7_bv_curves-bias2-variance-reducible-total_minimal.pdf` | `runner/scripts/L7_bias_variance_knn.py` | `curve_layers: ['bias2', 'variance', 'reducible', 'total']` |  |

### Lecture 8: Generalisation, Part II

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 4 | `runner/results/L7_three_datasets_D_minimal.pdf` | `runner/scripts/L7_three_datasets.py` | `figure_set: 'D'` |  |
| 4-5 | `runner/results/L7_three_datasets_Dprime_minimal.pdf` | `runner/scripts/L7_three_datasets.py` | `figure_set: 'Dprime'` |  |
| 4 | `runner/results/L7_three_datasets_Dsecond_minimal.pdf` | `runner/scripts/L7_three_datasets.py` | `figure_set: 'Dsecond'` |  |
| 7 | `runner/results/L7_bv_curves-bias2-variance-reducible-total_minimal.pdf` | `runner/scripts/L7_bias_variance_knn.py` | `curve_layers: ['bias2', 'variance', 'reducible', 'total']` |  |
| 12 | `runner/results/L8_split_fraction-median-band-splits-reference.pdf` | `runner/scripts/L8_split_fraction.py` | `figure_set: (Config defaults)` |  |
| 21 | `runner/results/L8_showcase_data-D-test-black_minimal.pdf` | `runner/scripts/L8_showcase.py` | `data_layers: show_D=True, show_test=True, test_black=True` |  |
| 22 | `runner/results/L8_showcase_data-D-test-note_minimal.pdf` | `runner/scripts/L8_showcase.py` | `data_layers: show_D=True, show_test=True, show_split_note=True` |  |
| 23 | `runner/results/L8_showcase_curve-train-linetrain-marks_minimal.pdf` | `runner/scripts/L8_showcase.py` | `curve_layers: show_train=True, show_line_train=True, show_marks=True` |  |
| 23 | `runner/results/L8_showcase_fits-olsd-knn1-knnhat-knn50_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('ols_distance', 'knn1', 'knn_hat', 'knn50')` |  |
| 24 | `runner/results/L8_showcase_curve-train-linetrain-marks-cv-folds-linecv-nose_minimal.pdf` | `runner/scripts/L8_showcase.py` | `curve_layers: show_train=True, show_line_train=True, show_marks=True, show_cv=True, show_line_cv=True, show_folds=True, no_se=True` |  |
| 24 | `runner/results/L8_showcase_data-folds_minimal.pdf` | `runner/scripts/L8_showcase.py` | `data_layers: show_folds_all=True` |  |
| 25 | `runner/results/L8_showcase_curve-train-linetrain-marks-cv-linecv_minimal.pdf` | `runner/scripts/L8_showcase.py` | `curve_layers: show_train=True, show_line_train=True, show_marks=True, show_cv=True, show_line_cv=True` |  |
| 25 | `runner/results/L8_showcase_fits-knn1_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('knn1',)` |  |
| 25 | `runner/results/L8_showcase_fits-knn50_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('knn50',)` |  |
| 25-26 | `runner/results/L8_showcase_fits-knnhat_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('knn_hat',)` |  |
| 25, 32 | `runner/results/L8_showcase_fits-olsd_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('ols_distance',)` |  |
| 26 | `runner/results/L8_showcase_curve-train-linetrain-marks-cv-linecv-onese-band-regions_minimal.pdf` | `runner/scripts/L8_showcase.py` | `curve_layers: show_train=True, show_line_train=True, show_marks=True, show_cv=True, show_line_cv=True, show_regions=True, show_one_se=True` |  |
| 26 | `runner/results/L8_showcase_fits-knn20_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('knn20',)` |  |
| 26 | `runner/results/L8_showcase_fits-knn5_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('knn5',)` |  |
| 27-28 | `runner/results/L8_showcase_assess-fit-test-gaps_minimal.pdf` | `runner/scripts/L8_showcase.py` | `assess_layers: show_fit=True, show_test=True, show_gaps=True` |  |
| 29 | `runner/results/L8_reveal_data-all-truef-band_minimal.pdf` | `runner/scripts/L8_showcase_oracle.py` | `data_layers: show_all=True, show_truth=True, show_noise_band=True` |  |
| 30-31 | `runner/results/L8_reveal_fit-knnhat-truef-test_minimal.pdf` | `runner/scripts/L8_showcase_oracle.py` | `fit_layers: show_test=True` |  |
| 32 | `runner/results/L8_showcase_residuals-olsd-binned_minimal.pdf` | `runner/scripts/L8_showcase.py` | `residual_layers: show_binned=True` |  |
| 33 | `runner/results/L8_showcase_fits-olslogd_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('ols_log_distance',)` |  |
| 33 | `runner/results/L8_showcase_logx_fit-points-logx_minimal.pdf` | `runner/scripts/L8_showcase.py` | `logx_fit_layers: show_points=True, show_logx_fit=True` |  |
| 34 | `runner/results/L8_showcase_curve-cv-linecv-logcv_minimal.pdf` | `runner/scripts/L8_showcase.py` | `curve_layers: show_cv=True, show_line_cv=True, show_log_cv=True` |  |

### Lecture 9: Structured Flexibility

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 5 | `runner/results/L8_showcase_curve-train-linetrain-marks-cv-linecv_minimal.pdf` | `runner/scripts/L8_showcase.py` | `curve_layers: show_train=True, show_line_train=True, show_marks=True, show_cv=True, show_line_cv=True` |  |
| 5 | `runner/results/L8_showcase_fits-knn1_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('knn1',)` |  |
| 5 | `runner/results/L8_showcase_fits-knnhat_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('knn_hat',)` |  |
| 5, 9 | `runner/results/L8_showcase_fits-olsd_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('ols_distance',)` |  |
| 6 | `runner/results/L8_showcase_fits-olslogd_minimal.pdf` | `runner/scripts/L8_showcase.py` | `fit_sets: ('ols_log_distance',)` |  |
| 6, 9 | `runner/results/L8_showcase_logx_fit-points-logx_minimal.pdf` | `runner/scripts/L8_showcase.py` | `logx_fit_layers: show_points=True, show_logx_fit=True` |  |
| 10 | `slide_graphics/results/L9_feature_map-feature-boundary.pdf` | `slide_graphics/scripts/L9_feature_map.py` | `FIGURE_SET: panel='feature', layers=('boundary',)` | the slide file has the same canvas (7.3 x 7.1 cm), points and boundary, its plot area about 1 mm off; the left panel of slide 10 (L9_feature_map-input-basis-linear) is in assets/L9/ |
| 11 | `runner/results/L9_age_data_minimal.pdf` | `runner/scripts/L9_age_basis.py` | `FIGURE_SET: family='data'` |  |
| 12 | `runner/results/L9_age_poly-d1-20_minimal.pdf` | `runner/scripts/L9_age_basis.py` | `FIGURE_SET: family='poly', degrees=(1, 20)` |  |
| 13 | `runner/results/L9_age_poly-d6_minimal.pdf` | `runner/scripts/L9_age_basis.py` | `FIGURE_SET: family='poly', degrees=('cv',)` |  |
| 13 | `runner/results/L9_age_poly_cv-train-cv_minimal.pdf` | `runner/scripts/L9_age_basis.py` | `FIGURE_SET: family='poly_cv', layers=('train', 'cv')` |  |
| 14 | `runner/results/L9_age_step-n3-points-cuts-fit_minimal.pdf` | `runner/scripts/L9_age_basis.py` | `FIGURE_SET: family='step', n=3, layers=('points', 'cuts', 'fit')` |  |
| 15 | `runner/results/L9_age_step-n15-points-cuts-fit_minimal.pdf` | `runner/scripts/L9_age_basis.py` | `FIGURE_SET: family='step', n='cv', layers=('points', 'cuts', 'fit')` |  |
| 16 | `runner/results/L9_age_gauss_fit-M15-points-components-fit_minimal.pdf` | `runner/scripts/L9_age_basis.py` | `FIGURE_SET: family='gauss_fit', set=15, role='chosen', layers=('points', 'components', 'fit')` | M = 15 (s = 5 y) drawn in the chosen colour (the CV minimum is M = 7, set='chosen') |
| 16 | `slide_graphics/results/L1_gaussian_fancy_black.png` | `slide_graphics/scripts/L1_gaussian.py` | `FIGURE_SET: figure='fancy', name='fancy_black', curve_color='k', formats=('png',)` |  |
| 17 | `penguins/results/L9_sex_data-sex_minimal.pdf` | `penguins/scripts/L9_sex_basis.py` | `FIGURE_SET: family='data', layers=('sex',)` |  |
| 18, 20 | `penguins/results/L9_sex_logodds-poly1-mask_minimal.pdf` | `penguins/scripts/L9_sex_basis.py` | `FIGURE_SET: family='logodds', model=('poly', 1), layers=('mask',)` |  |
| 19-20 | `penguins/results/L9_sex_logodds-poly2-mask_minimal.pdf` | `penguins/scripts/L9_sex_basis.py` | `FIGURE_SET: family='logodds', model=('poly', 2), layers=('mask',)` |  |
| 20 | `penguins/results/L9_sex_poly-d3-proba-boundary-mask_minimal.pdf` | `penguins/scripts/L9_sex_basis.py` | `FIGURE_SET: family='poly', degree='cv', layers=('proba', 'boundary', 'mask')` |  |
| 20 | `penguins/results/L9_sex_poly-d6-proba-boundary-mask_minimal.pdf` | `penguins/scripts/L9_sex_basis.py` | `FIGURE_SET: family='poly', degree=6, layers=('proba', 'boundary', 'mask')` |  |
| 22 | `runner/results/L9_age_poly-d1-6-20_minimal.pdf` | `runner/scripts/L9_age_basis.py` | `FIGURE_SET: family='poly', degrees=(1, 'cv', 20)` |  |
| 25 | `runner/results/L9_age_ridge_fit-lam0_minimal.pdf` | `runner/scripts/L9_regularisation.py` | `FIGURE_SET: family='fit', penalties=('zero',)` |  |
| 25 | `runner/results/L9_age_ridge_fit-df2_minimal.pdf` | `runner/scripts/L9_regularisation.py` | `FIGURE_SET: family='fit', penalties=('rigid',)` |  |
| 26-27 | `runner/results/L9_age_ridge_fit-lamhat_minimal.pdf` | `runner/scripts/L9_regularisation.py` | `FIGURE_SET: family='fit', penalties=('cv',)` |  |
| 26 | `runner/results/L9_age_ridge_cv-lambda-train-cv_minimal.pdf` | `runner/scripts/L9_regularisation.py` | `FIGURE_SET: family='cv', x_axis='lambda', layers=('train', 'cv')` |  |
| 26, 28 | `runner/results/L9_age_ridge_path_minimal.pdf` | `runner/scripts/L9_regularisation.py` | `FIGURE_SET: family='path'` |  |
| 28 | `runner/results/L9_age_lasso_path_minimal.pdf` | `runner/scripts/L9_regularisation.py` | `FIGURE_SET: family='lasso_path'` |  |
| 31 | `penguins/results/L9_sex_ridge_map-lam0-proba-boundary-mask_minimal.pdf` | `penguins/scripts/L9_sex_ridge.py` | `FIGURE_SET: family='map', penalty='zero', layers=('proba', 'boundary', 'mask')` | lambda = 0: this fit has no maximum-likelihood solution (the optimiser stops); its empty corners can look different from one machine to another |
| 31 | `penguins/results/L9_sex_ridge_map-lamhat-proba-boundary-mask_minimal.pdf` | `penguins/scripts/L9_sex_ridge.py` | `FIGURE_SET: family='map', penalty='cv', layers=('proba', 'boundary', 'mask')` |  |
| 31 | `penguins/results/L9_sex_ridge_map-large-proba-boundary-mask_minimal.pdf` | `penguins/scripts/L9_sex_ridge.py` | `FIGURE_SET: family='map', penalty='large', layers=('proba', 'boundary', 'mask')` |  |
| 31 | `penguins/results/L9_sex_ridge_path_minimal.pdf` | `penguins/scripts/L9_sex_ridge.py` | `FIGURE_SET: family='path'` |  |
| 34 | `slide_graphics/results/L9_illu_regspline-points-knots-pieces.pdf` | `slide_graphics/scripts/L9_card_illustrations.py` | `FIGURE_SET: card='regspline', layers=('points', 'knots', 'pieces')` |  |
| 35 | `slide_graphics/results/L9_illu_smoothspline-points-wild-chosen-line.pdf` | `slide_graphics/scripts/L9_card_illustrations.py` | `FIGURE_SET: card='smoothspline', layers=('points', 'wild', 'chosen', 'line')` |  |
| 36 | `slide_graphics/results/L9_illu_loess-points-window-local-curve.pdf` | `slide_graphics/scripts/L9_card_illustrations.py` | `FIGURE_SET: card='loess', layers=('points', 'window', 'local', 'curve')` |  |
| 37 | `slide_graphics/results/L9_illu_forest-tree1.pdf` | `slide_graphics/scripts/L9_card_illustrations.py` | `FIGURE_SET: card='forest', layers=('tree1',)` |  |
| 37 | `slide_graphics/results/L9_illu_forest-tree2.pdf` | `slide_graphics/scripts/L9_card_illustrations.py` | `FIGURE_SET: card='forest', layers=('tree2',)` |  |
| 37 | `slide_graphics/results/L9_illu_forest-tree3.pdf` | `slide_graphics/scripts/L9_card_illustrations.py` | `FIGURE_SET: card='forest', layers=('tree3',)` |  |
| 37 | `slide_graphics/results/L9_illu_forest-vote.pdf` | `slide_graphics/scripts/L9_card_illustrations.py` | `FIGURE_SET: card='forest', layers=('vote',)` |  |
| 37 | `slide_graphics/results/L9_illu_svm-margin.pdf` | `slide_graphics/scripts/L9_card_illustrations.py` | `FIGURE_SET: card='svm-margin', layers=('margin',)` |  |

### Lecture 10: Principal Components

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 4 | `runner/results/L9_age_poly-d1-20_minimal.pdf` | `runner/scripts/L9_age_basis.py` | `FIGURE_SET: family='poly', degrees=(1, 20)` |  |
| 5 | `penguins/results/L9_sex_logodds-poly2-mask_minimal.pdf` | `penguins/scripts/L9_sex_basis.py` | `FIGURE_SET: family='logodds', model=('poly', 2), layers=('mask',)` |  |
| 6 | `runner/results/L9_age_ridge_path_minimal.pdf` | `runner/scripts/L9_regularisation.py` | `FIGURE_SET: family='path'` |  |
| 16-19 | `penguins/results/L10_penguin_pca_points_minimal.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='points'` | the slide file differs only in its metadata (matplotlib version) |
| 20-26, 30-31 | `penguins/results/L10_penguin_pca_axes_minimal.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='axes'` | minimal has no PC arrows (they are annotations): the slides draw the arrows and labels (the points and the mean only); the slide file differs only in its metadata (matplotlib version) |
| 30, 32-34 | `penguins/results/L10_penguin_pca_scores_minimal.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='scores'` | the slide file differs only in its metadata (matplotlib version) |
| 33-34 | `penguins/results/L10_penguin_pca_pve.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='pve', minimal=False` | full version (with its text) |

### Lecture 11: Clustering

| Slide | Figure file | Script | Variant | Notes |
|---|---|---|---|---|
| 5, 9, 10, 13 | `penguins/results/L10_penguin_pca_axes_minimal.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='axes'` | minimal has no PC arrows (they are annotations): the slides draw the arrows and labels (the points and the mean only); the slide file differs only in its metadata (matplotlib version) |
| 6-7 | `penguins/results/L10_penguin_pca_scores_minimal.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='scores'` | the slide file differs only in its metadata (matplotlib version) |
| 7 | `penguins/results/L10_penguin_pca_pve.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='pve', minimal=False` | full version (with its text) |
| 11 | `penguins/results/L10_penguin_pca_three_lines_minimal.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='three_lines'` | the slide file differs only in its metadata (matplotlib version) |
| 11 | `penguins/results/L10_penguin_pca_variance_vs_angle_marked_minimal.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='variance_vs_angle_marked'` | the slide file differs only in its metadata (matplotlib version) |
| 12 | `penguins/results/L10_penguin_pca_raw_vs_standardised_minimal.pdf` | `penguins/scripts/L10_penguin_pca.py` | `FIGURE_SET: figure='raw_vs_standardised'` | placed twice, cropped to one panel each; minimal has no PC arrows (they are annotations): the slides draw the arrows and labels; the slide file differs only in its metadata (matplotlib version) |
| 15 | `fish/results/L11_fish_pca_pve_bars_minimal.pdf` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='pve_bars'` |  |
| 16-17 | `fish/results/L11_fish_pca_pve_minimal.pdf` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='pve'` |  |
| 17 | `fish/results/L11_fish_pca_eigenshapes_rows-k3_minimal.pdf` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='eigenshapes_rows', modes=3` | drawn at x̄ ± 1.2756 v_k; the slide 17 caption says x̄ ± v_k |
| 18 | `fish/results/L11_fish_pca_eigenfish-mode1_minimal.pdf` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='eigenfish', mode=1` | drawn at x̄ ± 1.2756 v_k; the slide 17 caption says x̄ ± v_k; the slide file is a copy re-exported by Preview (Quartz): same page (9.0 x 4.5 cm), no visible difference |
| 18 | `fish/results/L11_fish_pca_eigenfish-mode2_minimal.pdf` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='eigenfish', mode=2` | drawn at x̄ ± 1.2756 v_k; the slide 17 caption says x̄ ± v_k; the slide file is a copy re-exported by Preview (Quartz): same page (9.0 x 4.5 cm), no visible difference |
| 18 | `fish/results/L11_fish_pca_eigenfish-mode3_minimal.pdf` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='eigenfish', mode=3` | drawn at x̄ ± 1.2756 v_k; the slide 17 caption says x̄ ± v_k; the slide file is a copy re-exported by Preview (Quartz): same page (9.0 x 4.5 cm), no visible difference |
| 18 | `fish/results/L11_fish_pca_decomposition-q3_minimal.pdf` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='decomposition', layer=3` |  |
| 18 | `fish/results/L11_fish_pca_error_vs_q.pdf` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='error_vs_q', minimal=False` | full version (with its text) |
| 18 | `fish/results/L11_fish_decomposition_build.gif` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='decomposition_gif'` |  |
| 19 | `fish/results/L11_fish_anim_real_vs_q3_minimal.gif` | `fish/scripts/L11_fish_pca.py` | `FIGURE_SET: figure='animation'` |  |
| 21-23, 28 | `penguins/results/L11_penguin_kmeans_std_points_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='std_points'` |  |
| 25 | `penguins/results/L11_penguin_kmeans_partitions_pair_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='partitions_pair'` |  |
| 26 | `penguins/results/L11_penguin_kmeans_reconstruction_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='reconstruction'` |  |
| 27 | `penguins/results/L11_penguin_kmeans_anim_minimal.gif` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='animation'` |  |
| 28 | `penguins/results/L11_penguin_kmeans_steps-01-init_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='steps'` |  |
| 28 | `penguins/results/L11_penguin_kmeans_steps-02-1a-centroids_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='steps'` |  |
| 28 | `penguins/results/L11_penguin_kmeans_steps-03-1b-assign_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='steps'` |  |
| 28 | `penguins/results/L11_penguin_kmeans_steps-04-2a-centroids_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='steps'` |  |
| 28 | `penguins/results/L11_penguin_kmeans_steps-05-2b-assign_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='steps'` |  |
| 28 | `penguins/results/L11_penguin_kmeans_steps-06-3a-centroids_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='steps'` |  |
| 28 | `penguins/results/L11_penguin_kmeans_steps-07-3b-assign_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='steps'` |  |
| 28 | `penguins/results/L11_penguin_kmeans_steps-08-4a-centroids-final_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='steps'` |  |
| 29 | `penguins/results/L11_penguin_kmeans_multiple_starts_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='multiple_starts'` |  |
| 30 | `penguins/results/L11_penguin_kmeans_raw_vs_std_minimal.pdf` | `penguins/scripts/L11_penguin_kmeans.py` | `FIGURE_SET: figure='raw_vs_std'` |  |
| 32 | `penguins/results/L11_penguin_hierarchical_anim_points_minimal.gif` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='animation', anim_show_tree=False` |  |
| 33 | `penguins/results/L11_penguin_hierarchical_anim_minimal.gif` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='animation'` |  |
| 33-34 | `penguins/results/L11_penguin_hierarchical_anim_still_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='animation'` |  |
| 34 | `penguins/results/L11_penguin_hierarchical_steps-0_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='steps'` |  |
| 34 | `penguins/results/L11_penguin_hierarchical_steps-1_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='steps'` |  |
| 34 | `penguins/results/L11_penguin_hierarchical_steps-2_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='steps'` |  |
| 34 | `penguins/results/L11_penguin_hierarchical_steps-3_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='steps'` |  |
| 34 | `penguins/results/L11_penguin_hierarchical_steps-4_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='steps'` |  |
| 34 | `penguins/results/L11_penguin_hierarchical_steps-5_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='steps'` |  |
| 34 | `penguins/results/L11_penguin_hierarchical_steps-6_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='steps'` |  |
| 34 | `penguins/results/L11_penguin_hierarchical_steps-7_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='steps'` |  |
| 35-36 | `penguins/results/L11_penguin_hierarchical_cut-k2_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='cut'` |  |
| 35-36 | `penguins/results/L11_penguin_hierarchical_cut-k3_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='cut'` |  |
| 37 | `penguins/results/L11_penguin_hierarchical_linkage_full_black_minimal.pdf` | `penguins/scripts/L11_penguin_hierarchical.py` | `FIGURE_SET: figure='linkage_full', linkage_full_colour=False` |  |
| 38 | `penguins/results/L11_penguin_reveal3-c-species_minimal.pdf` | `penguins/scripts/L11_penguin_reveal.py` | `(Config defaults)` |  |

<!-- figure-index:end -->

## Credits

Author: Vito Dichio, AI Fellow of PR[AI]RIE-PSL.

The code was written with Claude Code, under the author's direction, and reviewed by the author.
