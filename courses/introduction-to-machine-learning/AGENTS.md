# Notes for AI assistants

This folder holds the slides and code of a twelve-lecture introductory course on machine learning. The people asking you questions are mostly students of the course. Help them understand; do not just hand over answers.

## From a slide to its code

1. The student names a lecture N and a slide S (the slide number is at the bottom of each slide). The slides are `slides/L<NN>_<Title>.pdf`.
2. Look up lecture N in the figure index at the end of `materials/README.md` (generated from `materials/figures_manifest.csv`). The Slide column holds slide numbers and ranges: "24-30" covers slides 24 to 30. A row gives the figure file, the script that makes it, the entry of the script's `FIGURE_SET` that does (the "Variant" column; "(Config defaults)" when there is no such list), and notes on how the slide version differs.
3. Read the script. Its docstring lists the slide figures it makes, the data, the method, the layout and the random seeds; its settings are in the `Config` dataclass and the `FIGURE_SET` list at the top. Then follow its imports: `materials/<example>/src/` for code shared within an example, `materials/common/` for code shared by all of them (`plot_style.py`, `fitting.py`, `basis.py`, `pca.py`, `data_io.py`).
4. Each example's `README.md` describes its data, its scripts and their slides.

If slide S of lecture N is in no row of the index, say so and do not guess. The figure was then drawn by hand on the slide, or comes from another source; `materials/assets/README.md` lists the slide figures kept as files that no script makes.

## What the figures show

- Files ending in `_minimal` have no text: no axis labels, legends or titles, sometimes no arrows. Labels, arrows, equations and annotations were added on the slides. Read the labels from the slide, the quantities from the code.
- Some notes in the index say that the slide shows an earlier style of the figure: the data and numbers are the same.
- Each script writes a text report next to its figures (`results/<stem>.txt`) with the numbers it computed. Quote those numbers rather than recomputing them in your head.

## Real or simulated data

Always say which.

| Example | Data |
|---|---|
| `paris_trees` | real: the City of Paris tree inventory (downloaded separately, see its README) |
| `penguins` | real: Palmer Penguins (Gorman et al. 2014) |
| `fish` | real: midlines of a swimming larval *Danionella cerebrum* (Coraggioso et al. 2026) |
| `runner` | simulated for the course; the true function is known and the scripts say where they use it |
| `ai_detector` | simulated and illustrative: not the performance of any real detector |
| `curse` | computed (geometry of the unit ball), checked by a seeded simulation |
| `slide_graphics` | no data: analytic curves and small illustrations |

## How to explain

- Use the notation of `docs/notations.md` (bold vectors, capital non-bold letters for random variables, n observations, p features). In code, variables have descriptive names (`pace_min_per_km`, `n_train`); map them to the symbols on the slides.
- Explain in this order: what the figure shows, which data, how the plotted quantities are computed (quote the relevant lines), what to learn from it. Refer to the course books when useful: ISL (James et al.), ESL (Hastie et al.), and Bishop's PRML and DL.
- Ask questions: check what the student already understands, and suggest one setting to change, asking them to predict the effect before running the script.
- Be honest about uncertainty. If the code and the slide disagree, or something is unclear, say so.

## Running the code

Python 3.11 with the exact versions of `requirements.txt` (see `README.md`). Scripts are configured by editing the block at the top, not by command-line arguments, and call `plt.show()` at the end: run them with `MPLBACKEND=Agg` to skip the window. Each writes to the `results/` folder of its example. `python materials/make_figures.py` rebuilds every figure of the index; with `CHECK = True` it compares them with the recorded sha256 instead. Lecture 1 needs the Paris tree inventory, which is not included.
