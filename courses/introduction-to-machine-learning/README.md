<h1 align="center">📐 Introduction to Machine Learning</h1>
<p align="center"><i>The theoretical foundations, one figure at a time</i></p>

<p align="center">
  <img alt="Slides" src="https://img.shields.io/badge/-Slides-E5252A?style=flat-square">
  <img alt="Python 3.11" src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Level: M1" src="https://img.shields.io/badge/Level-Master%20M1-8A2BE2?style=flat-square">
  <img alt="Master in AI & Society, PSAI-PSL" src="https://img.shields.io/badge/PSAI--PSL-Master%20in%20AI%20%26%20Society-002F5F?style=flat-square">
  <img alt="Taught Fall 2026" src="https://img.shields.io/badge/Taught-Fall%202026-lightgrey?style=flat-square">
  <a href="../../LICENSE-CODE"><img alt="Code: MIT" src="https://img.shields.io/badge/Code-MIT-green?style=flat-square"></a>
  <a href="../../LICENSE-CONTENT"><img alt="Content: CC BY-NC-SA 4.0" src="https://img.shields.io/badge/Content-CC%20BY--NC--SA%204.0-lightgrey?style=flat-square"></a>
</p>

Twelve lectures on the core ideas of machine learning, from a statistical viewpoint: theory, light derivations, and a few examples that keep coming back (the trees of Paris, a runner's pace, the penguins of the Palmer Archipelago). **The figures made with Python come with their code**, so you can ask how each one was made, change it, and see what happens.

## 📓 Lectures

| # | Lecture | Topics | Slides |
|:-:|---------|--------|:------:|
| **01** | **Introduction** | What is machine learning; the rules of probability; distributions; the Gaussian | [PDF](slides/L01_Introduction.pdf) |
| | ***Supervised learning*** | | |
| **02** | **Statistical Learning** | Signal and noise; regression and classification; training and test error; flexibility | [PDF](slides/L02_Statistical_Learning.pdf) |
| **03** | **Regression, Part I** | Loss and risk; empirical risk minimisation; maximum likelihood | [PDF](slides/L03_Regression_I.pdf) |
| **04** | **Regression, Part II** | From likelihood to least squares; the linear model; normal equations and their geometry | [PDF](slides/L04_Regression_II.pdf) |
| **05** | **Classification** | The Bayes classifier; discriminative and generative approaches; logistic regression | [PDF](slides/L05_Classification.pdf) |
| **06** | **Local Methods** | Linear discriminant analysis; evaluating a classifier; k-nearest neighbours; the curse of dimensionality | [PDF](slides/L06_Local_Methods.pdf) |
| **07** | **Generalisation, Part I** | Generalisation error; reducible and irreducible error; the bias-variance decomposition | [PDF](slides/L07_Generalisation_I.pdf) |
| **08** | **Generalisation, Part II** | Model assessment and selection; cross-validation; feature engineering | [PDF](slides/L08_Generalisation_II.pdf) |
| **09** | **Structured Flexibility** | Basis functions; ridge and lasso; a map of supervised methods | [PDF](slides/L09_Structured_Flexibility.pdf) |
| | ***Unsupervised learning*** | | |
| **10** | **Principal Components** | Learning without labels; the covariance matrix; PCA; explained variance | [PDF](slides/L10_Principal_Components.pdf) |
| **11** | **Clustering** | Reconstruction error and standardisation; PCA of a swimming fish; K-means; hierarchical clustering | [PDF](slides/L11_Clustering.pdf) |
| **12** | **Wrap-Up** | The course at a glance; what lies beyond it (reinforcement learning, causal inference, time series, networks); the oral exam | [PDF](slides/L12_Wrap_Up.pdf) |

Slides whose title carries a † are more technical. Symbols are defined in the [notation guide](docs/notations.md).

## 🔎 How was this figure made?

1. Note the **lecture and slide number** (bottom of the slide).
2. Look it up in the [figure index](materials/README.md#figure-index): it gives the figure file, the script that makes it and the settings used.
3. Open the script. Its first lines say what the figure shows, which data it uses and how; its settings are in one block at the top.

Not every picture has code: diagrams, arrows and many labels were drawn directly on the slides, and some images come from other sources. If a slide is not in the index, there is no script for it.

### Ask your favourite AI assistant

**With an assistant that can read a folder** (Claude Code, Copilot, Cursor, ...): clone the repository, open this course folder and paste the prompt below; [AGENTS.md](AGENTS.md) tells the assistant how the folder is organised. **With a chat assistant**: attach the slide (PDF or screenshot), the figure index and the script it points to. The whole folder is too large for most chats.

```text
I am a student of this course. Explain how the figure on Lecture <N>, slide <S> was made.

1. Find the slide in the figure index (materials/README.md). If it is not there, say so
   and do not guess: the figure may have been drawn by hand or come from another source.
2. Read the script listed there, with the listed settings, and the shared functions it imports.
3. Explain, in this order: what the figure shows; which data it uses, and whether they are
   real or simulated; how the plotted quantities are computed, step by step, quoting the
   relevant lines of code; what I should learn from it.
4. Use the notation of docs/notations.md.
5. End with one question that checks my understanding, and one setting I could change,
   asking me to predict the effect before I run it.
```

Assistants make mistakes, also when they sound certain. Check the explanation against the code and the slides, and run the script when in doubt.

## 💻 Run the code

```bash
git clone https://github.com/dichio/teaching.git
cd teaching/courses/introduction-to-machine-learning
python3.11 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python materials/runner/scripts/L4_runner_ols.py
```

Each script writes its figures to the `results/` folder of its example (most also open them in a window). To change something, edit the settings at the top of the script. `python materials/make_figures.py` rebuilds all the figures in the index (a few minutes). The figures are already in the `results/` folders, and they are the reference: they, the recorded sha256 and the reports come from the conda-forge environment of [materials/README.md](materials/README.md#environment) (OpenBLAS) on macOS. With pip, or on another operating system, the figures look the same, but files can differ in bytes and reports in their last digits, so check mode lists them as different. To rebuild those of Lecture 1 you also need the Paris tree inventory, which is too large to store here: see [how to get it](materials/paris_trees/README.md).

## 🎓 About the course

Taught as *Foundations of Machine Learning* in the [Master's Degree in Artificial Intelligence & Society](https://psl.eu/en/education/master-s-degree-artificial-intelligence-and-society) (PR[AI]RIE-PSL, Paris), Fall 2026: twelve lectures of 1h45, with a 30-minute oral exam at the blackboard. Prerequisites: linear algebra, calculus, probability, and some Python to follow the code. No previous course in machine learning is needed. It is followed by [Introduction to Deep Learning](../introduction-to-deep-learning/).

**References**

- **ISL** — James, Witten, Hastie, Tibshirani & Taylor, [*An Introduction to Statistical Learning*](https://www.statlearning.com) (Python edition, 2023)
- **ESL** — Hastie, Tibshirani & Friedman, [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/) (2nd ed., 2009)
- **DL** — Bishop & Bishop, [*Deep Learning: Foundations and Concepts*](https://www.bishopbook.com) (2024)
- **PRML** — Bishop, *Pattern Recognition and Machine Learning* (2006)

## 📊 Data and credits

Slides, code and figures by **Vito Dichio**, AI Fellow of PR[AI]RIE-PSL.

- **Runners, AI-text detector** — simulated for this course. They are not real measurements, and the detector is not a real detector
- **Penguins** — [Palmer Penguins](https://allisonhorst.github.io/palmerpenguins/); original data in [Gorman et al. 2014](https://doi.org/10.1371/journal.pone.0090081)
- **Trees of Paris** — [*Les arbres*, Paris Open Data](https://opendata.paris.fr/explore/dataset/les-arbres/)
- **Swimming fish** (*Danionella cerebrum*) — two minutes of one recording from [Coraggioso et al. 2026](https://doi.org/10.1126/sciadv.aec6922), *A sensorimotor instability drives a locomotor transition during fish development*, Science Advances 12(17). The paper's code and data are on Zenodo: [doi:10.5281/zenodo.17650136](https://doi.org/10.5281/zenodo.17650136).

The code was written with Claude Code, under the author's direction, and reviewed by the author. Third-party figures and datasets keep their original terms and are credited where they appear.

## ✉️ Contact

[Vito Dichio](https://www.vitodichio.eu), AI Fellow at [PR[AI]RIE-PSL](https://www.prairie-psai.fr) · vito_dot_dichio_at_psl_dot_eu — found a typo or have a suggestion? Get in touch!
