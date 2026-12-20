<h1 align="center">🧠 Machine Learning for Cognitive Sciences</h1>
<p align="center"><i>Principles and Applications — the practical tutorials</i></p>

<p align="center">
  <img alt="Run on Colab" src="https://img.shields.io/badge/Run%20on-Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white">
  <img alt="Python 3" src="https://img.shields.io/badge/Python-3-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="Level: M2" src="https://img.shields.io/badge/Level-Master%20M2-8A2BE2?style=flat-square">
  <img alt="Master in Cognitive Sciences, ENS–PSL" src="https://img.shields.io/badge/ENS--PSL-Master%20in%20Cognitive%20Sciences-002F5F?style=flat-square">
  <img alt="Taught 2025–2027" src="https://img.shields.io/badge/Taught-2025%E2%80%932027-lightgrey?style=flat-square">
  <a href="../../LICENSE-CODE"><img alt="Code: MIT" src="https://img.shields.io/badge/Code-MIT-green?style=flat-square"></a>
  <a href="../../LICENSE-CONTENT"><img alt="Content: CC BY-NC-SA 4.0" src="https://img.shields.io/badge/Content-CC%20BY--NC--SA%204.0-lightgrey?style=flat-square"></a>
</p>

Six hands-on tutorials that apply machine learning to real data: retinal spike trains, prefrontal recordings during sleep, handwritten digits and swimming zebrafish. Every notebook runs in your browser, downloads its own data, and comes with full worked solutions. **Try the exercises first!**

## 📓 Tutorials

| # | Topic | Open in Colab |
|:-:|-------|:-------------:|
| **01** | **Poisson model**<br><i>Simulating spike trains and inferring firing rates with Bayes</i> | [![Exercises](https://img.shields.io/badge/Exercises-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/01_poisson.ipynb) [![Solutions](https://img.shields.io/badge/Solutions-4C8BF5?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/01_poisson_solutions.ipynb) |
| **02** | **Entropy and information**<br><i>How much do neurons tell us? Entropy and mutual information in spike trains</i> | [![Exercises](https://img.shields.io/badge/Exercises-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/02_entropy.ipynb) [![Solutions](https://img.shields.io/badge/Solutions-4C8BF5?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/02_entropy_solutions.ipynb) |
| **03** | **PCA**<br><i>Principal component analysis and the replay of neural activity during sleep</i> | [![Exercises](https://img.shields.io/badge/Exercises-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/03_pca.ipynb) [![Solutions](https://img.shields.io/badge/Solutions-4C8BF5?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/03_pca_solutions.ipynb) |
| **04** | **Gaussian model**<br><i>Independent and Gaussian models of population activity, before and after a task</i> | [![Exercises](https://img.shields.io/badge/Exercises-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/04_gaussian_model.ipynb) [![Solutions](https://img.shields.io/badge/Solutions-4C8BF5?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/04_gaussian_model_solutions.ipynb) |
| **05** | **Perceptron**<br><i>Linear classification, perceptron capacity and multi-class digits</i> | [![Exercises](https://img.shields.io/badge/Exercises-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/05_perceptron.ipynb) [![Solutions](https://img.shields.io/badge/Solutions-4C8BF5?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/05_perceptron_solutions.ipynb) |
| **06** | **Hidden Markov models**<br><i>Decoding zebrafish swimming with the Viterbi algorithm</i> | [![Exercises](https://img.shields.io/badge/Exercises-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/06_hmm.ipynb) [![Solutions](https://img.shields.io/badge/Solutions-4C8BF5?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/dichio/teaching/blob/main/courses/machine-learning-for-cognitive-sciences/notebooks/06_hmm_solutions.ipynb) |

<details>
<summary>💻 Run locally instead</summary>

Download a notebook and run it with Jupyter; it fetches its data into a `data/` folder next to it.

```bash
pip install notebook numpy scipy pandas scikit-learn matplotlib seaborn h5py
```
</details>

## 🎓 About the course

Practical part of *Machine Learning for Cognitive Sciences: Principles and Applications*, [Master in Cognitive Sciences](https://master-cogsci.ens.psl.eu/en/), ENS–PSL, taught in Fall 2025/26 and 2026/27: twelve 2-hour sessions mirroring the theory lectures by Prof. Simona Cocco. Prerequisites: basic Python, linear algebra and probability.

A previous version of all the tutorials was written by Simona Cocco and [Jorge Fernández-de-Cossío-Díaz](https://cossio.github.io).

## 📊 Data and credits

- **01–02** — salamander retina, [Schneidman et al. 2006](https://doi.org/10.1038/nature04701), via the [book repository](https://github.com/StatPhys2DataDrivenModel/DDM_Book_Tutorials) (no licence stated; non-commercial use)
- **03–04** — rat prefrontal cortex, [Peyrache et al. 2009](https://doi.org/10.1038/nn.2337), via the [book repository](https://github.com/StatPhys2DataDrivenModel/DDM_Book_Tutorials); originals on [CRCNS pfc-6](https://doi.org/10.6080/K0KH0KH5) ([terms](https://crcns.org/terms))
- **05** — [MNIST](https://doi.org/10.1109/5.726791) (LeCun et al. 1998), via [Google's public copy](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz)
- **06** — zebrafish larvae, [Karpenko et al. 2020](https://doi.org/10.7554/eLife.52882), stored here from [Dryad](https://doi.org/10.5061/dryad.v9s4mw6qx) ([CC0](https://creativecommons.org/publicdomain/zero/1.0/)); Figure 1B reused under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The book repository accompanies Cocco, Monasson & Zamponi, *From Statistical Physics to Data-Driven Modelling* (OUP, 2022). Datasets and figures keep their original terms.

## ✉️ Contact

[Vito Dichio](https://www.vitodichio.eu), AI Fellow at [PR[AI]RIE-PSL](https://www.prairie-psai.fr) · vito_dot_dichio_at_psl_dot_eu — found a typo or have a suggestion? Get in touch!
