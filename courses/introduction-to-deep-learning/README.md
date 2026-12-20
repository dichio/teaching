# Introduction to Deep Learning (2025–)

An incremental introduction to deep learning, from the fundamentals of statistical learning to modern architectures such as CNNs and Transformers. Taught as the *Foundations of Deep Learning* module of the [Master's Degree in Artificial Intelligence & Society](https://psl.eu/en/education/master-s-degree-artificial-intelligence-and-society) (PR[AI]RIE-PSL) in Paris.

## Details
- **Institution / programme:** Master's Degree in Artificial Intelligence & Society (PR[AI]RIE-PSL), Paris
- **Level and prerequisites:** Master's level. Prerequisites: Machine Learning, Probability & Statistics
- **Format and duration:** 12 lectures, including one session of group oral presentations (latest edition: Spring 2026). Hours per session: 1h45

## Course structure

### Part I: Deep Learning Fundamentals
| # | Topic | Description | Slides |
|---|-------|-------------|--------|
| 01 | Introduction | Supervised learning, loss minimisation, bias-variance trade-off, linear and non-linear models | [PDF](slides/L01_Introduction.pdf) |
| 02 | Multi-Layer Perceptron | Hidden units, activation functions, output layers, canonical pairs | [PDF](slides/L02_Multilayer_Perceptron.pdf) |
| 03 | Losses | Regression and classification losses, canonical link–loss pairs | [PDF](slides/L03_Losses.pdf) |
| 04 | Gradient Descent | Batch/SGD/mini-batch, Hessian, convergence, optimisers (Momentum, RMSProp, Adam) | [PDF](slides/L04_Gradient_Descent.pdf) |
| 05 | Backpropagation | Forward/backward pass, computation graph, reverse-mode autodiff | [PDF](slides/L05_Backpropagation.pdf) |
| 06 | Training Tricks | Regularisation, vanishing/exploding gradients, training workflow | [PDF](slides/L06_Training_Tricks.pdf) |

### Part II: Architectures and Applications
| # | Topic | Description | Slides |
|---|-------|-------------|--------|
| 07 | CNNs, Part I | Inductive bias, computer vision, convolution operator | [PDF](slides/L07_CNNs—I.pdf) |
| 08 | CNNs, Part II | Multi-channel convolutions, pooling, AlexNet, ResNet, transfer learning | [PDF](slides/L08_CNNs—II.pdf) |
| 09 | Transformers, Part I | Object detection, image segmentation, natural language, word representations, autoregressive models, RNNs | [PDF](slides/L09_Transformers_I_.pdf) |
| 10 | Transformers, Part II | Attention (Query/Keys/Values), self-attention, multi-head attention, Transformer architecture, positional encoding, tokenisation | [PDF](slides/L10_Transformers_II_.pdf) |
| 11 | Group Oral Presentations | Student presentations on landmark deep learning papers |  |
| 12 | Natural vs Machine Intelligence | Brief history of AI and new hopes; Neuro-AI: continual learning, energy efficiency, physical world grounding | [PDF](slides/L12_Natural_vs_Aartificial_Intelligence.pdf) |

## Additional materials

Bibliography. Any extra files go in [`materials/`](materials/).

| Reference | Relevant chapters |
|-----------|-------------------|
| C. Bishop & H. Bishop, [*Deep Learning: Foundations and Concepts*](https://www.bishopbook.com), Springer (2023) | Ch. 1, 4–10, 12 |
| I. Goodfellow, Y. Bengio & A. Courville, [*Deep Learning*](https://www.deeplearningbook.org), MIT Press (2016) | Ch. 5, 10 |
| F. Fleuret, [*The Little Book of Deep Learning*](https://fleuret.org/public/lbdl.pdf) (2024) | Ch. 1, 3–5 |
| D. Andler, *Intelligence Artificielle, Intelligence Naturelle: la double énigme*, Gallimard (2023) | Ch. 1–6 |

## Contact
**Vito Dichio**, Fellow in AI, ENS-PSL · vito_dot_dichio_at_psl_dot_eu

## License and credits
Slides and notes: CC BY-NC-SA 4.0. Third-party figures are credited on the slides where they appear.

## Acknowledgements
These slides owe much to many. Special thanks to **N. Schreuder** and **E. De Angelis** for their contributions to the course content. I am also grateful to the library of the [INHA](https://www.inha.fr) (Institut National d'Histoire de l'Art, 2 Rue Vivienne, Paris) for providing a wonderful (no, seriously, wonderful) place to work during the many hours spent preparing these materials.

Above all, thanks to the **students**: their curiosity, engagement, and questions were the best motivation of all.

**Last update** : 10-10-2026