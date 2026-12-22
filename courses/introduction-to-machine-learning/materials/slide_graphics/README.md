# Slide graphics (Lectures 1-9)

Graphics not tied to any dataset: analytic curves and small illustrations. There is no data and no check. Code shared by `L1_gaussian.py` and `L5_logistic_parameters.py` (colours, number formatting) is in `src/curves.py`. Every slide figure is also in the figure index of `../README.md`.

| Script | Slides | What it draws |
|---|---|---|
| `scripts/L1_gaussian.py` | L1 37; L2 6, 18; L3 27-32; L6 11; L9 16 | The Gaussian density. `L1_gaussian_fancy_teal.png` and `L1_gaussian_fancy_black.png` are the decorative bell of the slides (mu = 0, sigma = 4, 15.24 × 10.16 cm at 300 dpi, transparent); `L1_gaussian_vary_mean_bare.pdf` shows one curve per mean. The "vary" figures (`vary_mean`, `vary_std`) have optional axes, labels, legend, mean lines, standard-deviation bars and shading, all on the same plot area, so they overlay. |
| `scripts/L3_squared_loss.py` | L3 11 | The squared loss (y - y_hat)^2 against the error y - y_hat, 12 × 8 cm, axes crossing at zero, no numbers or labels (the slide adds them). |
| `scripts/L5_logistic_parameters.py` | L5 23-24 | The logistic function P(Y = 1 \| x) = sigma(beta_0 + beta_1 x): one curve per slope (`L5_logistic_vary_slope.pdf`, beta_1 = 0.5, 1, 2, 5; every curve crosses 0.5 at x = 0) or per intercept (`L5_logistic_vary_intercept.pdf`, beta_0 = -4, -2, 0, 2, the 0.5 crossing x* = -beta_0 / beta_1 marked), and the single curve beta_0 = 0, beta_1 = 1 (`L5_logistic_vary_intercept_minimal.pdf`). |
| `scripts/L9_feature_map.py` | L9 10 | The feature map in classification, after Bishop & Bishop, *Deep Learning* (2024), Fig. 5.15: 120 points uniform on [-1, 1]^2, labels from a logistic model on two Gaussian basis functions, and the same points in the feature space (phi_1, phi_2), where the boundary is a straight line. The slide figure is `L9_feature_map-feature-boundary` (right panel; its plot area sits about 1 mm differently on the slide). The left panel is a fixed file, `../assets/L9/`. |
| `scripts/L9_card_illustrations.py` | L9 34-37 | One schematic illustration per flash card, on small synthetic data, with no text (the slides add it): a cubic regression spline, a smoothing spline (lambda chosen by 5-fold CV), loess, a random forest (three trees and the vote) and a linear SVM with its margin. Each figure is built in layers that overlay on one canvas; the report gives lambda_hat, the support vectors and the errors. |

Colours of the curve scripts: Crameri's `lajolla` and `oslo` maps (cmcrameri), light to dark in the order of the values. The Lecture 9 scripts draw from `np.random.default_rng([19112026, 9, k])` (k = 3 for the feature map, 4-9 for the cards). The y labels p(x) and P(Y = 1 | x) use symbols that `docs/notations.md` does not fix (p for a density, also the letter for the number of features; Y for the class label).

Run any of them from any folder, e.g. `python materials/slide_graphics/scripts/L1_gaussian.py`.
