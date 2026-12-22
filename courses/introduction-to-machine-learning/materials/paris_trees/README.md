# Paris trees: probability rules on real data (Lectures 1-2)

The City of Paris tree inventory ("Les Arbres") illustrates the sum rule, the product rule, Bayes' theorem and independence, with

- X = trunk circumference (cm), continuous, binned into 60 cm brackets;
- Y = tree location, categorical: street (`Alignement`) or park (`Jardin`).

## Data (not included)

`data/les-arbres.json` (about 109 MB) is too large for GitHub. To get it:

1. Go to https://opendata.paris.fr and search for "Les arbres" (dataset id `les-arbres`).
2. Click "Export", choose JSON, and download the file.
3. Save it as `materials/paris_trees/data/les-arbres.json`.

The dataset is updated over time, so a new download can give different numbers. The version used for the slides:

| | |
|---|---|
| sha256 | `3fc83cb77d463dfe3b1b1024efc1a2e2614f4587e0c61c59641ee5c4350e79e1` |
| size | 108 773 971 bytes |
| records | 220 022 |
| downloaded | 2026-09-16 |

Check a download with `shasum -a 256 materials/paris_trees/data/les-arbres.json`; the script's report checks it too. Without the file, the script stops with these instructions.

## Script

`scripts/L1_trees_probability.py` prints, and writes to `results/L1_trees_probability.txt`, the exploration and cleaning counts, the joint and marginal distributions, the conditional means, the Bayes' theorem worked example and the independence check, and writes four figures:

| Figure | Content | Slides |
|---|---|---|
| `results/L1_trees_marginal_location.pdf` | marginal P(Y), the value on each bar | L1 20-23 |
| `results/L1_trees_marginal_circumference.pdf` | marginal P(X) | L1 22-23, 32-36; L2 5 |
| `results/L1_trees_joint_and_marginals.pdf` | joint P(X, Y) as a heatmap, with both marginals | L1 24-30; L2 4 |
| `results/L1_trees_conditionals.pdf` | P(X \| Y) for street and park, next to P(X) | L1 28-29 |

The slides show these figures cropped, with their own axis text and in an earlier style (fonts, colours); same data and numbers.

The joint figure is 20 × 10 cm, the others 12 × 6 cm. Street is blue, park brown, the circumference marginal teal (`#44AA99`, distinct from the brown for colour-blind viewers). The binning, the cleaning range, the figure sizes and the labels are in the `Config` at the top of the script. No randomness: the outputs depend only on the data file and the `Config`.
