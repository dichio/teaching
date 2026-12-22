# The geometry of the curse of dimensionality (Lecture 6)

Why neighbourhoods stop being local as the number of features p grows (ESL 2.5), for data spread uniformly over the unit p-ball: three analytic figures, each checked by a seeded Monte Carlo simulation. Everything is computed in memory; there is no `data/` folder.

## Script and figures

`scripts/L7_curse_geometry.py` (Lecture 6, slide 35; the names start with `L7_` although Lecture 6 is the first to use them) writes to `results/`:

| Figure | Content |
|---|---|
| `L7_curse_side_length.pdf` | the radius of the centred ball that captures a fraction r of the data, e_p(r) = r^(1/p) (the formula of ESL Fig. 2.6 for the cube side), p = 1, 2, 3, 10; dashed line and dots at r = 0.1 |
| `L7_curse_nearest_distance.pdf` | the median distance from the centre to the nearest of n uniform points, d(p, n) = (1 - 0.5^(1/n))^(1/p) (ESL eq. 2.24), n = 100, 1000, 10000; dashed line at half the radius |
| `L7_curse_boundary.pdf` | the share of uniform points within eps of the surface of the ball, 1 - (1 - eps)^p; dashed line at p = 10 |

and the report `L7_curse_geometry.txt`: the analytic values next to the Monte Carlo check of each formula. In the nearest-distance figure, the legend entry "half the radius" overlaps the dashed line.

Each figure is 12 × 8 cm with the plot area at fixed margins (the Lecture 6 line-plot layout of `common/plot_style.py`), one colour per curve from Crameri's `lajolla` map, light to dark as p, n or eps grows. `minimal = True` writes the same figures without any text (`<name>_minimal.pdf`).

## Randomness

The figures are analytic. The Monte Carlo check uses `random_seed` (default 22102026); each check draws from its own generator `np.random.default_rng([random_seed, 3, panel, cell])`, so the results do not depend on the order of the loops.

## Running

```
python materials/curse/scripts/L7_curse_geometry.py
```
