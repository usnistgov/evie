+++
id = "srqd"
kind = "routine"
title = "srqd: curves into separable shape tensors"
short = "Square-Root Quadrature Decomposition: resample every curve and split it into undulation, scaling and position."
category = "sst"
python = "evie.planar_curves.srqd"
matlab = "SRQD"
aliases = ["SRQD", "square-root quadrature decomposition"]
see_also = ["sst", "n_re", "stype", "closure", "reference_shape", "traversal"]
+++
For each curve:

- **Resample** to [[n_re]] points evenly spaced by arc length, through a spline of type [[stype]]. Closed curves are closed first if needed (see [[closure]]).
- **Separate** the resampled curve into a translation `b`, a scaling matrix `P` on the SPD manifold, and a standardized shape `Xstnd` whose span is its point on the Grassmannian.
- **Align** each curve to the [[reference_shape]]: its rotation, a closed curve's starting point, and by default the direction it is read in ([[traversal]]).

The results, one entry per shape:

| field | what it holds |
|---|---|
| `Xre` | the resampled curve, n_re × d |
| `Xstnd` | its standardized shape |
| `P` | its scaling matrix, d × d |
| `b` | its translation |
| `evals` | the scaling eigenvalues |
| `reversed`, `traversal_margin` | under traversal `either`: whether it was read backwards, and by how close a margin |

Later steps add `gr_coords` and `spd_coords` (normal coordinates), `dGr`, `dSPD` and `dProd` (distances), and `Xapprx` (reconstructions).

A curve that cannot be processed stops the run with an error naming it. It is never silently filled with zeros, which would corrupt the mean of every other shape. An ensemble mixing closed and open curves is refused.
