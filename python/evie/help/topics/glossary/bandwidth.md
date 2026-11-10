+++
id = "bandwidth"
kind = "term"
title = "Kernel bandwidth (sig, median heuristic)"
short = "The length scale σ of the Gaussian kernel; by default the median pairwise distance."
category = "mmd"
aliases = ["sig", "sigma", "median heuristic"]
see_also = ["mmd", "stnd"]
+++
With `sig = -1` (the default everywhere EVIE runs a test), σ is chosen by the **median heuristic**:

- The median is taken over the **pooled** sample (both ensembles together), subsampled to 1000 points without replacement if larger.
- σ = the square root of the median **squared** pairwise distance.
- A zero median falls back to σ = 1, with a warning.

Any other value of `sig` is used as σ directly.

The bandwidth sets which differences the test can see. Much smaller than typical distances, every point looks unlike every other. Much larger, every point looks alike. The median sits between the two and is the standard default.
