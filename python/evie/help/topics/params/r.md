+++
id = "r"
kind = "param"
title = "r: undulation modes kept"
short = "How many principal modes of undulation represent each shape."
category = "pipeline"
aliases = ["rank", "reduced dimension", "modes kept"]
see_also = ["pga", "dgr", "n_re", "grid", "rmse"]
sources = ["RunSpec.r"]
+++
After principal geodesic analysis, each shape's undulation is described by its coordinates in the first `r` modes.

- **Larger** `r` keeps finer detail and reconstructs shapes more closely, but costs more, and past some point it fits noise.
- **Smaller** `r` keeps only the dominant variation.

**Choosing `r` is a modelling claim**: that these modes carry the structure. Distances such as [[dgr]] are measured within the modes you keep. So are two-sample tests, which is why a comparison is run over a [[grid]] of `r` values rather than one.

Limits:
- `r` can be at most d·(n_re − d) for the landmark count used (d = 2 for planar curves). Grid cells beyond that are skipped.
- In a single-ensemble run, an `r` larger than the number of shapes is lowered to 90% of that number, with a warning.
