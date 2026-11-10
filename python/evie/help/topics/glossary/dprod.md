+++
id = "dprod"
kind = "term"
title = "dProd: combined distance from the mean"
short = "Undulation and scaling distances, each normalised, combined into one number."
category = "output"
aliases = ["dProd", "product distance"]
see_also = ["dgr", "dspd", "product_manifold", "sst_pdist"]
+++
```
dProd = sqrt( (dGr / max dGr)² + (dSPD / max dSPD)² )
```

Each factor is divided by its largest value in the ensemble before combining, so neither dominates just because its units are bigger. The result ranks shapes from typical (small) to unusual (large) on both factors at once.

Because it is normalised **within the ensemble**, `dProd` values from two different runs are not on a common scale.
- **Do** compare `dProd` within one run.
- **Don't** compare it across runs.

It inherits the rank-`r` meaning of [[dgr]].

For the distance between two curves rather than from the mean, use [[sst_pdist]]. Its weights reproduce this normalization.
