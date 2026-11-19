+++
id = "mmd"
kind = "term"
title = "Maximum mean discrepancy (MMD)"
short = "A kernel two-sample test: are two ensembles of shapes drawn from the same distribution?"
category = "mmd"
aliases = ["MMD", "maximum mean discrepancy", "two-sample test"]
see_also = ["pmmd", "shapemmd", "hypothesis_decision", "shuff", "bandwidth", "gated_tree"]
+++
MMD compares two samples by embedding each in a space of functions and measuring the distance between their mean embeddings. If both samples come from one distribution the distance is near zero. It makes no assumption about the distribution's form.

Here the samples are shape coordinates: the Grassmannian normal coordinates `gr_coords` (undulation) and the SPD coordinates `spd_coords` (scaling) of each ensemble. The [[test]] setting chooses which to compare.

- **Kernel**: Gaussian, `k(a, b) = exp(−‖a − b‖² / σ²)`. There is no ½ in the exponent. See [[bandwidth]] for σ.
- **Statistic**: the biased (V-statistic) squared MMD. Under no difference it is small but positive, of order 1/N, not exactly 0. That does not affect validity, because the permutation null uses the same statistic.
- **p-value**: from a permutation test with [[shuff]] shuffles, computed as (1 + #{null ≥ observed}) / (1 + B). It can never be exactly 0.
- **Decision**: reject when p ≤ [[alpha]] (see [[hypothesis_decision]]).
