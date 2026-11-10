+++
id = "n_re"
kind = "param"
title = "n_re: landmarks per curve"
short = "How many evenly spaced points represent every curve."
category = "pipeline"
aliases = ["landmarks", "resample"]
see_also = ["srqd", "r", "grid", "stype"]
sources = ["RunSpec.n_re"]
+++
Every curve, whatever its length, is resampled to `n_re` points evenly spaced by arc length (see [[srqd]]). A shape then becomes an `n_re × d` matrix.

- **More landmarks** follow the curve more faithfully and allow a larger [[r]], at more cost.
- **Too few** lose small features.

The arc-length resampling converges at fourth order: doubling `n_re` cuts its error about sixteen-fold. But shape coordinates describe the **sampled** curve, so two different values of `n_re` give genuinely different points on the manifold. That is why comparisons sweep a [[grid]] of `n_re` values and report how stable the decision is ([[ambiguity]]).
