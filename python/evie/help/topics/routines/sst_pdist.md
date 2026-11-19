+++
id = "sst_pdist"
kind = "routine"
title = "sst_pdist: distances between curves"
short = "Geodesic distances between every pair of curves, with no mean or chart in between."
category = "sst"
python = "evie.planar_curves.sst_pdist"
matlab = "sst_pdist"
see_also = ["dprod", "dgr", "dspd", "srqd", "grassmannian", "spd_manifold"]
+++
`sst_pdist` measures how far apart two curves are, directly between their points on the shape manifold. [[dgr]], [[dspd]] and [[dprod]] instead measure each curve's distance from the ensemble mean.

- **dGr**: the principal angles between the spans of the two standardized shapes, which is how differently they undulate ([[grassmannian]]).
- **dSPD**: the affine-invariant distance between the two scaling matrices, which is how differently they are sized and stretched ([[spd_manifold]]).
- **dProd**: `sqrt(a·dGr² + b·dSPD²)`, with factor weights `(a, b)`, default `(1, 1)`.

No mean, PGA basis or truncation rank enters, so a distance does not depend on which other curves were analyzed. `dGr` here is the full geodesic distance, not the rank-`r` model radius.

The two factors can have very different scales. The radius form of [[dprod]] balances them by their largest values. That is the weighted product with `a = 1/max(dGr)²` and `b = 1/max(dSPD)²`; pass those weights to rank pairs the same way.

- **Do** compare curves standardized against the same reference shape ([[srqd]]). Both ensembles of one [[sst_tPCA]] run qualify.
- **Don't** mix closed and open curves; the call is refused.
- **Don't** ask for all pairs of a very large ensemble at once: each result is N × N. Pass a block of rows at a time.
