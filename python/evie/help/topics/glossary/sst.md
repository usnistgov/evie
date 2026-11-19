+++
id = "sst"
kind = "term"
title = "Separable shape tensor (SST)"
short = "A curve split into its undulation, its scaling, and its position."
category = "shape"
aliases = ["separable shape tensor", "SST"]
see_also = ["srqd", "grassmannian", "spd_manifold", "product_manifold"]
+++
Every curve is reparameterized to `n_re` landmarks and then separated into three parts:

- **Undulation**: the wiggles and bumps that remain once scale, stretch and rotation are removed. It is a point on the [[grassmannian]] Gr(d, n_re).
- **Scaling**: how the curve is stretched along its principal axes. It is a d×d symmetric positive-definite matrix, a point on the [[spd_manifold|SPD manifold]].
- **Position**: a translation vector.

Because the parts live on separate manifolds, each can be averaged, compared and tested on its own. Differences in undulation and differences in scaling are then reported separately rather than mixed into one number.

A curve is recovered as `Xre ≈ Xstnd · P · Rᵀ + b`: standardized shape, times scaling, rotated, plus translation.

The fields a run produces (`Xre`, `Xstnd`, `P`, `b`, `gr_coords`, `spd_coords`, `dGr`, `dSPD`, `dProd`, `evals`) are listed under [[srqd]].
