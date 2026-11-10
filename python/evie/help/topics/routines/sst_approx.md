+++
id = "sst_approx"
kind = "routine"
title = "sst_approx: rebuild shapes from r modes"
short = "Reconstructs every shape from its first r coordinates, scaling and position."
category = "sst"
python = "evie.planar_curves.sst_approx"
matlab = "sst_approx"
aliases = ["Xapprx", "reconstruction"]
see_also = ["rmse", "sst_rmse", "r", "Gr_PGA"]
+++
Each shape is rebuilt in four steps:

- Map its first [[r]] Grassmannian coordinates back onto the manifold with the exp map.
- Align the result to the stored standardized shape (Procrustes).
- Reapply its SPD scaling.
- Reapply its translation.

The result, `Xapprx`, shows what the model with `r` modes "sees" of each shape. Comparing it with the original is how [[rmse]] is measured.
