+++
id = "eigenvalues"
kind = "term"
title = "Scaling eigenvalues"
short = "The scale of a shape along each of its principal axes."
category = "output"
aliases = ["evals", "anisotropy"]
see_also = ["spd_manifold", "dspd"]
+++
Each shape's scaling matrix `P` has d eigenvalues (two for planar curves). They give the extent of the shape along its principal axes.

Their ratio measures **anisotropy**. Equal eigenvalues mean the shape is as wide as it is long, like a circle or a square. Very unequal eigenvalues mean it is elongated.

They are saved per shape as `evals`.
