+++
id = "SPD_PGA"
kind = "routine"
title = "SPD_PGA: modes of scaling"
short = "Principal geodesic analysis on the SPD manifold: each shape's scaling coordinates."
category = "manifold"
python = "evie.spd.SPD_PGA"
matlab = "SPD_PGA"
see_also = ["pga", "spd_manifold", "dspd", "SPD_intrinsicmean"]
+++
Principal geodesic analysis about `P0`. It returns each shape's scaling coordinates `spd_coords`, the SPD counterpart of `gr_coords`.

The coordinates are normal coordinates for the affine-invariant metric. Each shape's log map is whitened by the mean (`P0^-½ · P · P0^-½`) and vectorized with the off-diagonal entries weighted by √2. In these coordinates a shape's distance from the origin is its geodesic distance from `P0`.

For planar curves the tangent space is three-dimensional, and all three directions are kept. With no nuisance directions to discard, ‖spd_coords‖ is the full SPD distance [[dspd]].
