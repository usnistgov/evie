+++
id = "intrinsic_mean"
kind = "term"
title = "Intrinsic (Karcher) mean"
short = "The average shape, computed on the curved manifold itself."
category = "manifold"
aliases = ["Karcher mean", "Frechet mean", "mean shape", "X0", "P0"]
see_also = ["Gr_intrinsicmean", "SPD_intrinsicmean", "tangent_space", "cut_locus"]
+++
The intrinsic mean is the point that minimizes the sum of squared [[geodesic]] distances to every shape: the center of the ensemble measured along the manifold, not through the space around it. Think of the centroid of cities computed on the globe rather than through the Earth.

It is found iteratively. Map every shape into the [[tangent_space]] at the current guess, average there, map the average back, and repeat until the update is tiny. The size of each update (‖V‖) is reported every iteration. It should fall towards zero, and a stalled or growing sequence is worth noticing.

The mean is guaranteed to be unique only when the shapes lie within the convexity radius of each other (see [[cut_locus]]).

`X0` is the mean on the Grassmannian and `P0` the mean scaling on SPD.
