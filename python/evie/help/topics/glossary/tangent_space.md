+++
id = "tangent_space"
kind = "term"
title = "Tangent space, log and exp maps"
short = "A flat space attached at the mean, where linear statistics are exact."
category = "manifold"
aliases = ["log map", "exp map", "log/exp maps", "log", "exp"]
see_also = ["intrinsic_mean", "pga", "cut_locus", "geodesic"]
+++
A curved manifold has, at each point, a flat **tangent space**: a vector space where ordinary linear algebra works.

- The **log map** carries a shape from the manifold into the tangent space at the mean.
- The **exp map** carries a tangent vector back onto the manifold.

The log map is a **radial isometry**: the length of a shape's tangent vector equals its geodesic distance from the mean. Distances from the mean measured in the tangent space are therefore exact, not approximations. Principal geodesic analysis ([[pga]]) is ordinary PCA done in this space.

The honest limit is **scope**, not accuracy. The log map is only well defined out to the [[cut_locus]], so conclusions are local to the mean. That is why shapes beyond the convexity radius can be removed (see [[cut]]).
