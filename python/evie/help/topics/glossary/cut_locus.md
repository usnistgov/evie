+++
id = "cut_locus"
kind = "term"
title = "Cut locus and convexity radius"
short = "Where geodesics from the mean stop being unique; the π/4 radius keeps statistics safe."
category = "manifold"
aliases = ["convexity radius", "injectivity radius", "pi/4"]
see_also = ["cut", "intrinsic_mean", "tangent_space", "Gr_PGA"]
+++
Follow geodesics outward from the mean. Eventually two different geodesics reach the same point, like meridians meeting at the far pole of a sphere. That set of points is the **cut locus**. Beyond it the log map is no longer well defined, so a shape there has no unambiguous tangent coordinates.

On the [[grassmannian]] two radii matter:

- The **injectivity radius** is π/2. The log map is well defined within it.
- The **convexity radius** is π/4, half of that. It is the conservative bound that guarantees the [[intrinsic_mean]] is unique.

With [[cut]] on, shapes farther than π/4 from the mean are removed, the mean is recomputed, and the check repeats until every remaining shape lies within it.

The distance tested is the shape's **full** geodesic distance from the mean, not its distance within the first `r` modes. A validity check that depended on `r` would be circular: removing shapes changes the mean, which changes the modes. So the full-rank distance is the one that says whether the model applies at all.
