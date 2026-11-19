+++
id = "cut"
kind = "param"
title = "cut: remove shapes beyond the convexity radius"
short = "Drop shapes too far from the mean for manifold statistics to be valid."
category = "pipeline"
aliases = ["CUT", "cut locus removal"]
see_also = ["cut_locus", "Gr_PGA", "intrinsic_mean"]
sources = ["RunSpec.cut"]
+++
With `cut` on, shapes whose full geodesic distance from the Grassmannian mean exceeds π/4 are removed. π/4 is the convexity radius, the bound that guarantees a unique mean. The mean is then recomputed, and the check repeats until every remaining shape lies inside it (see [[cut_locus]]).

- It keeps the statistics valid, at the cost of discarding the most extreme shapes. The number removed is itself informative.
- If removal would leave fewer than 3 shapes, the run stops with an error rather than continue.
- In a **two-sample** run, removal applies to the pooled ensembles, so either can lose shapes, and the log says how many from each. It runs separately in each grid column, because each landmark count gives slightly different distances. The per-shape views show the survivors of the last column.
- When shapes are removed, the dashboard can no longer map every shape back to its image outline one for one. Shapes and outlines are then shown separately.
- MATLAB offers it too: `G2Image.m` as `CUT`, and the two-sample scripts as `params.cut` (passed to `sst_tPCA`).

To see how far out the shapes lie without removing any, leave `cut` off and look at the distances.
