+++
id = "Gr_PGA"
kind = "routine"
title = "Gr_PGA: modes of undulation"
short = "Principal geodesic analysis on the Grassmannian: modes, spectrum and each shape's coordinates."
category = "manifold"
python = "evie.grassmannian.Gr_PGA"
matlab = "Gr_PGA"
see_also = ["pga", "r", "cut", "cut_locus", "dgr", "Gr_intrinsicmean"]
+++
Starting from the mean `X0`, it log-maps every shape into the tangent space and finds the principal directions there. It returns:

| field | what it holds |
|---|---|
| `U_r` | the first [[r]] modes |
| `Sigma` | the singular values, the spectrum |
| `gr_coords` | each shape's coordinates in those modes |
| `dist` | each shape's full geodesic distance from the mean |

With [[cut]] on, shapes whose full distance exceeds π/4 are removed and the mean and modes recomputed, until none remain beyond it. `kept` then marks which of the original shapes survived.

[[dgr]] is ‖gr_coords‖, the distance within the kept modes. `dist` is the full distance, and it is the one the cut uses (see [[cut_locus]]).
