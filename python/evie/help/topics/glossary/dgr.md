+++
id = "dgr"
kind = "term"
title = "dGr: undulation distance from the mean"
short = "How far a shape's undulation lies from the mean, within the r modes you kept."
category = "output"
aliases = ["dGr", "Grassmannian distance"]
see_also = ["dspd", "dprod", "r", "pga", "cut_locus"]
+++
`dGr` is the length of a shape's normal coordinates in the first [[r]] PGA modes: ‖gr_coords‖. Large values mark shapes whose undulation is unusual for the ensemble.

**It is the distance within the model you chose, not in the whole tangent space.** That is by design. Choosing `r` is the claim that the first `r` modes carry the structure. A distance that also counted the discarded modes would charge every shape for variation you judged negligible, and it would not change when you changed `r`.

The full distance, over every mode, is used for one purpose only: deciding whether a shape lies inside the region where the model applies at all (see [[cut_locus]]).

- **Do** use `dGr` for ranking, clustering and scatter plots: *how far, in the model I chose?*
- **Don't** read a small `dGr` at low `r` as proof a shape is near the mean in every respect. Raise `r` and look again.
