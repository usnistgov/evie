+++
id = "SPD_intrinsicmean"
kind = "routine"
title = "SPD_intrinsicmean: the mean scaling"
short = "Karcher mean of the scaling matrices on the SPD manifold."
category = "manifold"
python = "evie.spd.SPD_intrinsicmean"
matlab = "SPD_intrinsicmean"
see_also = ["intrinsic_mean", "spd_manifold", "SPD_PGA"]
+++
The same iteration as [[Gr_intrinsicmean]], using the SPD manifold's own log and exp maps (matrix logarithm and exponential). The result `P0` is the ensemble's typical scaling and stretch, the center [[dspd]] is measured from.
