+++
id = "Gr_intrinsicmean"
kind = "routine"
title = "Gr_intrinsicmean: the mean undulation"
short = "Karcher mean of the standardized shapes on the Grassmannian."
category = "manifold"
python = "evie.grassmannian.Gr_intrinsicmean"
matlab = "Gr_intrinsicmean"
see_also = ["intrinsic_mean", "grassmannian", "Gr_PGA"]
+++
It iterates the [[intrinsic_mean]] update on Gr(d, n_re):
- log-map every shape at the current estimate;
- average the tangent vectors;
- exp-map the average back.

It stops when the size of the update ‖V‖ falls below tolerance. The ‖V‖ history is printed and kept, so convergence can be checked rather than assumed.

The result `X0` is the center every later distance and mode is measured from.
