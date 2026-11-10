+++
id = "chiral_reference"
kind = "routine"
title = "chiral_reference: a reference shape that cannot tie"
short = "A fixed closed reference with no rotational and no mirror symmetry, for reproducible SST charts."
category = "sst"
python = "evie.planar_curves.chiral_reference"
matlab = "chiral_reference"
aliases = ["designed reference", "chiral archetype"]
see_also = ["reference_shape", "traversal", "srqd"]
+++
Returns the closed curve `r(t) = 1 + 0.55 cos 2t + 0.30 sin(3t + π/4)`, sampled at [[n_re]] points evenly spaced by arc length, as `n_re + 1` rows whose last row repeats the first. Pass it to [[srqd]] as the [[reference_shape]].

A reference fixes every curve's alignment, so its symmetries become everyone's ambiguities:

- **No rotational symmetry**, so a closed curve's starting point is never a tie. A circle, the worst case, leaves every starting point equally good.
- **No mirror symmetry**, so with [[traversal]] `either` the direction each curve is read in is never a tie.

The dashboard and the command-line recipes use it for closed curves, in shape runs and two-sample tests alike. For a grid over several landmark counts, [[shapemmd]] and [[gmmd|shape_gmmd]] take the function itself as `ref_shape`. None of them ever uses a circle.
