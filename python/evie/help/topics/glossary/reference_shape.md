+++
id = "reference_shape"
kind = "term"
title = "Reference shape"
short = "The template that fixes every curve's rotation, starting point and direction of traversal."
category = "shape"
aliases = ["ref_shape", "ref_shp"]
see_also = ["srqd", "closure", "traversal", "chiral_reference"]
+++
Before shapes can be compared, each curve is rotated (and each closed curve's starting point shifted) to best match one reference curve. With [[traversal]] `either`, the default, the reference also decides which direction each curve is read in. The reference therefore decides the coordinates of the whole ensemble.

**The default is the first curve of the ensemble**, for open curves as well as closed ones. For two-sample tests it is the first curve of the first ensemble. That default is deterministic, but the coordinates then depend on which curve happens to come first. The same two ensembles compared in a different order do not land in the same chart.

- **Do** pass a fixed reference when you need charts that can be reproduced across runs. [[chiral_reference]] is one designed for it. The dashboard and the command-line recipes use it for closed curves, in shape runs and two-sample tests alike.
- **Never** use a circle.
- **Do** make it asymmetric, in two senses:
  - **No rotational symmetry.** A circle, or anything with rotational symmetry, leaves the best alignment undetermined, so the starting point is decided by numerical noise.
  - **No mirror symmetry.** Under traversal `either`, a mirror-symmetric reference fits every curve and its mirror image equally well, so numerical noise picks between them. SRQD warns when the reference matches its own mirror image. A circle, an ellipse and a straight line all do.

A straight line cannot choose a traversal for open curves: reversed, it is the same line turned half a revolution.
