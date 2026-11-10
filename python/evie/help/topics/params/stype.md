+++
id = "stype"
kind = "param"
title = "stype: spline type for resampling"
short = "periodic for closed curves; natural or clamped for open ones."
category = "pipeline"
aliases = ["spline type", "spline"]
see_also = ["closure", "srqd", "n_re"]
sources = ["RunSpec.stype"]
+++
Curves are resampled through a cubic spline, and its type must match the curve:

- **periodic**: for closed curves such as object outlines. It always means closed: an unclosed polygon is closed automatically (see [[closure]]).
- **natural** or **clamped**: for open curves. They differ only in how the spline behaves at the two ends.

Space curves (d = 3) must use an open type. Closed-curve alignment is intrinsically planar.
