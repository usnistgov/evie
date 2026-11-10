+++
id = "closure"
kind = "term"
title = "Closed and open curves"
short = "A curve is closed if it returns to its start; closed and open curves get separate charts."
category = "shape"
aliases = ["closed curve", "open curve", "periodic"]
see_also = ["stype", "srqd", "reference_shape"]
+++
A boundary traced around an object is **closed**: its last point returns to its first. A path that starts in one place and ends in another is **open**.

A curve is treated as closed in one of two ways:

- **Raw**: the input repeats its first point at the end.
- **Implied**: you chose the `periodic` spline ([[stype]]). A periodic spline always means a closed curve, so an unclosed polygon is closed automatically. A curve still open after that step is an error.

**Closed and open curves are never averaged together.** An intrinsic mean taken across the two is not meaningful, so an ensemble that mixes them is refused rather than quietly averaged.

**Don't** expect geometry alone to recognise a polygon that is missing its closing point. It reads as an open curve on both the Python and MATLAB surfaces.
