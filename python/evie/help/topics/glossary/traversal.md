+++
id = "traversal"
kind = "term"
title = "Direction of traversal"
short = "Whether a curve's coordinates may depend on the direction it was traced in. By default they do not."
category = "shape"
aliases = ["direction of tracing", "orientation of a curve", "reversed"]
see_also = ["srqd", "reference_shape", "closure"]
+++
A curve can be traced in either direction. Segmentation does not always pick the same one: the boundary of a hole is traced the opposite way to an outer boundary.

The alignment in [[srqd]] may shift a closed curve's starting point and rotate or reflect it, but none of these reverses the order of its points. Read only in the order given, a curve traced backwards is aligned as its **mirror image** and lands far from the same curve traced forwards.

- **`either`** (the default): each curve is also read backwards, and whichever direction fits the [[reference_shape]] better is kept. A closed curve is tried at every starting point in both directions; an open curve is tried from each end. The coordinates then do not depend on the direction of tracing.
- **`given`**: the points are used in the order supplied. Use it to reproduce results from versions without this option.

**Under `either` a curve and its mirror image become the same shape.** The alignment includes reflections, so it cannot tell left-handed from right-handed. If handedness matters to your question, trace every curve in one direction (for example counterclockwise) and use `given`.

Two outputs record what was chosen: `reversed`, true where a curve was read backwards, and `traversal_margin`, how close the two directions came. A margin near zero means the choice, and so whether the curve or its mirror image represents it, was close.

Python `traversal=`, MATLAB `'Traversal'`. Under `either`, open curves need quadrature weights and nodes that are the same read backwards; anything else is an error.
