+++
id = "min_arc"
kind = "param"
title = "min_arc: shortest boundary kept"
short = "Boundaries shorter than this, in pixels, are discarded."
category = "segmentation"
aliases = ["minimum arc length"]
see_also = ["scale", "tol_int"]
sources = ["SegParams.min_arc"]
+++
Every traced boundary shorter than `min_arc` pixels of arc length is dropped before analysis.

The default is small on purpose, so nothing is discarded before you have seen it.
- On large images such as 2048×2048 solar frames, that admits many short contours. Raise it (for example to 50, or 200) to compare only the larger structures.
- On small images, a large value can erase the objects themselves.

Changing it changes how many shapes each ensemble has. When comparing two ensembles, both use the same value.
