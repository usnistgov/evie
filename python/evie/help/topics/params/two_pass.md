+++
id = "two_pass"
kind = "param"
title = "two_pass: reconstruct again after cleanup"
short = "Re-run grain reconstruction once after dropping the small grains."
category = "ebsd"
see_also = ["min_pixels", "reconstruct_grains"]
sources = ["SegParams.two_pass"]
+++
After the first reconstruction drops grains that fail the size and shape filters, the reconstruction runs once more on the points that survived. The dropped points are left out rather than reassigned. This mirrors the second pass of the MATLAB grain workflow, and costs one more reconstruction.
