+++
id = "chan_vese"
kind = "term"
title = "chan_vese: active contour"
short = "Evolves a curve to split the image into two regions of best-fitting mean intensity."
category = "method"
aliases = ["Chan-Vese", "active contour", "cv_iterations", "cv_mu"]
see_also = ["seg_type"]
sources = ["SegParams.cv_iterations", "SegParams.cv_mu"]
+++
A region-based active contour. A curve is moved, for up to `cv_iterations` steps, to divide the image into inside and outside regions whose intensities are each as uniform as possible. `cv_mu` penalizes boundary length: larger values give smoother, simpler outlines.

It needs no strong edges, so it copes with noisy images where edge methods fail. It is also among the slowest methods.
