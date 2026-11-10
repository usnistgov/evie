+++
id = "tol_int"
kind = "param"
title = "tol_int: self-intersection tolerance"
short = "Numerical tolerance for rejecting boundaries that cross themselves."
category = "segmentation"
aliases = ["self-intersection"]
see_also = ["min_arc"]
sources = ["SegParams.tol_int"]
+++
A boundary that crosses itself is not a simple closed curve, and it is discarded. `tol_int` is the numerical tolerance used when testing segments for intersection. The default is appropriate for pixel-scale curves and rarely needs changing.
