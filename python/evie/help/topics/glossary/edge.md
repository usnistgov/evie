+++
id = "edge"
kind = "term"
title = "edge: Canny edges"
short = "Boundaries where intensity changes sharply."
category = "method"
aliases = ["canny", "canny_sigma"]
see_also = ["seg_type"]
sources = ["SegParams.canny_sigma"]
+++
The Canny detector marks pixels where intensity changes fastest, after smoothing with a Gaussian of width `canny_sigma`.

It suits objects with crisp, well-defined edges. Larger `canny_sigma` ignores fine texture but can merge nearby edges. Gaps in an edge leave a boundary open, and an open fragment is not a closed shape.
