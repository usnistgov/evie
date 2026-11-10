+++
id = "musketeer"
kind = "term"
title = "musketeer: several methods, combined"
short = "Runs two or more methods and combines their masks by union or majority vote."
category = "method"
aliases = ["fusion", "musketeer_methods", "musketeer_mode"]
see_also = ["seg_type"]
sources = ["SegParams.musketeer_methods", "SegParams.musketeer_mode"]
+++
Each method in `musketeer_methods` (at least two; not `mask` or `musketeer` itself) segments the image, and the masks are combined:

- **union**: a pixel is foreground if any method says so. It keeps everything any method found.
- **vote**: a pixel is foreground if more than half the methods say so. It keeps what the methods agree on.

It is the most robust option and the slowest. Each sub-method can take its own settings, overriding the shared ones.
