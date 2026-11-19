+++
id = "drop_irregular"
kind = "param"
title = "drop_irregular: discard stringy grains"
short = "Drop grains that are mostly boundary: size below half the perimeter."
category = "ebsd"
see_also = ["min_pixels", "grain"]
sources = ["SegParams.drop_irregular"]
+++
A grain whose point count is less than half its perimeter is a thin, stringy region, usually an artifact along a boundary rather than a real grain. With this on, such grains are discarded.
