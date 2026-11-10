+++
id = "felzenszwalb"
kind = "term"
title = "felzenszwalb: graph-based regions"
short = "Merges neighbouring pixels into regions using a graph of intensity differences."
category = "method"
aliases = ["fz_scale", "fz_min_size"]
see_also = ["seg_type"]
sources = ["SegParams.fz_scale", "SegParams.fz_min_size"]
+++
Pixels are nodes in a graph whose edges weigh intensity differences. Regions are merged while the difference between them is small relative to the variation inside them. `fz_scale` sets the preference: larger values give fewer, larger regions. Regions smaller than `fz_min_size` pixels are absorbed into a neighbour.
