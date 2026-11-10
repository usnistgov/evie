+++
id = "min_pixels"
kind = "param"
title = "min_pixels: smallest grain kept"
short = "Grains with fewer scan points than this are discarded."
category = "ebsd"
see_also = ["grain", "two_pass", "drop_irregular"]
sources = ["SegParams.min_pixels"]
+++
A grain of only a few points has too little outline to carry a meaningful shape and is often noise. Grains smaller than this are dropped before their boundaries are traced.
