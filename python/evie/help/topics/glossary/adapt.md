+++
id = "adapt"
kind = "term"
title = "adapt: adaptive threshold"
short = "A separate threshold for every neighbourhood, for uneven illumination."
category = "method"
aliases = ["adaptive threshold", "adapt_block"]
see_also = ["seg_type"]
sources = ["SegParams.adapt_block"]
+++
Instead of one threshold for the whole image, each pixel is compared with the intensity of its own neighbourhood, a block of `adapt_block` pixels. This copes with lighting that varies across the image.

It thresholds the **inverted** image, so it keeps features **darker** than their surroundings. (MATLAB: `adaptthresh` on `imcomplement(img)`.)

`adapt_block` must be odd. Larger blocks follow slower variations in background.
