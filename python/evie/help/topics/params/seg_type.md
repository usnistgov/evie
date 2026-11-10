+++
id = "seg_type"
kind = "param"
title = "seg_type: segmentation method"
short = "Which method turns an image into object boundaries."
category = "segmentation"
aliases = ["method", "segmentation method"]
see_also = ["morph", "mask", "watershed", "adapt", "edge", "chan_vese", "felzenszwalb", "slic", "multi_otsu", "musketeer"]
sources = ["SegParams.seg_type"]
+++
Each method has its own page, with its settings: [[morph]], [[mask]], [[watershed]], [[adapt]], [[edge]], [[chan_vese]], [[felzenszwalb]], [[slic]], [[multi_otsu]], [[musketeer]].

Match the method to the image:
- **Textured images** (solar frames, SEM cross-sections): [[morph]].
- **Clean two-level silhouettes**: [[mask]].
- **Uneven lighting**: [[adapt]].

If a method fails on some images, those images fall back to another method, and the segmentation summary says which.

It does not apply to EBSD orientation maps; setting it on one is an error (see [[grain]]).
