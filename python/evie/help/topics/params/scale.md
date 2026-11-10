+++
id = "scale"
kind = "param"
title = "scale: boundary smoothing"
short = "How much the segmented mask is smoothed before its outline is traced."
category = "segmentation"
aliases = ["smoothing", "gaussian smoothing"]
see_also = ["min_arc", "scales", "seg_type"]
sources = ["SegParams.scale"]
+++
Segmentation produces a binary mask. The mask is blurred with a Gaussian of width `scale` pixels, and the outline is traced where the blurred mask crosses one half.

It smooths the **mask**, not the image: the segmentation itself does not depend on `scale`.
- **Larger** values round off corners, remove small wiggles, and can merge nearby objects.
- **Smaller** values follow the pixel outline closely.
- **0** traces the raw pixel boundary with no smoothing.

Because only the tracing depends on it, a sweep over several scales ([[scales]]) segments each image **once** and re-traces the saved masks. The results are identical to segmenting again at each scale.
