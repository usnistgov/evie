+++
id = "grey_seg"
kind = "routine"
title = "grey_seg: one image in, boundaries out"
short = "Segments one grayscale image and traces its object boundaries."
category = "segmentation"
python = "evie.img_seg.segmentation.grey_seg"
matlab = "grey_seg"
see_also = ["seg_type", "scale", "min_arc", "sub_reg", "keep_border", "import_and_segment"]
+++
Four steps:

- **Crop** to [[sub_reg]], if set.
- **Segment** with the chosen [[seg_type]] into a binary mask. Objects touching the frame are cleared unless [[keep_border]] is on.
- **Trace** each object's outline where the mask, smoothed by [[scale]], crosses one half.
- **Filter**: discard outlines shorter than [[min_arc]] or that cross themselves (see [[tol_int]]).

Boundaries come back as (x, y) points, in the same column order in both languages. The mask is independent of `scale`, which is what lets a scale sweep segment once and re-trace (see [[sweep_ensembles]]).
