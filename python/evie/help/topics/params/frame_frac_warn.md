+++
id = "frame_frac_warn"
kind = "param"
title = "frame_frac_warn: clipped-shape warning"
short = "Warn when a kept shape has more than this fraction of its outline on the frame."
category = "segmentation"
see_also = ["keep_border", "touches_border"]
sources = ["SegParams.frame_frac_warn"]
+++
With [[keep_border]] on, a kept shape with more than this fraction of its boundary lying on the image frame triggers a warning. Such a shape's outline is largely synthetic. The shape is still kept; the warning is there so you notice.
