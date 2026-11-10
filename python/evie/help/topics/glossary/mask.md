+++
id = "mask"
kind = "term"
title = "mask: the image is already a mask"
short = "For binary images: trace the objects as given, no segmentation."
category = "method"
aliases = ["binary", "silhouette"]
see_also = ["seg_type", "morph", "keep_border"]
+++
The image is taken as already segmented: foreground and background, at most two intensity levels. Its objects' outlines are traced directly. An image with more than two levels is refused, not thresholded.

This is the right method for silhouette datasets such as MPEG-7 shapes, where every image holds one clean object. Silhouettes often touch the image frame, so pair it with [[keep_border]].
