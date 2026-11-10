+++
id = "keep_border"
kind = "param"
title = "keep_border: keep shapes cut by the frame"
short = "Keep objects that touch the image edge, closing them along the frame."
category = "segmentation"
aliases = ["border", "clear_border"]
see_also = ["touches_border", "frame_frac_warn", "mask"]
sources = ["SegParams.keep_border"]
+++
By default, objects touching the image frame are discarded, because part of their outline is missing.

With `keep_border` on, they are kept and closed along the frame edge. Each is tagged with how much of its boundary runs along the frame (see [[touches_border]]). The frame-following part is where the image stopped, not the object's true outline.

- **Do** turn it on for silhouette datasets. Without it, objects that run off the frame vanish, and the ensembles can end up unbalanced by the very shape difference being tested.
- **Do** check the tags before trusting a decision.
