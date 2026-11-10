+++
id = "touches_border"
kind = "term"
title = "touches_border and frame_frac"
short = "Per-shape tags recording whether, and how much, a kept shape runs along the image frame."
category = "shape"
aliases = ["frame_frac", "border tags"]
see_also = ["keep_border", "frame_frac_warn"]
+++
With [[keep_border]] on, shapes that touch the image frame are kept and closed along the frame edge. Each shape then carries two tags:

- `touches_border`: whether any of its boundary lies on the frame.
- `frame_frac`: the fraction of its boundary length that runs along the frame.

The part of a boundary that follows the frame is **synthetic**. It is where the image stopped, not the object's true outline. The tags are saved with results so you can check before trusting a decision.

**Do** check whether clipped shapes are concentrated in one ensemble. If so, part of any difference the test finds may come from the frame rather than the objects.
