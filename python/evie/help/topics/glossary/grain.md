+++
id = "grain"
kind = "term"
title = "Grain (EBSD)"
short = "In an orientation map, one grain becomes one closed curve: a grain is a sample."
category = "shape"
aliases = ["EBSD", "orientation map", "grains"]
see_also = ["reconstruct_grains", "grain_boundaries", "misorientation_threshold"]
+++
An EBSD scan (`.ctf` or `.ang`) records a crystal orientation at each point. Neighbouring points belong to the same grain when their misorientation is below [[misorientation_threshold]]. Each grain's outline is then traced as one closed curve.

After that, **a grain is simply a sample**. Its boundary has the same form as an object boundary from an image, so SRQD, PGA, MMD, clustering and the dashboard all work on grains unchanged.

- **Don't** mix orientation maps and ordinary images in one dataset; it is refused.
- **Don't** set grayscale segmentation settings (`seg_type`, `morph_radius`, …) on EBSD input. They are refused with an error rather than silently ignored.
