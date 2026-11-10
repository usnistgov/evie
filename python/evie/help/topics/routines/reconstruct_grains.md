+++
id = "reconstruct_grains"
kind = "routine"
title = "reconstruct_grains: an orientation map into grains"
short = "Groups EBSD scan points into grains by symmetry-reduced misorientation."
category = "segmentation"
python = "evie.ebsd.reconstruct_grains"
aliases = ["load_ebsd"]
see_also = ["grain", "misorientation_threshold", "min_pixels", "ci_floor", "phase", "two_pass", "drop_irregular", "grain_boundaries"]
+++
Neighbouring points of an orientation map (read by `load_ebsd`) join one grain when their symmetry-reduced misorientation is below [[misorientation_threshold]]. The grains are the connected groups. They are then filtered by size ([[min_pixels]]), by frame contact, and by shape ([[drop_irregular]]), optionally in [[two_pass|two passes]].

It is Python-only, by design. The MATLAB route runs through the MTEX toolbox, which is proprietary. This gives an independent route to the same grain boundaries, and it becomes the main EBSD route where MTEX is unavailable. Requires the `[ebsd]` extra.
