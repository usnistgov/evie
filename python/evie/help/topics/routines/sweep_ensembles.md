+++
id = "sweep_ensembles"
kind = "routine"
title = "Scale sweep: segment once, re-trace per scale"
short = "Re-traces cached masks at each smoothing scale instead of segmenting again."
category = "segmentation"
python = "evie.workflows.mmd_g2_image.sweep_ensembles"
matlab = "boundaries_from_masks"
aliases = ["build_sweep_cache", "boundaries_from_masks"]
see_also = ["scales", "scale", "grey_seg", "shapemmd"]
+++
For a sweep over [[scales]], each image is segmented **once**. `build_sweep_cache` keeps the binary masks. Then, for each scale, `sweep_ensembles` re-traces the masks with that scale's smoothing and runs the comparison.

Only the tracing depends on scale, so the result is bit-identical to segmenting afresh at every scale, and far cheaper. The MATLAB twin loops `boundaries_from_masks` over scales in the same way.
