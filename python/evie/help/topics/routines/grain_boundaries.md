+++
id = "grain_boundaries"
kind = "routine"
title = "grain_boundaries: one closed curve per grain"
short = "Traces each reconstructed grain's outline as a closed curve."
category = "segmentation"
python = "evie.ebsd.grain_boundaries"
see_also = ["reconstruct_grains", "grain", "scale", "min_arc"]
+++
Each grain from [[reconstruct_grains]] is traced as a closed curve, the same way image objects are: smoothed by [[scale]] and filtered by [[min_arc]]. From here on **a grain is a sample** and every later step is unchanged.

Fewer curves than grains is normal: grains too small or too irregular to give a usable outline are dropped. Curves come back in pixel coordinates. Multiply by the scan step to work in physical units.
