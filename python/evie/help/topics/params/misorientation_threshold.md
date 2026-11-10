+++
id = "misorientation_threshold"
kind = "param"
title = "misorientation_threshold: grain-boundary angle"
short = "Neighbouring points belong to one grain when their misorientation is below this, in degrees."
category = "ebsd"
aliases = ["misorientation"]
see_also = ["grain", "reconstruct_grains", "min_pixels"]
sources = ["SegParams.misorientation_threshold"]
+++
Two neighbouring scan points join the same grain when the angle between their crystal orientations is below this threshold. The angle is **symmetry-reduced**: the smallest rotation relating them once the crystal's symmetry is taken into account.

Lower values split the map into more, smaller grains. Higher values merge across low-angle boundaries.
