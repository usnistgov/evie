+++
id = "scales"
kind = "param"
title = "scales: smoothing sweep"
short = "Repeat the whole comparison at several boundary-smoothing scales."
category = "mmd"
aliases = ["scale sweep", "ssweep", "sweep"]
see_also = ["scale", "sweep_ensembles", "decision_landscape"]
sources = ["RunSpec.scales"]
+++
With two or more values, the comparison is repeated at each boundary-smoothing [[scale]], and the decisions are shown side by side. It asks whether the conclusion depends on how smoothly the outlines were traced.

Each image is segmented once. Only the tracing is repeated at each scale, and the results are identical to segmenting afresh.

Give a comma list, `0,1,3,5`, or a range, `0:1:5`. Every value must be at least 0, and a sweep may have at most 2000 values. The number of shapes can change with scale, so read the per-scale shape counts alongside the decisions.
