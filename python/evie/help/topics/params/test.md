+++
id = "test"
kind = "param"
title = "test: which coordinates to compare"
short = "Test undulation (gr), scaling (spd), or both separately."
category = "mmd"
aliases = ["test=gr", "test=spd", "test=both"]
see_also = ["mmd", "grassmannian", "spd_manifold", "gated_tree"]
sources = ["RunSpec.test"]
+++
- **gr**: compare the ensembles' undulation, their Grassmannian coordinates.
- **spd**: compare their scaling, their SPD coordinates.
- **both**: run both tests, separately, and report each.

Running both says which part of the shape differs. To test both parts jointly, and then attribute any difference, use the gated tree ([[gated_tree]]).
