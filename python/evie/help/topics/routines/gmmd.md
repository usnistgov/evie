+++
id = "gmmd"
kind = "routine"
title = "gmmd and shape_gmmd: the gated decision tree"
short = "Detect with one joint test, then attribute the difference to undulation, scaling, or neither."
category = "mmd"
python = "evie.mmd.mmd.gmmd"
matlab = "gMMD"
aliases = ["gMMD", "shape_gmmd", "shapegMMD"]
see_also = ["gated_tree", "fte", "alpha", "shapemmd"]
+++
`gmmd` runs the [[gated_tree]] on one pair of coordinate sets. `shape_gmmd` runs it at every (r, n_re) of a grid, exactly as [[shapemmd]] does for the separate tests (MATLAB: `shapegMMD`).

All three channels (gate, undulation, scaling) are computed from one pair of Gram matrices: the joint kernel is their elementwise product. So the gate costs no extra kernel evaluations.

The results are the aggregate decision, the same binary accept/reject a single test gives, so it feeds the decision landscape unchanged, plus a categorical **attribution** at each cell. An optional audit tests independence within each ensemble.

- Pass the **total** [[alpha]].
- Report an [[fte]] leaf with its caveat and its seed.
