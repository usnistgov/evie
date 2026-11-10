+++
id = "shapemmd"
kind = "routine"
title = "shapemmd: the two-sample comparison over a grid"
short = "Runs MMD tests between two ensembles at every (r, n_re) in the grid."
category = "mmd"
python = "evie.mmd.shapemmd.shapemmd"
matlab = "shapemmd"
see_also = ["pmmd", "sst_tPCA", "grid", "decision_landscape", "gmmd", "groups"]
+++
For each landmark count in [[grid|nre_vals]], it puts both ensembles in one chart ([[sst_tPCA]]). Then, for each `r` in `r_vals` that the landmark count allows, it runs [[pmmd]] on the first `r` coordinates.

A [[reference_shape]] given as an array fits one landmark count. For a grid over several, pass a function of the landmark count, such as [[chiral_reference]], as `ref_shape`, and each count gets its own reference. The dashboard and the command-line recipe do this for closed curves.

| output | what it holds |
|---|---|
| `MMD` | the statistic at each (r, n_re, test) |
| `rslt` | the decision: 1 fail to reject, 0 reject |
| `tThresh` | the p-values |
| `wit1`, `wit2` | the witness values |
| `SST1`, `SST2` | both ensembles' shape tensors |

Cells where `r` exceeds d·(n_re − d) are left empty (NaN) rather than tested. The decisions feed [[decision_land]] and the [[decision_landscape]]. The gated alternative is [[gmmd|shape_gmmd]].
