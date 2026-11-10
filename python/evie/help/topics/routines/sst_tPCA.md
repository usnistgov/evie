+++
id = "sst_tPCA"
kind = "routine"
title = "sst_tPCA: both ensembles in one chart"
short = "Puts two ensembles through SRQD and PGA together, so their coordinates are comparable."
category = "sst"
python = "evie.mmd.shapemmd.sst_tPCA"
matlab = "sst_tPCA"
see_also = ["shapemmd", "srqd", "Gr_PGA", "SPD_PGA", "reference_shape", "cut"]
+++
A two-sample test only makes sense if both ensembles are described in the **same** coordinates. This routine:

- runs [[srqd]] on the two ensembles with one shared [[reference_shape]], which may be given as a function of the landmark count, such as [[chiral_reference]];
- computes one intrinsic mean and one set of PGA modes from the pooled shapes, on both the Grassmannian and SPD;
- expresses every shape of both ensembles in that shared basis.

It is called once per landmark count by [[shapemmd]] and [[gmmd|shape_gmmd]]. With [[cut]] on, shapes beyond the convexity radius are removed from the **pooled** set first, so either ensemble can come back smaller than it went in.
