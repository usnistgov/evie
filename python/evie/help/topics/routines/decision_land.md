+++
id = "decision_land"
kind = "routine"
title = "decision_land: rates and ambiguity over the grid"
short = "Turns a grid of decisions into rejection rates and ambiguity for each r."
category = "mmd"
python = "evie.mmd.decision_land.decision_land"
matlab = "decision_land"
see_also = ["decision_landscape", "ambiguity", "shapemmd"]
+++
For each `r`, it counts the decisions across all landmark counts, leaving out empty cells, and returns:
- the probability of rejecting and of accepting;
- the [[ambiguity]], 4 · P(accept) · P(reject).

These are the numbers drawn in the [[decision_landscape]].
