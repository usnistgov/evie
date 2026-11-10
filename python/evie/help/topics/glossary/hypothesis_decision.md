+++
id = "hypothesis_decision"
kind = "term"
title = "Reject H0 / fail to reject H0"
short = "The outcome of one two-sample test at one grid point."
category = "mmd"
aliases = ["Reject H0", "Fail to reject H0", "H0", "null hypothesis", "rslt", "accept"]
see_also = ["mmd", "alpha", "decision_landscape", "ambiguity"]
+++
The null hypothesis H0 is that both ensembles come from the same distribution.

- **Reject H0** (p ≤ α): the test found evidence that the ensembles differ. Stored as `rslt = 0` and drawn as ✕.
- **Fail to reject H0** (p > α): the test did not find evidence of a difference. Stored as `rslt = 1` and drawn as ○.

**Failing to reject is not evidence of sameness.** It means this test, at this sample size and these settings, could not tell the ensembles apart. A small ensemble, a weak effect, or a poor choice of `r` can all produce it.

Decisions are made at every (r, n_re) point of the grid. Read them together, in the [[decision_landscape]], rather than trusting any one cell.
