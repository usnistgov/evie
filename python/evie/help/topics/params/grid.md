+++
id = "grid"
kind = "param"
title = "r_vals and nre_vals: the test grid"
short = "The r and n_re values a two-sample comparison is run over."
category = "mmd"
aliases = ["r_vals", "nre_vals", "grid"]
see_also = ["r", "n_re", "decision_landscape", "ambiguity"]
sources = ["RunSpec.r_vals", "RunSpec.nre_vals"]
+++
A two-sample comparison runs one test for every pair of `r` in `r_vals` and `n_re` in `nre_vals`. Each decision rests on modeling choices, so the grid shows whether the conclusion survives changing them (see [[decision_landscape]]).

Give either a comma list, `10,50,100`, or a range, `start:step:stop` (`10:20:90` means 10, 30, 50, 70, 90).

Cells where `r` exceeds d·(n_re − d) are skipped. Every entry must be at least 1; `r` values stop at 500 and `n_re` values at 2000, as in a one-ensemble run, and each list may hold at most 2000 values. For the landscape's rejection rate and ambiguity to mean anything, give at least two values of each.
