+++
id = "pmmd"
kind = "routine"
title = "pmmd: one MMD test on shape coordinates"
short = "Permutation MMD tests on Grassmannian and/or SPD coordinates."
category = "mmd"
python = "evie.mmd.mmd.pmmd"
matlab = "pMMD"
aliases = ["pMMD", "mmdTestBoot"]
see_also = ["mmd", "test", "alpha", "shuff", "bandwidth", "witness_function"]
+++
Given both ensembles' coordinates `gr_coords` (undulation) and `spd_coords` (scaling), it runs a separate permutation MMD test on each block that [[test]] selects. Each test returns its statistic, p-value, decision and witness values.

Each test draws its permutations from its own seeded stream: `seed` for the Grassmannian test and `seed + 1` for the SPD test, so the two are calibrated independently. All of a test's permutations are drawn before any is evaluated, so the answer does not depend on which code path computed it.

`permutations='matlab'` replays the permutations MATLAB's `mmdTestBoot.m` draws for the same seeds, for exact parity with a MATLAB run. It refuses the median-heuristic bandwidth above 1000 pooled shapes, where MATLAB draws a subsample first; pass the bandwidth explicitly there.

See [[mmd]] for the statistic, kernel and p-value conventions.
