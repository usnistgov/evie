+++
id = "seed"
kind = "param"
title = "seed: random seed for a run"
short = "Seeds NumPy's global random state at the start of a run."
category = "pipeline"
aliases = ["random seed", "reproducibility"]
see_also = ["shuff", "fte"]
sources = ["RunSpec.seed"]
+++
When set, NumPy's global random generator is seeded at the start of the run, so any step that draws from it repeats exactly.

The permutation tests do **not** depend on it. They draw from their own generator, seeded to a fixed value, so their p-values repeat from run to run whether or not you set this.

- **Do** state the seed whenever you report a result that depends on chance, above all an [[fte]] leaf of the gated tree.
