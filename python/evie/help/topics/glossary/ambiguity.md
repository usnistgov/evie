+++
id = "ambiguity"
kind = "term"
title = "Ambiguity"
short = "How split the decisions are across landmark counts: 0 unanimous, 1 an even split."
category = "mmd"
aliases = ["ambig"]
see_also = ["decision_landscape", "decision_land"]
+++
For each `r`, the decisions across all landmark counts `n_re` give a rejection rate P(reject) and an acceptance rate P(accept). Missing cells, where `r` is too large for that `n_re`, are left out of both. Then:

```
ambiguity = 4 · P(accept) · P(reject)
```

- **0**: every landmark count gave the same decision.
- **1**: they split exactly half and half, the least certain the grid can be.

High ambiguity says the conclusion at that `r` depends on how finely the curves were sampled.
