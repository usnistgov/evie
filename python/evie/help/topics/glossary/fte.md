+++
id = "fte"
kind = "term"
title = "FTE: failed to explain"
short = "The joint test found a difference that neither part, tested alone, could claim."
category = "mmd"
aliases = ["FTE", "failed to explain", "coupling"]
see_also = ["gated_tree", "gmmd"]
+++
In the [[gated_tree]], FTE is the leaf where the gate rejected but neither marginal test did.

**It is a disjunction, not a verdict.** Either of two things can produce it:

- **Pure coupling**: undulation and scaling are related differently in the two ensembles, though each looks the same on its own.
- **A marginal difference too small for the marginal tests to detect**: they run at α/2 on less information than the joint test.

Never report FTE as "the ensembles differ in coupling" without that caveat.

It is also the leaf most sensitive to chance. Under pure coupling both marginal tests face a true null, so a single-seed FTE result fails to reproduce roughly 5% of the time. **State the seed** when you report one.
