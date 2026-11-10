+++
id = "alpha"
kind = "param"
title = "alpha: significance level"
short = "The p-value at or below which a test rejects."
category = "mmd"
aliases = ["significance", "significance level"]
see_also = ["hypothesis_decision", "shuff", "gated_tree"]
sources = ["RunSpec.alpha"]
+++
A test rejects H0 when p ≤ α. Under no real difference, a test rejects falsely with probability about α.

- The dashboard, terminal UI and headless runs default to the value shown below.
- The `evie-mmd-g2image` reference script defaults to 0.01, and prints what it used.

For the gated tree, α is the **total** budget: the gate runs at α and the two marginals at α/2 each. Pass the total, not a pre-halved value.

A grid of tests at the same α will show some rejections by chance alone. Read the whole [[decision_landscape]], not a lucky cell.
