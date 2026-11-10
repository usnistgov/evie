+++
id = "decision_landscape"
kind = "term"
title = "Decision landscape"
short = "Every test decision across the (r, n_re) grid, drawn together."
category = "mmd"
aliases = ["dland", "landscape"]
see_also = ["decision_land", "ambiguity", "grid", "hypothesis_decision"]
+++
A two-sample comparison runs one test at each point of a grid of [[r]] (modes kept) and [[n_re]] (landmarks). The landscape draws every decision: ○ fail to reject, ✕ reject. It also shows the rejection rate and [[ambiguity]] across landmark counts for each `r`.

It answers a question a single test cannot: **does the conclusion depend on the settings?**

- A landscape that rejects everywhere, or accepts everywhere, is robust.
- One that flips between neighbouring cells shows the outcome hinges on `r` or `n_re`. That is worth saying out loud rather than picking the cell you like.

A known blind spot: at very low `r` the retained modes may miss the difference entirely. Accepting at r = 2 and rejecting at r ≥ 4 is a real pattern, not noise.
