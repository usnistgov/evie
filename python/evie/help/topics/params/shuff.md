+++
id = "shuff"
kind = "param"
title = "shuff: permutations"
short = "How many random relabellings build each test's null distribution."
category = "mmd"
aliases = ["permutations", "bootstrap", "B"]
see_also = ["mmd", "alpha", "seed"]
sources = ["RunSpec.shuff"]
+++
The null distribution is built by shuffling the ensemble labels `shuff` times and recomputing the statistic. With B shuffles:
- The p-value is (1 + #{null ≥ observed}) / (1 + B), so it cannot be 0.
- Its resolution is 1/(B + 1).

More shuffles give finer p-values but take proportionally longer.
- Make B large enough that α is well resolved: with α = 0.05, B = 200 resolves steps of about 0.005.
- The `evie-mmd-g2image` reference script defaults to 1000.
- The dashboard and headless runs accept at most 10,000.
