+++
id = "persistence_diagram"
kind = "term"
title = "Persistence diagram"
short = "Birth and death of topological features as a filtration grows."
category = "tda"
aliases = ["persistence", "barcode", "H1"]
see_also = ["vietoris_rips", "wasserstein", "bottleneck"]
+++
As a scale parameter grows, features appear and later disappear: connected components (H₀), loops (H₁), voids (H₂). Each feature is a point (birth, death).

Points far from the diagonal lived long and are structure. Points near it are short-lived noise.

A feature still alive when the computation stops at its largest scale has death = ∞. It is **counted**, because it is a real feature observed alive across the whole range examined. Dropping infinite bars undercounts, worst at large scales.
