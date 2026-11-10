+++
id = "bottleneck"
kind = "term"
title = "Bottleneck distance (diagrams)"
short = "The worst single move needed to match two persistence diagrams."
category = "tda"
aliases = ["bottleneck distance"]
see_also = ["wasserstein", "persistence_diagram"]
+++
Like the [[wasserstein]] distance, but it takes the largest distance any one point must move instead of the total. It reflects the single most different feature and ignores the rest, so it is stable but coarse.
