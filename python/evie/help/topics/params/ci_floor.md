+++
id = "ci_floor"
kind = "param"
title = "ci_floor: scan-quality cut-off"
short = "Ignore poorly indexed points; the direction depends on the file format."
category = "ebsd"
aliases = ["confidence index", "MAD"]
see_also = ["grain", "phase"]
sources = ["SegParams.ci_floor"]
+++
Scan points of poor indexing quality are excluded before grains are reconstructed. The meaning follows the file format:

- **`.ang`**: the confidence index. High is good, so points **below** the value are dropped.
- **`.ctf`**: the mean angular deviation (MAD). Low is good, so points **above** the value are dropped.

Leave it unset to keep every indexed point.
