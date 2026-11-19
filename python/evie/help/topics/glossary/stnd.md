+++
id = "stnd"
kind = "term"
title = "Coordinate standardization (stnd)"
short = "Optionally rescale coordinates by the first ensemble's spread before testing; off by default."
category = "mmd"
aliases = ["standardization", "standardize"]
see_also = ["mmd", "bandwidth"]
+++
With `stnd` on, each coordinate of both ensembles is divided by the **first** ensemble's standard deviation of that coordinate before the test. The second ensemble is scaled by the first one's spread, so the two stay comparable. Coordinates are not centered: shape coordinates are already centered at the mean.

The dashboard and the terminal UI run with `stnd` **off**. The coordinates are already geodesic coordinates in a common tangent space, so their relative sizes carry meaning that standardization would erase.
