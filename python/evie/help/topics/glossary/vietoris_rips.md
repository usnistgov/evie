+++
id = "vietoris_rips"
kind = "term"
title = "Vietoris–Rips complex"
short = "A shape built from a point cloud by joining points closer than a radius ε."
category = "tda"
aliases = ["Rips", "Vietoris-Rips"]
see_also = ["persistence_diagram"]
+++
Connect every pair of points within distance ε, fill in every triangle whose edges are all present, and so on up in dimension. Growing ε gives a nested sequence of complexes, a filtration, whose persistence summarizes the shape of the point cloud.
