+++
id = "phase"
kind = "param"
title = "phase: restrict to one phase"
short = "Analyse only grains of one crystallographic phase."
category = "ebsd"
see_also = ["grain", "ci_floor"]
sources = ["SegParams.phase"]
+++
In a multi-phase scan, only points of this phase id are used. Ids start at 1; 0 marks non-indexed points. Leave it unset to use every phase.
