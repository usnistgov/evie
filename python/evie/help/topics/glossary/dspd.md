+++
id = "dspd"
kind = "term"
title = "dSPD: scaling distance from the mean"
short = "How far a shape's scaling and stretch lie from the mean scaling."
category = "output"
aliases = ["dSPD", "SPD distance"]
see_also = ["dgr", "dprod", "spd_manifold", "eigenvalues"]
+++
`dSPD` is the geodesic distance on the [[spd_manifold|SPD manifold]] between a shape's scaling matrix and the mean scaling `P0`. Large values mark shapes that are unusually large, small, or elongated for the ensemble, whatever their undulation.

All three SPD(2) directions are kept, so unlike [[dgr]] this is the full distance on its factor.
