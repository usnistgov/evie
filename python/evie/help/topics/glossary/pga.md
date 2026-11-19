+++
id = "pga"
kind = "term"
title = "Principal geodesic analysis (PGA)"
short = "PCA on a manifold: the main directions in which shapes vary from the mean."
category = "manifold"
aliases = ["PGA", "tPCA", "tangent PCA", "principal geodesic analysis", "modes"]
see_also = ["Gr_PGA", "SPD_PGA", "r", "tangent_space"]
+++
Every shape is mapped into the [[tangent_space]] at the [[intrinsic_mean]], and ordinary principal component analysis is run there. The principal directions, carried back along geodesics, are the **modes** of shape variation: the main ways shapes in the ensemble differ from the mean.

The first mode explains the most variation, the second the most of what remains, and so on. The singular values (`Sigma`) say how much each mode carries, and the spectrum plot shows how quickly they fall off.

A shape's coordinates in the first [[r]] modes are its **normal coordinates** `gr_coords`. They are what the two-sample tests compare.

Choosing `r` is a modeling claim: that the first `r` modes carry the structure and the rest are negligible. See [[dgr]] for what that means for distances.
