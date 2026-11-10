+++
id = "spd_manifold"
kind = "term"
title = "SPD manifold SPD(d)"
short = "Symmetric positive-definite d×d matrices; here, how a shape is scaled and stretched."
category = "manifold"
aliases = ["SPD", "SPD(2)", "anisotropic scaling"]
see_also = ["sst", "grassmannian", "eigenvalues", "SPD_intrinsicmean", "SPD_PGA"]
+++
Each curve's scaling is a d×d symmetric positive-definite matrix `P`. Its eigenvectors are the curve's principal axes, and its [[eigenvalues]] are the scale along each. A circle has equal eigenvalues; an elongated shape has unequal ones.

For planar curves SPD(2) is three-dimensional (d(d+1)/2 = 3 numbers per curve). Principal geodesic analysis there keeps all three directions: a three-dimensional space has no nuisance directions to discard.

Like the [[grassmannian]], SPD(d) is curved. Means and distances use its own geometry (matrix logarithm and exponential), not entrywise averages.
