+++
id = "grassmannian"
kind = "term"
title = "Grassmannian Gr(d, n)"
short = "The space of d-dimensional subspaces of ℝⁿ; here, the space of shape undulations."
category = "manifold"
aliases = ["Gr", "Gr(2,n)", "undulation"]
see_also = ["sst", "spd_manifold", "Gr_intrinsicmean", "Gr_PGA", "cut_locus"]
+++
A curve sampled at `n_re` landmarks in d dimensions is an n_re × d matrix. After standardization, the curve is represented by the **column span** of that matrix: a d-dimensional subspace of ℝ^n_re, which is one point on Gr(d, n_re).

A subspace does not change when its matrix is multiplied by any invertible d×d matrix. So a point on the Grassmannian ignores rotation, reflection, scaling and shear. What remains is the **undulation**: the pattern of bumps and wiggles along the curve. Scaling and stretch are kept separately, on the [[spd_manifold|SPD manifold]].

For planar curves d = 2; for space curves d = 3.

Distances, means and principal directions on the Grassmannian are computed with its own geometry (log and exp maps from SVDs), not by treating the matrices as flat vectors. See [[tangent_space]].
