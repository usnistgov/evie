+++
id = "rmse"
kind = "term"
title = "Reconstruction error (RMSE)"
short = "How closely a shape rebuilt from r modes matches the original curve."
category = "output"
aliases = ["RMSE", "reconstruction error", "err"]
see_also = ["sst_approx", "sst_rmse", "r"]
+++
Each shape is rebuilt from only its first [[r]] undulation coordinates, its scaling and its position (see [[sst_approx]]), and compared with the original landmarks.

The root-mean-square gap is the reconstruction error: small means `r` modes capture that shape well. The error per shape is saved as `err`. The error as a function of how many modes are kept (`err_dim`) shows where adding modes stops helping.

Error falls as `r` grows, but a low error is not by itself evidence that the model generalises. Beyond some point extra modes fit noise.
