+++
id = "sst_rmse"
kind = "routine"
title = "sst_rmse: reconstruction error"
short = "Per-shape reconstruction error, and error as modes are added."
category = "sst"
python = "evie.planar_curves.sst_rmse"
matlab = "sst_rmse"
see_also = ["rmse", "sst_approx", "r"]
+++
It measures how far each shape's reconstruction ([[sst_approx]]) lies from the original, and how that error changes as more modes are kept. It also picks out the worst-reconstructed shapes for inspection. See [[rmse]] for how to read the numbers.
