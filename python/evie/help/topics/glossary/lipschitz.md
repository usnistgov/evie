+++
id = "lipschitz"
kind = "term"
title = "Lipschitz constant (MATLAB only)"
short = "Worst-case rate of change along a reconstructed curve."
category = "output"
aliases = ["Lipschitz"]
see_also = ["rmse", "sst_approx"]
+++
An estimate of the steepest rate of change along a reconstructed curve. High values point to sharp corners or near-discontinuities introduced by reconstructing from few modes.

It is computed only on the MATLAB surface, and only when Chebfun is installed (not under Octave). The Python surface reports [[rmse]] and has no Lipschitz estimate.
