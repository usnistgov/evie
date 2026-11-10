+++
id = "seg_kw_per_label"
kind = "param"
title = "Per-subdirectory segmentation"
short = "Segment each ensemble's subfolder with its own method and settings."
category = "segmentation"
aliases = ["per-subdir", "per subdirectory", "persub"]
see_also = ["seg_type", "groups"]
sources = ["RunSpec.seg_kw_per_label"]
+++
In a two-sample comparison, each subfolder can be segmented with its own method and settings: for example, images from two instruments that need different treatment.

It is available when the dataset has at least two subfolders: the dashboard's per-subdirectory switch, or the terminal UI's "Different segmentation per subdirectory?". A headless configuration carries it as `[run.seg_kw_per_label.<folder>]` tables. The MATLAB scripts do not offer it yet: `mmdG2Image.m` segments every subfolder with the same settings.

**Different segmentation can itself create a difference between ensembles.** Use it when the images genuinely need it, and say so when you report the result.
