+++
id = "slic"
kind = "term"
title = "slic: superpixels, then merged"
short = "Tiles the image into superpixels, then merges neighbours of similar intensity."
category = "method"
aliases = ["superpixels", "slic_n_segments", "slic_compactness", "slic_rag_thresh"]
see_also = ["seg_type"]
sources = ["SegParams.slic_n_segments", "SegParams.slic_compactness", "SegParams.slic_rag_thresh"]
+++
SLIC first divides the image into about `slic_n_segments` compact superpixels. Neighbours whose mean intensities differ by less than `slic_rag_thresh` are then merged through a region adjacency graph, so the final boundaries follow intensity edges rather than the regular tiling.

- **Do** keep `slic_compactness` low (around 0.1) on grayscale images. Values suited to colour photographs make the superpixels ignore intensity and come out as a near-regular grid.
- Raise `slic_rag_thresh` for coarser regions.
