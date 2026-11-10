+++
id = "watershed"
kind = "term"
title = "watershed: basins of intensity"
short = "Treats intensity as terrain and splits it along the ridges between basins."
category = "method"
see_also = ["seg_type"]
+++
The inverted image is treated as a landscape, and regions grow from each local basin until they meet. The meeting lines are the region boundaries. (MATLAB: `watershed(imcomplement(img))`.)

It separates touching or overlapping objects well. On noisy images it tends to over-split into many small regions; [[min_arc]] and [[scale]] help control that.
