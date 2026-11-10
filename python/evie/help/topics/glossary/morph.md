+++
id = "morph"
kind = "term"
title = "morph: top-hat segmentation"
short = "A texture operator: picks out bright structures smaller than a disk. The default method."
category = "method"
aliases = ["top-hat", "tophat", "morph_radius", "erosion_radius"]
see_also = ["seg_type", "mask", "scale"]
sources = ["SegParams.morph_radius", "SegParams.erosion_radius"]
+++
A white top-hat with a disk of radius `morph_radius` keeps bright features smaller than the disk and removes the slowly varying background. An erosion of radius `erosion_radius` then separates touching features. Otsu's threshold turns the result into a mask. (MATLAB: `imtophat` then `imerode`.)

**It is a texture operator.** It suits images with structure at many scales, such as solar frames and SEM cross-sections.

- **Do** use it on textured images.
- **Don't** use it on clean two-level silhouettes. With no texture to find, it shatters each object into fragments instead of tracing its outline. Use [[mask]] for those.

Raise `morph_radius` to keep larger features.
