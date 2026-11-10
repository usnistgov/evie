# Lithium-ion battery cross-sections

Six scanning-electron-microscopy cross-sections of lithium-ion battery
electrodes, in two groups of three by condition:

```
data/battery_images/
  new/   new_0.tif  new_1.tif  new_2.tif     'new' condition
  old/   old_0.tif  old_1.tif  old_2.tif     aged / degraded condition
```

Subdirectory names are ensemble labels, so this is a **two-group dataset** and
the `mmdG2Image` two-sample workflow runs on it unaided. The question it poses
is a real one rather than a demonstration: *does cycling change the shape
distribution of the segmented particles?*

## Attribution (required)

**Provided by Andrew Glaws, National Laboratory of the Rockies (NLR)** —
formerly the National Renewable Energy Laboratory (NREL).

**Please credit NLR in any figure, talk or paper derived from these images.**
Crediting the laboratory is the condition under which they are redistributed
here; it is not optional courtesy.

These images are the basis of the battery study in:

> Z. Grey, N. Fisher and A. Glaws, "Explainable Binary Classification of
> Separable Shape Ensembles", *Journal of Mathematical Imaging and Vision*
> **68**(5), 2026.
> [doi:10.1007/s10851-026-01337-2](https://doi.org/10.1007/s10851-026-01337-2)

## What the images are

16-bit grayscale TIFF, 1024 × 943 pixels, losslessly compressed (deflate),
about 0.75 MB each and 4.6 MB for all six. That is still most of this
repository's data budget, so the three-per-group subset is the whole dataset
here rather than a sample of a larger one on disk.

**Scale: 95.24 nm per pixel** (a horizontal field width of 97.52 µm), the same
for all six. These values come from the microscope's acquisition record, which
the files no longer carry: it also identified the instrument and its operator
account, so it was removed. The pixel data is unchanged, bit for bit.

A battery cross-section is not a silhouette: the particles are densely packed
and separated by thin boundaries, so the segmentation problem is genuinely
harder than the solar or MPEG-7 demos, and the parameters below are not the
defaults.

## Using them

```bash
evie-mmd-g2image --data-path data/battery_images
```

```matlab
cd matlab/EBC
% in mmdG2Image.m, set:
%   img_dir = fullfile(DATA_PATH, 'battery_images');
mmdG2Image
```

**A sub-region crop is usual here.** In MATLAB it is `[1 151; 1000 850]`
(1-based columns 1–1000, rows 151–850); in Python, `BATTERY_SUB_REG =
((150, 850), (0, 1000))`, the same pixels. It trims the mount and scale bar,
which are not electrode material and which segmentation would otherwise trace
as shapes. Without it you get boundaries that are real curves in the image but
not particles.

`morph` segmentation is correct for these, unlike the bilevel MPEG-7
silhouettes: an SEM cross-section *does* carry texture, which is what the
top-hat is for.
