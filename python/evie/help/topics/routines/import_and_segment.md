+++
id = "import_and_segment"
kind = "routine"
title = "import_and_segment: a directory in, curves out"
short = "Reads every image, orientation map or curve file in a directory and returns their boundaries."
category = "segmentation"
python = "evie.img_seg.image_io.import_and_segment"
matlab = "import_and_segment"
see_also = ["grey_seg", "reconstruct_grains", "groups", "seg_type", "sub_reg"]
+++
The first step of every run. It dispatches on file type:

- **Images** (`.tif .png .jpg .bmp`): each is segmented by [[grey_seg]].
- **EBSD orientation maps** (`.ctf .ang`): grains are reconstructed and traced (see [[reconstruct_grains]]).
- **Curve files** (`.csv`, packed `.npz`/`.mat`, and with the GIS extra `.shp .geojson .gpkg`): the curves are read as given, not computed.

A directory that mixes images and orientation maps is refused.

**Subfolder names become ensemble labels.** A directory with subfolders `new/` and `old/` gives two ensembles for a two-sample test. Files in the top folder next to subfolders are labelled `root`.

It returns the boundaries, one label per boundary, and per-file information (name, label, how many shapes each file gave, which method was used). Files are read in a fixed, sorted order, so runs repeat.
