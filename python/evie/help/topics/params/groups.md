+++
id = "groups"
kind = "param"
title = "group_a and group_b: the two ensembles"
short = "Which two subfolders a two-sample test compares."
category = "mmd"
aliases = ["group_a", "group_b", "ensembles", "--groups"]
see_also = ["seg_kw_per_label", "mmd"]
sources = ["RunSpec.group_a", "RunSpec.group_b"]
+++
Each subfolder of the dataset is one ensemble. The two to compare are chosen like this:

- **Named explicitly**: those two, in that order. Give both or neither.
- **Not named, exactly two subfolders**: those two.
- **Not named, three or more**: the run stops and asks. Taking the first two would silently drop the rest.
- **Not named, one subfolder plus loose images**: the run also stops. Loose images in the top folder are labelled `root`, and "subfolder versus root" is almost never the comparison intended.

The `evie-mmd-g2image` reference script takes them as `--groups A B`. MATLAB's `mmdG2Image.m` takes them as `groups = {'A','B'}`.
