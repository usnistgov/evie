+++
id = "multi_otsu"
kind = "term"
title = "multi_otsu: several intensity classes"
short = "Splits the intensity histogram into several classes and keeps the brightest."
category = "method"
aliases = ["Otsu", "multi-Otsu", "multi_otsu_classes"]
see_also = ["seg_type"]
sources = ["SegParams.multi_otsu_classes"]
+++
Otsu's method picks the thresholds that best separate the intensity histogram into `multi_otsu_classes` groups. It suits images with a few distinct intensity levels, such as phases in a micrograph.

The classes are capped at 5. The search is exhaustive over histogram bins and grows combinatorially: 6 classes can take hours.
