+++
id = "witness_function"
kind = "term"
title = "Witness function"
short = "Which shapes drive a detected difference, and towards which ensemble."
category = "mmd"
aliases = ["witness", "wit1", "wit2", "whist"]
see_also = ["mmd", "pmmd"]
+++
The witness function is the difference of the two ensembles' kernel mean embeddings, evaluated at each shape.

- **Large positive values** mark shapes typical of the first ensemble and unlike the second.
- **Large negative values** mark the reverse.
- **Values near zero** are shapes both ensembles could have produced.

Colouring shapes by their witness value shows *where* in shape space the ensembles differ. That makes it the natural follow-up to a rejection.

The MMD test runs over a grid of `(r, n_re)` cells, and each cell has its own witness function. The dashboard shows one cell's witness and names it, for example *witness gr · r 75 · n_re 1000 · scale 2*. That is the test cell, not the reconstruction `r` of the r slider. A run keeps coordinates for one `n_re`: the largest, when the grid is listed in ascending order. By default the witness is the one at the largest `r` tested there, and the witness picker moves it to any other `r` tested at that `n_re`. The SPD witness uses every SPD coordinate, so it does not depend on `r`, and its label leaves `r` out.

Witness values are not saved. They are recomputed on load from the saved coordinates and kernel settings.
