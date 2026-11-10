+++
id = "gated_tree"
kind = "term"
title = "Gated decision tree (gMMD)"
short = "One joint test decides whether there is a difference; only then do the parts say whose it is."
category = "mmd"
aliases = ["gated MMD", "attribution", "decision tree"]
see_also = ["gmmd", "fte", "alpha", "product_manifold"]
+++
The gated tree explains a difference instead of just detecting one.

- **The gate** is one joint MMD, with a kernel that sees undulation and scaling together (K_f = K_h ∘ K_q, the elementwise product of the two Gram matrices). It runs at the full [[alpha]] and asks: is there any difference at all?
- **The marginals** run only if the gate rejects. Separate tests on undulation and on scaling, each at α/2, ask which part owns the difference.

The result at each grid point is one of five **attributions**:

| code | leaf | meaning |
|---|---|---|
| 0 | no discrepancy | the gate did not reject |
| 1 | explained by undulation | only the Grassmannian marginal rejected |
| 2 | explained by scaling | only the SPD marginal rejected |
| 3 | explained by both | both marginals rejected |
| 4 | FTE | the gate rejected but neither marginal did (see [[fte]]) |

A code of −1 marks a grid point that was never tested.

- **Do** pass the total α: the tree splits it itself.
- **Don't** halve α yourself, or the marginals run at α/4.
