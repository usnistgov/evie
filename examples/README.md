# Worked examples

One small, self-contained script per processing step of the two headline
workflows. Each prints its inputs and outputs with shapes, saves a figure, and
ends with the one thing worth taking away.

They are **independently runnable in any order**. Each rebuilds whatever
upstream state it needs rather than reading a file some earlier script left
behind — a cache that can go stale against the code produces documentation that
is wrong while looking right.

```bash
# Python — everything, or one track, or by number
python examples/python/run_all.py
python examples/python/run_all.py g2image
python examples/python/run_all.py 03 06
python examples/python/run_all.py --fast        # smaller parameters, for CI

# a single example
python examples/python/g2image/03_srqd.py
```

```matlab
% MATLAB or Octave, from the repository root
addpath(fullfile(pwd,'examples','matlab'));
run_all
run_all g2image
```

Figures are written to `examples/_output/`, which is gitignored — they are
rebuilt on every run, not carried by the repository.

To check the whole thing works rather than just read about it, see
**[`VERIFYING.md`](VERIFYING.md)** — the test suite, the twelve parity
tests, and an explicit account of what none of them cover.

---

## G2Image — one dataset, described

Runs on `data/sun`: a single solar image, which segments into a few hundred
closed curves. **The sample size in this pipeline is the number of shapes, not
the number of images.**

Python and MATLAB step numbers line up, so `03_srqd.py` and `e03_srqd.m` are
the same step. The `e` prefix exists because a MATLAB script name has to be a
valid identifier and so cannot begin with a digit.

| Step | Python | MATLAB / Octave |
|---|---|---|
| Import and segment | `01_import_and_segment.py` | `e01_import_and_segment.m` |
| Arc-length reparameterization | `02_reparameterize.py` | `e02_reparameterize.m` |
| SRQD | `03_srqd.py` | `e03_srqd.m` |
| Grassmannian intrinsic mean | `04_grassmannian_mean.py` | `e04_grassmannian_mean.m` |
| Log / exp maps | `05_log_exp_maps.py` | `e05_log_exp_maps.m` |
| Grassmannian PGA and the cut locus | `06_grassmannian_pga.py` | `e06_grassmannian_pga.m` |
| Visualizing the PGA modes | `07_pga_modes.py` | `e07_pga_modes.m` |
| SPD PGA | `08_spd_pga.py` | `e08_spd_pga.m` |
| Reconstruction and RMSE | `09_reconstruction.py` | `e09_reconstruction.m` |
| Distances and clustering | `10_distances_clusters.py` | `e10_distances_clusters.m` |

## mmdG2Image — two populations, compared

Runs on `data/sun_temporal`: the same SDO/AIA 193 channel one day apart, one
subdirectory per date. Same instrument, same channel, different day, so the
contrast is physical and the answer genuinely open — which is the honest shape
of the question this pipeline exists to ask. `data/MPEG7` (20 apples, 20 bats)
still backs `check_sweep_mask_parity` and contrasts by shape *class*, so it has
a knowable right answer — but it is fetched rather than shipped (no license
accompanies CE-Shape-1), and `morph` segmentation of those bilevel silhouettes
is not a showcase worth putting in front of a reader anyway.

| Step | Python | MATLAB / Octave |
|---|---|---|
| Two ensembles from subfolders | `01_two_ensembles.py` | `e01_two_ensembles.m` |
| One chart for both ensembles | `02_joint_chart.py` | `e02_joint_chart.m` |
| MMD over an (r, n_re) grid | `03_mmd_grid.py` | `e03_mmd_grid.m` |
| Witness functions | `04_witness.py` | `e04_witness.m` |
| Decision landscapes and ambiguity | `05_decision_landscape.py` | `e05_decision_landscape.m` |
| Scale sweep via mask replay | `06_scale_sweep.py` | `e06_scale_sweep.m` |
| The gated decision tree | `07_gated_tree.py` | `e07_gated_tree.m` |

**Every step exists in both languages: 17 and 17.** The scale sweep reaches the
mask cache differently on each — Python passes `mask_out=[]` to `grey_seg`,
MATLAB takes `import_and_segment`'s optional fourth output — because
`import_and_segment`'s `preprocess()` is a subfunction there and cannot be
called from outside, so handing raw `imread` output to `grey_seg` would quietly
analyze the wrong thing. Same cache, same claim, different door.

**Two findings reproduce in both languages independently**, which is the point of
having twins at all:

- All five leaves of the gated tree, including **FTE**.
- The decision landscape's blind spot: the Grassmannian channel **accepts at
  `r = 2` and rejects at every larger `r`**, while ambiguity reads 0.000
  throughout — because each row really is internally unanimous.

---

## Things these examples exist to show

Several of them demonstrate a point that is easy to state and easy to get wrong,
so they measure it rather than asserting it:

- **`02_reparameterize`** — arc length converges at O(h⁴): the refinement ratios
  come out near 16, and the example says plainly that the last one runs high
  because the error has reached machine precision, not because the method got
  better.
- **`03_srqd`** — the decomposition is `Xre = Xstnd·P·Rᵀ + b`. Rotation is its
  own factor; drop the `Rᵀ` and the error becomes image-scale. Checked across
  the whole ensemble, because shape 0 is the Procrustes reference and would
  show nothing on its own.
- **`06_grassmannian_pga`** — `‖T‖` is the rank-*r* **model radius** and
  `‖Δ‖` is the true geodesic distance. The cut-locus test must use the second:
  the number of shapes flagged by `‖T‖` changes with *r* while the true count
  does not, so a validity test built on `‖T‖` would be circular.
- **`05_decision_landscape`** — ambiguity is computed across `n_re` at fixed
  `r`, so it is **blind to disagreement between rows by construction**. The
  example finds a real case: the Grassmannian channel accepts at `r = 2` and
  rejects at every larger `r` while reporting ambiguity 0.000 throughout.
- **`06_scale_sweep`** — mask replay is *bit-identical* to re-segmenting, not an
  approximation. The example checks every point of every curve rather than
  repeating the claim, in both languages, and both measure about the same
  speedup (≈2.2×) on the same crop. That agreement is the thing to look for —
  not identical seconds.
- **`07_gated_tree`** — `alpha` is the **total** budget and `gmmd` applies the
  α/2 split itself. The FTE leaf is a **disjunction** — genuine coupling *or* a
  marginal difference below the power of the marginal tests — and reporting it
  as a coupling verdict overclaims.

## Two differences between the languages you will notice

**`morph_radius` is Python-only.** `grey_seg.m` hard-codes `strel('disk',50)`.
The Python examples set 20 to keep segmentation near 6 s, so the MATLAB twins
take longer and produce a different curve count — 172 against 310. The pipeline
is the same; the knob is not exposed in both languages.

**`Sigma` has a different type.** MATLAB's `Gr_PGA` returns the singular value
*matrix* straight from `svd`; Python's `PGAResult.Sigma` is already a vector.

**Argument order differs for reparameterization.** MATLAB is
`planar_reparam(X, n, conds)`; Python is `arc_length_reparam(n_re, X, conds)` —
the curve and the landmark count are swapped.

**`shapemmd` returns 11 outputs in MATLAB, 9 in Python** (which drops `P0` and
`L_r`).

**The two languages count `data/sun_temporal` differently.** At `min_arc=200`,
MATLAB reports 100 curves for `2026-08-29` and 39 for `2026-08-30`; Python
reports 117 and 66. Same three frames, same threshold — the gap is
`morph_radius` again, 20 in the Python examples against the hard-coded 50 in
`grey_seg.m`, and a 101×101 structuring element erases more small structure.
Both languages print their own counts rather than implying they agree.

The same gap erases `data/MPEG7/bats/bat-8.png` outright on the MATLAB side —
it is 168 pixels tall, smaller than the element — so MATLAB sees 39
images there where Python sees 40.

⚠ **Under Octave, `params.nml_dist = 'squaredeuclidean'` is required** for
anything touching the MMD kernel. The default is MATLAB's
`'fastsquaredeuclidean'`, which Octave's `pdist2` does not implement — and it
fails with `pdist2: missing value in optional name/value paired arguments`
from several layers down, which is not a hint. `mmd_params.m` sets it.

## Boundary column order — the same in both languages, and easy to invert

Contour tracers emit `(row, col)`, and **both** languages swap to `(x, y)` before
returning: MATLAB in `critEnsemble.m` (line 50, documented in its own header),
Python in `mask_level_set` / `boundaries_from_masks`. So an overlay is always
`plot(c(:,1), c(:,2))` / `ax.plot(c[:, 0], c[:, 1])`.

Inverting it mirrors every curve about the diagonal, and on a near-round object
like the solar disk the result looks entirely plausible — which is precisely why
three of these examples shipped with it backwards before anyone measured. The
same trap applies to the crop: `sub_reg` is applied *before* tracing, so
boundaries come back in crop coordinates and must be drawn over the cropped
image, not the full frame.

## Running the MATLAB examples headlessly

⚠ On Octave 10.3, `graphics_toolkit('gnuplot')` alone is **not** enough.
`graphics_toolkit()` will correctly report `gnuplot` afterwards, but a figure
made with `figure('visible','off')` still comes back on `fltk` and printing it
fails with *"rendering with fltk toolkit requires visible figure"*. The toolkit
has to be named on the figure itself; `example_figure.m` does that.

⚠ **Under gnuplot, never touch a graphics handle inside a loop.** Setting the
gnuplot default is what makes headless printing work, and it also makes every
update to a graphics object very expensive. `critEnsemble` used to drive a
`waitbar` once per contour: measured on 105 contours from one 1025² mask, that
function took **2.06 s under qt and 74.00 s under gnuplot** — a 36× penalty in a
routine that draws nothing, with `bwboundaries`, `maskLevelSet` and the
numerics all unaffected. It now skips the bar unless a GUI is running, which
took `critEnsemble` to **0.55 s** on both toolkits and the whole MATLAB suite
from 183 s to 141 s *while gaining an example*. Results are bit-identical; the
guard touches only the progress bar. If an example ever slows by an order of
magnitude for no visible reason, look for a graphics handle in a loop.

⚠ **Read the printed marker, not the exit status.** On the Octave 10.3 Windows
build these were developed against, the process exits with `0xC0000005` — an
ImageMagick access violation — *after all work has finished and every figure has
been written*. Bisected: no `imread` exits 0, one MPEG7 PNG exits 0, one solar
JPEG exits 0; it is `import_and_segment` on the solar frame that leaves
ImageMagick faulting at teardown, and an explicit `exit(0)` does not avoid it.
`run_all` therefore ends with

```
EXAMPLES: n/m PASSED
```

and that line is the thing to check.

## Parameters

Deliberately small — `n_re = 200`, `r = 20` — so every example reruns in
seconds. The notebooks in `python/notebooks/` are the full-scale reference;
production defaults are `r = 150`, `n_re = 1000`.
