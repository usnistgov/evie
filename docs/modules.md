# Module Reference

Detailed per-module function listings for the MATLAB pipeline. Calling
conventions and the **Critical Implementation Details** — cut locus, geodesic
operations, the reconstruction pipeline and Lipschitz estimation — are covered
per module below and in [`reparameterization.md`](reparameterization.md).

## Key Modules

**Planar_Curves/** - Shape standardization & reparameterization
- `SRQD.m` - Main decomposition (variable curves → fixed landmarks); supports optional `ref_shp`, `'QuadWeights'`/`'QuadNodes'` name-value pairs for non-uniform quadrature, and `'Traversal'`.
  - **`'Traversal'`, `'either'` by default:** each curve is also fitted in reverse landmark order and the better fit is kept. Closed curves try all cyclic shifts of both orders; open curves try both orientations, each with its orthogonal map. The coordinates do not depend on the direction of tracing.
  - **Mirror images coincide:** the orthogonal map includes reflections, so a curve and its mirror image register to the same point.
  - **Outputs:** `SST.reversed` and `SST.traversal_margin`. A mirror-symmetric reference ties every curve and raises `SRQD:mirrorSymmetricReference`.
  - **`'given'`** reproduces earlier outputs exactly.
  - The default reference is the first curve, for open curves too: a straight segment cannot choose a traversal. Twin of `evie.planar_curves.srqd(traversal=)`.
- `chiral_reference.m` - A closed reference with no rotational and no mirror symmetry: `r = 1 + 0.55 cos 2t + 0.30 sin(3t + pi/4)`, uniform in arc length, `n_re + 1` rows. Twin of `evie.planar_curves.chiral_reference`
- `check_srqd_traversal.m` - Octave-runnable gate for `'Traversal'` and `chiral_reference`:
  - reversal and mirror invariance under `'either'`, closed and open;
  - `'given'` unchanged;
  - the warning and the refusals;
  - the traversal kept per curve, its margin and the pairwise distances against Python (`1e-9`, measured ~5e-13);
  - `sst_tPCA` forwarding `params.ref_shape`, as an array or as a function of `n_re` such as `@chiral_reference`.

  Expected values from `python/scripts/gen_srqd_traversal_parity_fixture.py`. (`check_sst_pdist_parity.m` pins `'given'`, since its literals predate the option.)
- `sst_approx.m` - Reconstruct original from reduced-dim representation
- `sst_pdist.m` - Chart-free pairwise distances between the SST points of two ensembles: `dGr` (principal angles, after an economy QR of `Xstnd`), `dSPD` (affine-invariant) and `dProd = sqrt(a·dGr² + b·dSPD²)` with factor weights `[a b]` (default `[1 1]`; `a = 1/max(dGr)²`, `b = 1/max(dSPD)²` reproduces the radius form's normalization). No mean or PGA basis enters. Refuses mixed closed/open input. Twin of `evie.planar_curves.sst_pdist`
- `check_sst_pdist_parity.m` - Octave-runnable parity test for `sst_pdist`, `dist_SPD` and `dGr_np`: closed-form inputs (`1e-12`), a closed-form ensemble through SRQD (`1e-10`, measured ~4e-13), and properties (known values, congruence invariance, symmetry, the refusals). Expected values from `python/scripts/gen_sst_pdist_parity_fixture.py`
- `pooled_sst.m` - Several ensembles in ONE shared chart: one reference shape for every curve, one Karcher mean and one PGA basis per factor from the pooled samples, and one dProd normalization, so a distance means the same thing in every ensemble. This is what comparing distances across ensembles needs. Returns a struct with Python's field names; `group` counts from 1. Twin of `evie.planar_curves.pooled_sst`
- `check_tpca_cut.m` - Octave-runnable gate for cut-locus removal across two ensembles (`sst_tPCA`, `params.cut`): off by default; when on, it removes exactly the shapes past π/4, each from its own ensemble, with every per-shape field kept in step; and it refuses an ensemble left with fewer than 2 shapes. `python/tests/test_sst_tpca_cut.py` builds the same curves and asserts the same survivors
- `check_pooled_sst_parity.m` - Octave-runnable cross-language gate for `pooled_sst`: three closed-form ensembles registered against `chiral_reference`, compared on what a PGA basis's sign convention cannot change (distances, radii, dProd and the Gram matrices; `1e-10`, measured ~1e-13), plus the field sizes, the refusals and the default reference. Expected values from `python/scripts/gen_pooled_sst_parity_fixture.py`; `python/tests/test_pooled_sst_parity.py` checks that the literals still come out of Python
- `planar_reparam.m` - Unified arc-length reparameterization via Gauss-Legendre quadrature; accepts `'Nodes'` for custom arc-length-space evaluation and `'cheb'` for Chebyshev interpolant (Lipschitz estimation). Replaces the earlier `cspl_arclen_reparam`, which has been removed. **`'periodic'` always implies a closed curve** — closure is detected on the raw input, re-asserted after dedup, and the post-condition is an error rather than an assumption. Converges O(h⁴); see [`reparameterization.md`](reparameterization.md)
- `check_reparam_convergence.m` - Octave-runnable gate for the two reparameterization invariants: open vs closed periodic input must agree **exactly**, and arc length must converge at ratio ≈16 per doubling (O(h⁴)). Gates the *rate*, not a tolerance — an O(h³) regression would pass any fixed threshold. Python twin: `python/tests/test_reparam_convergence.py`
- `affine_trans.m` - Affine standardization (polar decomposition); supports optional weight vector for weighted SVD
- `cycl_procrustes.m` - Unified cyclic Procrustes alignment with `'fast'` flag (FFT default). Replaces the earlier `cycl_procrustes_fft`, which has been removed from MATLAB (Python keeps a function of that name)
- `unique_lndmk.m` - Unified landmark deduplication with `'pairwise'` (all-pairs) or `'arc'` (consecutive) methods. Replaces the earlier `unique_points` and `unique_arc`, which have been removed from MATLAB (Python keeps functions of those names)
- `knn_minimin.m` - Unified k-NN via minimin distance with `'Strategy'` (`'exhaustive'`/`'direct'`/`'centers'`) and `'DistMethod'` (`'brute'`/`'hull'`/`'gabriel'`)

**Grassmannian/** - Gr(2,n) manifold operations
- `Gr_intrinsicmean.m` - Karcher/Frechet mean via log/exp maps
- `Gr_PGA.m` - Principal Geodesic Analysis with optional cut-locus removal (see Critical Implementation Details below)
- `Gr_log.m`, `Gr_exp.m` - Geodesic operations
- `dGr_np.m` - Geodesic distance between two points (the norm of their principal angles); inputs must have orthonormal columns. Twin of `evie.grassmannian.dGr_np`

**SPD/** - Symmetric Positive Definite matrix operations
- `SPD_intrinsicmean.m`, `SPD_PGA.m` - Mean & PGA on SPD manifold. `SPD_PGA`'s coordinates are **normal coordinates for the affine-invariant metric**: each log map is whitened by the symmetric `X0^(-1/2)` and vectorized with `spd_svec`, so at full rank `norm(S(:,k))` equals `dist_SPD(X0, X(:,:,k))`. Gated by Part D of `check_sst_pdist_parity.m` and `test_spd.py::TestSPDPGANormalCoordinates`
- `spd_svec.m` - Isometric vectorization: the `spd_vec` order with off-diagonals × √2, so the vector norm is the Frobenius norm. Twin of `evie.spd.spd_svec`
- `SPD_log.m`, `SPD_exp.m` - Log/exp maps
- `dist_SPD.m` - Affine-invariant distance from one SPD matrix to a stack of them. Returns the **distance**, not its square; refuses a matrix that is not positive definite. Twin of `evie.spd.dist_SPD`

**MMD/** - Two-sample hypothesis testing
- `mmdTestBoot.m` - Core permutation MMD test on two coordinate blocks; seeded via `params.seed` (default 42), indices drawn client-side so results are pool-independent
- `pMMD.m` - Maximum Mean Discrepancy test on product manifolds; runs each channel at `params.seed + tst - 1` so the marginals never share a permutation stream. Its sixth output, `pval`, is each test's p-value (reject when `pval <= alpha`; the "too close to call" warning is `|pval - alpha| <= 1/(shuff + 1)`). Outputs follow the tests `params.test` selects, so `'spd'` alone returns one column
- `gMMD.m` - Gated MMD: the gated explainable decision tree. One gate at full `alpha` from `K_f = K_h .* K_q`, marginals at `alpha/2` only if it fires, `H_C = 0` deduced by elimination on the FTE leaf. Applies the Bonferroni split *itself* — do not pre-halve `alpha`. MATLAB twin of `evie.mmd.gmmd`
- `mmdFromGram.m` - The block-average core read off a precomputed Gram matrix (no kernel evaluations); what lets `gMMD` share one pair of Grams across gate, marginals and audit. Twin of `evie.mmd.mmd_from_gram`
- `hsicTest.m` - Within-ensemble HSIC independence audit for the FTE leaf; permutes the pairing inside one ensemble with `Kh` held fixed. Twin of `evie.mmd.hsic_test`
- `shapegMMD.m` - Gated tree over an `(r, n_re)` grid: the same `sst_tPCA` sweep and feasibility cap as `shapemmd.m`, with `gMMD` in place of `pMMD`. Returns per-channel `MMD/rslt/pvals` (pages `[gate, t, l]`) plus a categorical `attribution` grid. **Page 1 of `rslt` is the aggregate `H`**, so it feeds `decision_land` unchanged. Opens no waitbar — it is headless by design. Twin of `evie.mmd.shape_gmmd`
- `check_gmmd_parity.m` - Octave-runnable parity test. Parts A–C compare bandwidths, gate/marginal statistics and HSIC to **machine precision** under both `stnd` modes, by feeding both languages the same coordinates or Grams. Part D does the same at the grid level (`1e-11`, measured ~1e-14) and additionally requires `attribution` and pass counts to match **exactly**. p-values are deliberately **not** compared anywhere — the two languages seed independently. The tight grid tolerance is the point: a looser one would accommodate a difference in the mathematics rather than in the arithmetic (see [`reparameterization.md`](reparameterization.md) §3)
- `shapemmd.m` - Full pipeline wrapper with parameter grids; returns 12 values: `MMD, rslt, tThresh, SST1, SST2, X0, U_r, P0, L_r, wit1, wit2, pVal`. `pVal` has `MMD`'s size and holds each test's p-value, NaN where no test ran; under `params.version = 'custom'` `tThresh` is the critical value, so a caller that stores both can say how close each call was
- `check_pmmd_pval.m` - Octave-runnable: `pMMD` and `shapemmd` return p-values that agree with their decisions and critical values, on the `(1 + b)/(1 + B)` grid; `'gr'` and `'spd'` alone reproduce the two-test run's tests
- `witness_cell.m` - The `(r, n_re)` cell `shapemmd.m`'s `wit1`/`wit2` belong to: the last cell, in its loop order (`n_re` outer, `r` inner), whose `rslt` is not NaN. Twin of `evie.mmd.witness_cell`; gate `check_witness_cell_parity.m`
- `decision_land.m` - Compute ambiguity = 4*P(accept)*P(reject) and conditional probabilities across (r, n_re) grids; multi-test outputs are `(n_r × n_tests)` per column, matching Python `evie.mmd.decision_land` exactly
- `check_decision_land_parity.m` - Octave-runnable parity test: fixture outputs must equal Python-generated expected values exactly, including the single-test case
- Witness functions (`wit1`, `wit2`) propagate through the full pipeline for diagnostic use
- Supports bootstrap or MATLAB 2024b built-in MMD

**Img_Seg/** - Image segmentation
- `import_and_segment.m` - Unified import + segmentation pipeline (auto-detects format, handles subdirectories); optional 4th output caches the scale-independent binary masks for scale sweeps
- `grey_seg.m` - Multi-method dispatcher, five methods: `'morph'` (morphological top-hat), `'watershed'`, `'edge'` (Canny), `'adapt'` (adaptive threshold) and `'mask'` (the image is the mask). Python's other five are a named exception, below. Optional 4th output returns the extraction-ready mask (`.scale` only enters at the final `maskLevelSet` mask→boundary extraction)
- `label_boundaries.m` - Boundary mask of a label image, as scikit-image's `find_boundaries(mode='thick')`; with `keep_border` off it first clears every label that touches the frame, as `clear_border` does. `'watershed'` uses it
- `check_watershed_border.m` - Octave-runnable gate: `label_boundaries` against masks computed by scikit-image, `'watershed'` returning interior shapes with `keep_border` off, and the unknown-method refusal
- `boundaries_from_masks.m` - Replay the scale-dependent extraction tail from cached masks — bit-identical to re-segmenting at that scale (the mmdG2Image sweep fast path; Python twin `evie.img_seg.boundaries_from_masks`)
- `check_sweep_mask_parity.m` - Octave-compatible verification that the mask replay equals full re-segmentation bit-for-bit
- `critEnsemble.m` - Filter by arc-length/self-intersection
- Outputs boundary cell arrays for SRQD

**Plots/** - Visualization suite
- `plot_segimg.m` - Overlay boundaries on source images (uses `img_info` from `import_and_segment`)
- `plot_sst.m` - Color shapes by manifold distance
- `plot_PGA_modes.m` - Principal geodesic mode visualization
- `plot_decision.m` - 3-panel stacked figure: 1D MMD scatter, 2D contour map, ambiguity stems; these are the decision-landscape figures of the EBC-SST paper ([doi:10.1007/s10851-026-01337-2](https://doi.org/10.1007/s10851-026-01337-2)). Pure ambiguity computation lives in `MMD/decision_land.m`.
- `plot_study1.m` - 1D decision curves with conditional means
- `plot_study2.m` - 2D filled contour decision maps
- `plot_witness.m` - **4-panel** witness-colored shape overlays (rows = sign of witness; cols = ensemble) with a single shared vertical colorbar, global witness normalization to `[-1, 1]`, and an internal diverging blue-white-red colormap (tries `crameri('vik')` first; the CMAP arg is accepted for signature parity but ignored). Histogram figure uses `hist`+`bar` (Octave) or `histfit` (MATLAB) matching the pattern in `mmd_plot_suite.m`. Octave-compatible. `'Cell', [r n_re]` (and `'Scale'`) name the test cell in both titles; the SPD titles leave `r` out, since the SPD witness does not depend on it.
- `plot_scale_sweep.m` - Scale sweep summary with global ambiguity convention (pools all (r, n_re) at each scale; matches Python `plot_scale_sweep`)

**Hypersphere/** - S^n manifold operations (unit-sphere analog of Grassmannian/SPD)
- `Sn_intrinsicmean.m`, `Sn_PGA.m`, `Sn_log.m`, `Sn_exp.m`, `Sn_parallel_trans.m`

**octave_compat/** - Octave compatibility wrappers, loaded by `setup()` only
when running under Octave. See `matlab/octave_compat/QUICK_START.md`.

---

## Not yet in MATLAB

One option of the Python two-sample pipeline has no MATLAB equivalent yet. It
is not a declared exception like the ones below; it is simply not ported:

- **Per-subdirectory segmentation** (`seg_kw_per_label`). Python can segment
  each ensemble's subfolder with its own method and settings; `mmdG2Image.m`
  segments every subfolder with the same settings.

A result that uses it has no MATLAB counterpart to compare against. (`cut` in
two-sample runs was on this list until 2026-11-17: `sst_tPCA.m` now takes
`params.cut`, which `mmdG2Image.m` sets, gated by `check_tpca_cut.m`.)

---

## Python-only segmentation methods — named parity exception

Five of Python's ten segmentation methods have no MATLAB twin at release:
`chan_vese`, `felzenszwalb`, `slic`, `multi_otsu` and `musketeer`. This is a
**declared exception**, and deliberate in its details:

- **Three will be wrappers, not ports.** MATLAB's Image Processing Toolbox
  provides its own versions: `activecontour` (Chan-Vese) for `chan_vese`,
  `superpixels` for `slic`, and `multithresh` for `multi_otsu`. The MATLAB
  methods will call those, and reimplement nothing. Their results will differ
  from Python's **by design**: two different implementations of a method, each
  maintained by its own project, rather than a copy of scikit-image to keep in
  step. They are checked by a smoke test on MATLAB, not compared with Python.
  Octave's image package lacks these functions, so the wrappers run on MATLAB
  only.
- **`musketeer` will get full parity.** It combines the other methods' masks
  (by union or by vote), which is `evie`'s own logic rather than a library's,
  so it can be ported exactly. Where its sub-methods agree, it will agree too.
- **`felzenszwalb` stays Python-only.** The toolbox has no equivalent.

Until then, a MATLAB run asked for one of these five stops with an error
listing the methods it has.

---

## Python-only modules — named parity exception

`python/evie/tda/` is a **declared exception** to the MATLAB-parity
requirement, and this section is the authoritative statement of it. The
exception is recorded here, in a tracked file, rather than only in the
maintainers' internal notes — an exception visible only to the people who
already know about it is not documented at all.

### Why the exception, precisely

**Not** because there was never a MATLAB twin — there was, and saying otherwise
understates the provenance. `betti_count_surface` is a **port of
`Grains_TDA_sublevels.m`**; `FixedLevelPersistence.m` is a second, unported
MATLAB ancestor.

**Nor** on the `evie.ebsd` grounds. That exception is argued on removing a
*proprietary* dependency (MTEX) from the critical path. Nothing proprietary is
being escaped here: javaPlex is BSD-3 and GUDHI is MIT. (One GUDHI module evie
calls, `bottleneck_distance`, depends on CGAL and so is effectively GPL-3.0 for
a user, but GPL is not proprietary either; see the `[tda]` notes in
`python/pyproject.toml`.)

The exception rests on **abandonment and Octave semantics**:

- **javaPlex** — the only MATLAB-native persistent-homology library, and the one
  the original scripts used — has had **no commit since 2019-12-22 and no
  release since July 2018**.
- Its API is static-factory dot notation (`api.Plex4.createVietorisRipsStream`).
  Octave **cannot invoke static Java methods with Java-like syntax**; every such
  call needs `javaMethod(...)`, and `import` of a Java package is unreliable. So
  the MATLAB route cannot follow the project onto Octave-only machines.
- **GUDHI**, which six of the nine `evie.tda` entry points depend on, ships
  **C++ and Python interfaces only, by design** — no MATLAB or Octave binding
  has ever existed, official or community.
- The alternatives do not close the gap: the MATLAB File Exchange alpha-complex
  code requires the **Parallel Computing Toolbox** (reintroducing exactly the
  proprietary dependency the `ebsd` exception exists to remove); PH-STAT is
  actively developed but ships **no license**; `octave-pythonic` has an open
  build failure on Windows 11 / Octave 10.2 / Python 3.13.

So the honest statement is: **the twin exists, it is frozen in the `tda` archive
bundle, and it cannot follow us into Octave.** On Octave-only boxes Python is
the only TDA surface.

If an Octave cross-check is ever wanted, the only defensible route is a
`system()` shell-out to the `ripser` CLI (MIT, still maintained) writing
barcodes to CSV, gated against a Python fixture in the style of
`matlab/MMD/check_decision_land_parity.m`. That covers **Vietoris-Rips H₀/H₁
only** — roughly one of the nine functions below — so it is worth considering as
a spot-check on GUDHI's output, not as a parity claim.

The unported MATLAB ancestors are retained in the private repository for
reference and are not part of this distribution.

**evie.tda** — Topological Data Analysis
- `betti_count_surface(centroids, dProd)` — two-parameter Betti₁ count
  surface over a (sublevel-intensity, Rips-radius) grid.  Implements a
  two-parameter grain-topology sweep developed by Zach Grey and Jeanie
  Schreiber (unpublished); see `python/notebooks/07_tda_bifiltration.ipynb`.
  Accepts `dProd` directly from `SSTResult.dProd`.
  **Frozen MATLAB ancestor:** `Grains_TDA_sublevels.m` (archive bundle).
- `betti_surface_from_intervals(result, eps)` — regrid ε without re-running
  persistence.  Refuses an ε grid past `result.max_filtration`.
- `betti_integral_score(result, min_persistence, area)` — reduce a surface to
  one scalar per sample, `∬ β₁(ε, L) dε dL`, for ranking a collection.  Returns
  `BettiScore` (score, peak location, `converged`, `n_infinite`).  With
  `area` (e.g. the analyzed grain area, in ε-units²) it also reports
  `score_per_area`, for samples whose fields of view differ in size.
  **Comparable across samples only on a shared `eps` *and* `lvls` grid** — both
  default to per-sample quantities.  `scripts/rank_ebsd_betti.py` pins them.
  Partial MATLAB ancestor: `FixedLevelPersistence.m` computed a weighted β₁
  *curve* and never integrated it; the `1/C` normalization there is
  deliberately **not** reproduced, since it turns the score into a fraction and
  flattens the magnitude a ranking needs.
- `persistent_intervals(intervals, k=3, scale=1.4826)` — keep the bars whose
  lifetime reaches `median + k·scale·MAD` of the set's finite lifetimes (MAD
  = median absolute deviation, so the default is a robust 3σ rule).
  Right-infinite bars are always kept and take no part in the statistics.
- `filter_persistent(result, k, scale)` — that rule applied per sublevel, each
  on its own bars, with the surface recounted on the same grid.
- `rips_persistence(points, max_dim, backend)` — Vietoris-Rips persistence
  via `gudhi` (returns `SimplexTree`) or `ripser` (returns diagram dict).
- `cubical_persistence(scalar_field)` — cubical complex persistence on a
  2-D scalar field via `gudhi`.
- `wasserstein(diag1, diag2)` — W₁ Wasserstein distance via `persim`.
- `bottleneck(diag1, diag2)` — bottleneck distance via `gudhi`.
- `distance_matrix(diagrams, metric)` — pairwise distance matrix.
- `run_mapper(points)` — KeplerMapper Mapper graph via `kmapper`.
- `persistence_profile(scalar_field)` — merge-tree topological profile
  (1-D fields) via `gudhi` extended persistence.

Requires `pip install -e "python/[tda]"`.  All deps are lazy-imported —
`import evie.tda` is safe without the extra installed.
