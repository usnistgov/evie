# Verifying that this works

How to check the code does what the documentation says, and — just as
important — **what these checks do not cover**. A green run is evidence about
the thing that ran, and this page is explicit about where that boundary is.

---

## 1. The quick check

Three commands. Roughly three minutes on an ordinary laptop.

```bash
pip install -e "python/[test]"
python -m pytest python/tests -q          # ~1500 tests, ~2 min
python examples/python/run_all.py --fast  # 17 worked examples, ~30 s
```

Then the same in MATLAB or Octave:

```matlab
cd matlab
setup()                                   % path + Octave compatibility layer
check_reparam_convergence                 % no data needed
check_decision_land_parity                % no data needed
check_gmmd_parity                         % no data needed
check_srqd_traversal                      % no data needed
check_sst_pdist_parity                    % no data needed
check_pooled_sst_parity                   % no data needed
check_tpca_cut                            % no data needed
check_witness_cell_parity                 % no data needed
check_pmmd_pval                           % no data needed
check_watershed_border                    % no data needed
check_sweep_mask_parity                   % needs ./scripts/fetch_mpeg7.sh first
                                          %   (skips cleanly without it)
```

If all of that passes, the pipeline is intact in both languages and the two
agree where they are supposed to.

---

## 2. What the automated suite covers

`python/tests/` holds **79 files and about 1500 tests**, run on every push and
every pull request against Python 3.11 and 3.12. Some skip unless their
optional extra or fetched dataset is present. They are grouped by the stage
they exercise rather than by module:

| Area | Representative files | What is actually asserted |
|---|---|---|
| Curve geometry | `test_reparam.py`, `test_reparam_convergence.py`, `test_unique_lndmk.py` | Arc-length reparameterization converges at **O(h⁴)** — asserted as a **rate**, never a tolerance, so an order loss cannot be absorbed silently |
| SRQD / SST | `test_srqd_closure.py`, `test_srqd_failure_handling.py`, `test_sst_reference.py` | An ensemble is **one chart**; mixed closure is refused; a failed curve makes `srqd` **raise** rather than leave an invalid matrix in the output |
| Manifolds | `test_grassmannian_cut_locus.py`, `test_grassmannian_parallel_trans.py`, `test_spd.py` | Parallel transport is an isometry; the **π/4 convexity radius** is enforced on the full-rank distance |
| Segmentation | `test_seg.py`, `test_seg_keep_border.py` | Every method, the border-tagging path, and mask-replay equivalence |
| MMD / gated tree | `test_gmmd.py`, `test_mmd_executor_parity.py` | The three permutation executors must produce **identical** answers — a dependency that changes speed must never change a p-value |
| Engine, dashboard | `test_engine.py`, `test_gui_server.py`, `test_engine_cli_parity.py` | The CLI and dashboard drive one engine and get the same numbers |
| Packaging, export | `test_packaging.py`, `test_export_manifest.py`, `test_examples.py` | The wheel contains what it claims; the export ships only what it should; **every worked example still runs** |

Docstrings in these files carry the *reasons*, not just the assertions. Several
are worth reading on their own — `test_mmd_executor_parity.py` and
`test_srqd_closure.py` in particular explain a real defect and why the shape of
the fix matters.

---

## 3. The parity tests

MATLAB and Python are intended to be two implementations of one method. These
twelve scripts check that rather than assume it: most compare MATLAB with
Python reference values, and the others check an invariant here that a Python
test checks there. All are **Octave-runnable by
design** — the development machine has no MATLAB license, so a test that needed
one would never run.

| Test | What it proves | Data |
|---|---|---|
| `Planar_Curves/check_reparam_convergence.m` | The closure convention, and O(h⁴) accuracy | none |
| `Planar_Curves/check_srqd_traversal.m` | A curve, its reversal and its mirror image register to one point; which traversal each curve keeps, and by what margin, match Python; `chiral_reference` matches Python and has neither symmetry | none |
| `Planar_Curves/check_sst_pdist_parity.m` | The chart-free distances (`sst_pdist`, `dist_SPD`) and the SPD normal coordinates match Python, and the coordinate radius equals the geodesic distance | none |
| `Planar_Curves/check_pooled_sst_parity.m` | Several ensembles in one shared chart (`pooled_sst`) match Python: each shape's distance from the pooled mean, both radii, dProd, and the Gram matrices of both sets of coordinates | none |
| `Planar_Curves/check_tpca_cut.m` | Cut-locus removal across two ensembles (`sst_tPCA`, `params.cut`) removes the same shapes as Python, each from its own ensemble, and keeps every per-shape field in step | none |
| `MMD/check_gmmd_parity.m` | Bandwidths, the gate statistic, both marginals and both HSIC statistics match Python to 17 significant digits | none |
| `MMD/check_decision_land_parity.m` | `decision_land` reproduces Python exactly, including NaN cells | none |
| `MMD/check_witness_cell_parity.m` | `witness_cell` names the same test cell as Python on every grid, and the witness plots name that cell | none |
| `MMD/check_pmmd_pval.m` | `pMMD` and `shapemmd` return a p-value per test that agrees with the decision and the critical value they return. A check of MATLAB against itself, not against Python | none |
| `Img_Seg/check_watershed_border.m` | `'watershed'` keeps interior shapes with `keep_border` off, and its boundary masks equal scikit-image's | none |
| `Img_Seg/check_sweep_mask_parity.m` | Mask replay is **bit-identical** to re-segmenting | `data/MPEG7`, fetched by `scripts/fetch_mpeg7.sh`; the test skips if absent |
| `Img_Seg/check_curve_io_parity.m` | Curve files round-trip between the languages: same points, same closure flags, same partition | fixtures, see below |

**Verified on Octave 10.3**, and these are the actual numbers rather than a
claim that they pass:

```
check_reparam_convergence   order O(h^4), ratios = [18.4 16.6 16.3]; seam 0.000e+00
check_srqd_traversal        all comparisons agree, traversal kept per curve included
check_sst_pdist_parity      Gram vs Python max |diff| = 6.5e-16; radius vs dist_SPD 4.0e-15
check_pooled_sst_parity     every comparison within 1.1e-13 of Python (relative)
check_tpca_cut              3/3: two shapes removed, one from each ensemble
check_decision_land_parity  ambig / pr_reject / pr_accept all exact
check_gmmd_parity           every comparison |diff| <= 2.5e-16
check_witness_cell_parity   11 checks, all exact
check_pmmd_pval             reject exactly when pVal <= alpha, in every cell
check_watershed_border      7/7; 5 shapes with keep_border off
check_sweep_mask_parity     161/155/151 and 169/163/159 shapes, fast == slow
check_curve_io_parity       14 passed, 0 failed; Python return leg passes too
```

⚠ **p-values are not compared between the languages by default.** The two seed
independently, so equal p-values would be a coincidence and unequal ones prove
nothing. What is compared is every *deterministic* quantity and the categorical
decision. Python's `permutations='matlab'` option is the one exception: it
replays MATLAB's permutation draws for a seed, for work that must reproduce a
MATLAB run ([`docs/mmd-conventions.md`](../docs/mmd-conventions.md)).

`check_curve_io_parity.m` needs a fixture written by Python first — it is a
round trip, so both ends have to run:

```bash
python python/scripts/gen_curve_io_fixture.py          # 1. write fixtures
```
```matlab
cd matlab; setup(); check_curve_io_parity              % 2. read them, write back
```
```bash
python python/scripts/gen_curve_io_fixture.py --verify # 3. read the return leg
```

---

## 4. The worked examples as a check

`examples/` is documentation that executes, so it doubles as a smoke test of
the public API. `test_examples.py` runs the whole Python suite in CI and fails
the build if any example stops working — an example that no longer runs is a
documentation defect, and it should break the build rather than surprise a
reader.

```bash
python examples/python/run_all.py            # all 17, ~44 s
python examples/python/run_all.py --fast     # ~28 s, same code paths
```

```matlab
addpath(fullfile(pwd,'examples','matlab')); run_all   % all 17, ~141 s
```

Both languages carry all 17 steps, one for one. There is no example that exists
on only one side.

⚠ **On Octave, read the printed `EXAMPLES: n/m PASSED` line, not the exit
status** — see `examples/README.md` for why the exit code is unreliable after
segmentation on this platform.

---

## 5. What is NOT covered automatically

This is the part that matters most, and it is the reason this page exists
rather than a badge.

### 5.1 The MATLAB-only chebfun branches

Several code paths are gated on

```matlab
has_cheb = ~is_octave && exist('chebfun','file') ~= 0;
```

They are **invisible to every check above**, because the development machine
runs Octave. A green Octave run is not evidence that a release touching
`matlab/` is safe. The cautionary tale is real: a chebfun-wrapping regression in
`planar_reparam.m` went out in the internal releases v1.0.0 to v1.1.1, before
this public line began, for exactly this reason.

Before tagging a release that touches `matlab/`, on a machine with **MATLAB
R2019b+ and chebfun**:

```matlab
cd matlab
setup()            % clones chebfun into external/ on first call
which chebfun      % must return a path
```

| # | Run | Exercises | Expect |
|---|---|---|---|
| 1 | `G2Image` (defaults `n_re = 1000`, `r = 150`) | the `sst_rmse` chebfun branch (Lipschitz constants) and the `plot_PGA_modes` chebfun branch (curvature) | reconstruction figure with `r = X (λ_r ≈ Y)` legend entries; PGA modes with curvature-colored quivers; no `diff` errors |
| 2 | `EBC/mmdG2Image` | SRQD → PGA → pMMD → decision landscapes → witness | 3-panel decision figure; witness 2×2 grid with a shared colorbar; per-r and global ambiguity figures |
| 3 | `EBC/mmdG2tiff` on a small TIFF volume, or skip | the 3-D TIFF branch of `import_and_segment` | boundaries per frame; MMD across frames |

Report the result in the pull request, and say plainly when it has not been
done: *"Octave smoke test passed; MATLAB + chebfun validation pending."*

### 5.2 Regression triggers

Run these only when a change touches the named function.

| Touched | Also run | Why |
|---|---|---|
| `planar_reparam.m` | all of §5.1 | the historical regression hotspot |
| `cycl_procrustes.m` | `G2Image` with `'fast', false` | the brute-force path is rarely exercised; the FFT default can mask a bug in it |
| `knn_minimin.m` | anything using `'Strategy','centers'` | `delaunayn` / `convhulln` differ subtly between MATLAB and Octave |
| `affine_trans.m` weighted path | `SRQD(..., 'QuadWeights', w)` with non-uniform `w` | the weighted SVD must reproduce the unweighted result at `w = 1/n` |
| `Gr_PGA.m` cut locus | `G2Image` with `CUT = true` on data with shapes past π/4 | iterative pruning of the SST struct |
| the `d`-generalization | `d = 2` results must be **bit-identical** to before; then build a `d = 3` open-curve ensemble and check shapes `(n_re,3,N)`, `(3,3,N)`, `(3·n_re,r)`, `(6,N)`; confirm `'periodic'` on `d = 3` **errors** | ambient dimension is inferred from the curves, so `d = 2` must stay a no-op. Closed/periodic alignment is intrinsically planar |
| `keep_border` | `keep_border=false` must be bit-identical to before; with it on, a frame-touching object is kept as a **closed** contour and tagged (`touches_border=1`, `frame_frac>0`) | padding and offsets must align to the original image, and tags must stay aligned with boundary order |

### 5.3 The interactive tools

The terminal UI and the web dashboard are exercised by unit tests, but the
things a person actually experiences — a prompt reading badly, a plot menu
losing its selection, a color that fails on a projector — are not. There is no
substitute for driving them:

```bash
python -m evie --quick --dir data/sun                 # single dataset
python -m evie --quick_compare --dir data/sun_temporal # two ensembles
python -m evie.gui                                     # dashboard, 127.0.0.1
```

Worth confirming by hand after a change to either: the summary table matches the
decision tables; declining to save really writes nothing; a session replays; and
a decision landscape appears **only** when the grid has at least two values of
both `r` and `n_re`, since a 1×1 grid has nothing to aggregate.

### 5.4 Anything dependency-shaped

⚠ **A developer virtual environment lies about fresh installs**, because `pip`
never uninstalls what an earlier run left behind, so a package that is stale,
missing from the declared dependencies, or resolved differently on a clean
machine will still appear to work locally. Check anything dependency-shaped in
a throwaway environment:

```bash
uv venv /tmp/fresh
VIRTUAL_ENV=/tmp/fresh uv pip install -e "python/[gui,test]"
/tmp/fresh/bin/python -m pytest python/tests -q
```

Without uv, the standard library does the same, more slowly:
`python -m venv /tmp/fresh`, then `/tmp/fresh/bin/pip install -e
"python/[gui,test]"` (on Windows, `Scripts\` in place of `bin/`). To install
uv itself, follow <https://docs.astral.sh/uv/getting-started/installation/>
(one command, no admin rights), and use version 0.13.4 or newer.

---

## 6. Expected runtimes

Measured on an ordinary desktop; treat as orders of magnitude, not benchmarks.

| | |
|---|---|
| `pytest python/tests -q` | ~2 min |
| `run_all.py --fast` | ~28 s |
| `run_all.py` | ~44 s |
| `run_all` under Octave (all 17) | ~141 s |
| The ten data-free parity tests, Octave | ~20 s total |
| `check_sweep_mask_parity`, Octave, with `data/MPEG7` fetched | about a minute |
| `G2Image` under Octave, full defaults | several minutes |
| Octave against MATLAB, broadly | 2–3× slower |

---

## 7. If something fails

- **A parity test fails.** Take it seriously before assuming the test is wrong —
  it compares against literals generated from the other language, so a
  disagreement means one of the two moved.
- **An example fails but the tests pass.** The examples use the public API the
  way a reader would. That combination usually means a signature changed and the
  tests reach past it.
- **Everything passes but a number looks wrong.** Check which environment you
  are in (§5.4), and whether the claim depends on a MATLAB-only branch (§5.1).
