# Python Components Reference

Module-level reference for the Python code. Every pipeline module lives
under the `evie` package; new subpackages go in `python/evie/<name>/` and their
tests in `python/tests/`.

The **language-parity rule** governs what counts as dead code here: the Python
code is a deliberate mirror of the MATLAB code, not merely a backing
implementation, so a function with no in-package callers is not dead if its
MATLAB counterpart is part of the documented API. The agreed exceptions are
listed in [`modules.md`](modules.md). Full EVIE documentation lives in
[`../python/evie/README.md`](../python/evie/README.md).

## EVIE — module map

**EVIE** (Ensemble Visualization and Imaging Environment) is the primary Python
interface: a menu-driven CLI built on Rich that wraps the full G2Image and
mmdG2Image workflows with segmentation preview, parameter prompting, session
replay, decision landscapes, scale sweeps, and input validation.

Key EVIE modules:
- `app.py` — main menu loop
- `prompts.py` — Rich prompt helpers (seg params, MMD params, scale sweep params)
- `preview.py` — segmentation preview/retry loop
- `save.py` — result serialization to `.npz`
- `load.py` — reload and display saved `.npz` results (G2Image, MMD, scale sweep); offers per-scale decision landscape selection for sweep files
- `help/` — the help corpus: one page per parameter, routine and glossary term under `help/topics/`, read by the terminal UI's `[?]` menu, `--help-topic`, and the dashboard's `help` command
- `config.py` — `.evierc` TOML configuration (load/resolve defaults, profiles, directory bindings, `[mmd]` block, `[performance]` block via `apply_performance_overrides`).  The `[performance]` block currently carries `srqd_mp_threshold` (SRQD multiprocess auto-dispatch cutoff).  EVIE's startup applies overrides via `apply_performance_overrides` and prints a confirmation; standalone scripts pick them up via the lazy autoload in `evie.planar_curves.parallel._ensure_threshold_loaded` on the first SRQD call.  The bundled default (1000 curves) was measured on a 12-core workstation; set `srqd_mp_threshold` by hand to move it for another machine.
- `config_menu.py` — interactive config management (main menu `[c]`): list / view / delete profiles, save profile from last session, bind directories, create starter `~/.evierc`
- `session.py` — session history persistence (JSON, schema-validated)
- `validation.py` — centralized input validation (paths, params, images)
- `workflows/__init__.py` — shared helpers: `merge_preview_with_remainder`, `discover_and_validate_images`, default seg params
- `workflows/g2_image.py` — G2Image pipeline
- `workflows/mmd_g2_image.py` — mmdG2Image pipeline with decision landscapes and scale sweep

**Two front ends, one library.** `workflows/` holds the *interactive* drivers
(`run(console, ...)`, prompt-driven, session-recording), which run through
`evie.engine`. `cli/` holds the *reference scripts* (`main()`, argparse, run to
completion), which call the `evie.*` routines **directly**, in order, so the
pipeline can be read top to bottom and adapted into your own routine. That is
their purpose, and why they are not routed through the engine. The module
basenames match on purpose: the package path distinguishes the front end, and
the shared names keep the correspondence with `matlab/G2Image.m` and
`matlab/EBC/mmdG2Image.m` visible. Neither holds pipeline mathematics.

- `cli/g2_image.py` — G2Image as a script, installed as `evie-g2image`
- `cli/mmd_g2_image.py` — mmdG2Image as a script, installed as
  `evie-mmd-g2image`. Compares exactly two ensembles: with more than two
  subfolders it stops and asks for `--groups A B` rather than taking the first
  two

Both print the settings they actually used, including any decided for you,
and save them with their results.

## Pipeline modules (the `evie.*` namespace)

Python ports of the core MATLAB pipeline, used by EVIE's workflows. **All pipeline modules live under the `evie` package.** Do not add new top-level packages to `python/`: a flat layout collides with other distributions in the same namespace and packages badly into a wheel. New subpackages go in `python/evie/<name>/`, their tests in `python/tests/`.

| Module | Description |
|--------|-------------|
| `evie.img_seg` | Image I/O, segmentation (10 methods incl. musketeer fusion), boundary extraction, arc-length filtering |
| `evie.curve_io` | **Curve-ensemble input modality** — shapes supplied rather than computed. CSV (closure *inferred* from `‖first−last‖`), packed `.npz`/`.mat` (closure **required and stated**; the file is authoritative), and GIS `.shp`/`.geojson`/`.gpkg` via the `[gis]` extra (closure from the geometry *type* — a ring is closed by definition). ⚠ The packed format is **flat points + offsets, never an object array**: an object array requires `allow_pickle=True` to read, and unpickling executes arbitrary code, so opening a colleague's ensemble would be an RCE. `.npz`/`.mat` are **inspected, not claimed on extension**, because `evie.save` writes results as `.npz`. Offsets are **0-based on disk in both languages**. Named `curve_io`, not `curves`, because it is a *modality* (sibling of `img_seg` and `ebsd`, each owning its reader), not a sibling of `planar_curves` below. |
| `evie.planar_curves` | The pipeline **stage** every modality feeds into: SRQD decomposition, arc-length reparameterization (with custom nodes, full geometric output), shape reconstruction (`sst_approx`), chart-free pairwise distances between curves (`sst_pdist`: dGr, dSPD, weighted dProd), several ensembles in one shared chart (`pooled_sst`: one reference shape, one pair of Karcher means and PGA bases, one dProd normalization, so a distance means the same thing in every ensemble), affine standardization (weighted SVD), minimin distance, k-NN |
| `evie.grassmannian` | Gr(p,n) intrinsic mean, PGA, log/exp maps, cut-locus removal (p=2 planar, p=3 space curves) |
| `evie.spd` | SPD(p) intrinsic mean, PGA, log/exp maps (p=2 planar, p=3 space curves) |
| `evie.mmd` | Two-sample MMD testing (`shapemmd`, `pmmd`) with parameter grid search, witness functions (`witness_cell` names the grid cell `shapemmd`'s witness belongs to, twin of `witness_cell.m`; `cell_witness` recomputes `pmmd`'s witness at one cell, per-channel seeds included), and decision-landscape computation (`decision_land` — mirrors `matlab/MMD/decision_land.m`) |
| `evie.plots` | Matplotlib visualization: segmentation overlays (`plot_segimg`), shape coloring (`plot_sst`), decision landscapes (`plot_decision`, `plot_scale_sweep`), witness functions (`plot_witness_shapes` — 4-panel grid split by witness sign and ensemble with shared vertical colorbar and `[-1, 1]` global normalization; `plot_witness_hist` — overlaid histograms) |
| `evie.ensembles` | **Saved custom ensembles** — a hand-built dataset stored as `data/<name>.ensemble/manifest.json`: two or more labeled ensembles whose images may span several directories, plus the segmentation each was analyzed with. `resolve()` turns a manifest into `(path, label)` pairs, which is why `_discover_file_label_pairs` can treat a saved set exactly like a directory of subfolders. Records filenames beside indices and **refuses** when a source moved or changed, rather than silently comparing different images. |
| `evie.ebsd` | **EBSD modality** (optional extra `[ebsd]`) — indexed `.ctf`/`.ang` orientation maps → grain boundaries, removing MTEX/MATLAB from the critical path for grain shape analysis. `load_ebsd` → `OrientationMap` (plain NumPy; orix never escapes `io.py`), `reconstruct_grains` → `GrainMap` by symmetry-reduced misorientation-threshold connected components, `grain_boundaries` → closed curves via the existing `mask_level_set` tail — so a grain is just a **sample** and everything downstream (SRQD, PGA, MMD, dashboard) is unchanged. A grain around an inclusion traces two contours; `outer_only=True` keeps the one enclosing the largest area, one curve per grain. `orix` supplies only the crystal symmetry algebra and file parsing, and is **lazy-imported** (`from orix.quaternion import Rotation` costs ~1150 modules / ~1.1 s). **License: orix is GPL-3.0-or-later**; evie does not contain or ship it, and `python/pyproject.toml` records the licenses beside each extra. ⚠️ `misorientation_angles` exists to make one trap unreachable: in orix, `(~o1) * o2` on two `Orientation`s silently resets the symmetry to the trivial group, after which reduction is a no-op and angles run to 180° instead of the Laue maximum — wrong by ~3×, with no error. Crystal symmetry acts on the **right** (`g ~ g·S`); tests assert both the positive and negative case. **Performance:** reconstruction tests `below_threshold()`, not `misorientation_angles(...) <= t` — the reduced angle is a minimum over a group containing the identity, so `reduced ≤ raw`, and a raw angle already under threshold needs no symmetry search. Exact, 20.6× faster (95% of edges are grain interiors). `raw_misorientation_angles` is that bound and is **not** a physically meaningful misorientation on its own. Boundary extraction crops to each grain's bounding box + `ceil(3σ)+1` margin. Together 27.4 s → 5.4 s per scan with identical results. |
| `evie.engine.clustering` | Clustering method **registry** (`ClusterMethod`: key, label, callable, theory/use-when/caveat text). Ships `radial` (nested annuli on the radial coordinate the log map preserves exactly; note this radius is the rank-`r` model radius by design — `Gr_PGA(...).dist` is the separate full-manifold distance used for the cut-locus test), average/ward/complete/single linkage, and k-means. Every method must carry a `caveat` — a test enforces it — because these are Euclidean methods and the honest constraint is that conclusions stay **local** relative to the mean, not that they are invalid (the log map is a radial isometry, so `dGr`/`dSPD`/`‖gr_coords‖` are exact). |

## Dashboard & Engine — **on `main` since 2026-08-06**

Two packages, both shipping under the `evie` namespace.

The dashboard's settled purpose is an **HPC config writer and dashboard/HUD**:
dial in a run, export a validated `.evierc`, run it headless elsewhere.  There
is no embedded agent and no plan for one — see [`SECURITY.md`](../SECURITY.md),
"`evie` does not embed an AI agent".

| Module | Description |
|--------|-------------|
| `evie.engine` | Headless, event-driven pipeline engine — one engine, two frontends (the terminal UI in `evie.workflows`, and the dashboard). `RunSpec` (frozen, validated via `evie.validation`), typed events (`RunStarted`/`StageStarted`/`Progress`/`Log`/`StageCompleted`/`ViewReady`/`InputRequest`/`RunCompleted`/`RunFailed`/`Cancelled`), thread/process executor, sample-indexed `ResultStore`. `runner.py` mirrors the workflow math **byte-for-byte**, and `python/scripts/engine_parity_check.py` gates bit-for-bit parity. The `evie.cli` reference scripts do not use it (see above). |
| `evie.gui` | FastAPI + WebSocket dashboard over the engine. `server.py` (`create_app`, `RunManager`, 127.0.0.1 bind, per-session token, Host-header guard), `api.py` (REST over `ResultStore`: samples, images/PNG, boundaries, reconstruct, clusters, spectrum, rmse_curve, **karcher**, **mode_sweep**, **rmse_hist**, save/clear), `ws.py` (event stream + backlog replay + `respond`), `static/` (vanilla-JS frontend: `index.html`, `tokens.css`, `app.js` — no build step, no bundled fonts, no external loads). Launch: `python -m evie.gui [--port N] [--allow-external]`; optional deps via `pip install -e "python/[gui]"`. The launcher binds its port before printing an address or opening a browser, and refuses a busy port (naming an EVIE dashboard when one holds it). Static files are served `Cache-Control: no-cache`, and the page's asset URLs carry content hashes (`server.index_html()`), so a browser cannot reuse an `app.js` cached from an older install; the launcher banner names the evie it serves and where from; `/api/build` tells the page when the package on disk changed after launch, and the terminal then asks for a restart. |

`ResultStore` methods of note (all sample-indexed where per-shape):
`sample_table`, `images`/`image_png`/`boundaries`, `reconstruct(ids, r)`
(tier-A r-rerender, mirrors `sst_approx`), `clusters(k)`, `eig_spectrum`,
`rmse_curve`, `rmse_per_shape`, `karcher` (mean X₀ + `‖V‖_F` convergence
trace), `mode_sweep(mode, steps)` (geodesic deformation over the observed
`T[k,:]` envelope).

## Exploratory / Research (not in wheel)

| Path | Description |
|---|---|
| `python/EBC/timings_mmdG2Image.py`, `calibrate_srqd_crossover.py` | Benchmarking and per-machine calibration. Maintainer tooling: not in the wheel and not exported. `timings_mmdG2Image.py` defaults to fully-optimized execution (multiprocess SRQD + Numba-parallel pMMD); pass `--sequential` to force both SRQD and the pMMD bootstrap onto a single thread for clean O(N) / O(N²) scaling-law plots. |
| `python/SO3/` | Special orthogonal group explorations with quaternion representations. Notebooks; not in wheel. |
| `python/notebooks/` | Pipeline tutorial notebooks. Not in wheel. |
| `evie.utils` | `setup_paths()` — the Python equivalent of MATLAB `setup()`'s DATA_PATH resolution. ⚠ The default is `Path(__file__).resolve().parent.parent.parent / "data"`: **three** `.parent` hops, climbing `evie/` → `python/` → repo root. `evie.validation` also *rejects* paths outside that root, so the hop count is load-bearing — do not flatten the tree or move this module without recounting. |
| `python/evie/tda/` | TDA modality — Vietoris-Rips and cubical persistence, diagram distances (W₁/bottleneck), Mapper, merge-tree profile, and the two-parameter β₁ bifiltration with its `betti_integral_score` ranking reduction (raw, and per unit area) and a robust persistent-bar filter (`persistent_intervals` / `filter_persistent`: lifetime ≥ median + 3·1.4826·MAD per sublevel). Optional `[tda]` extra (`gudhi`, `ripser`, `persim`, `kmapper`, `networkx`), all lazy-imported so core imports clean without them. **License:** the diagram distances reach GPL-3.0 code. `bottleneck` uses GUDHI's CGAL-based `bottleneck_distance`, which GUDHI describes as effectively GPL-3.0. `wasserstein` imports persim, which loads `hopcroftkarp` (GPL-3.0). The rest of what evie uses from GUDHI is MIT. **A declared MATLAB-parity exception** — the reasoning is in [`modules.md`](modules.md#python-only-modules--named-parity-exception). |
| `python/scripts/rank_ebsd_betti.py` | Walks a directory of `.ctf`/`.ang` scans and ranks them by integral Betti score. Two stages: cached per-scan geometry, then scoring on one **shared** (ε, sublevel) grid — scores computed on per-scan default grids are not comparable. Flags any scan whose surface never turned over. |
