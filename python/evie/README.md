# EVIE — Ensemble Visualization and Imaging Environment

EVIE is an interactive terminal interface for the TDA-SST shape analysis
pipeline. It wraps the Python port of the MATLAB G2Image and mmdG2Image
workflows in a guided, menu-driven CLI built on [Rich](https://github.com/Textualize/rich).

> **Note.** The terminal interface (`python -m evie`) and the web dashboard
> (`python -m evie.gui`) are supplemental tools. They were created as wrappers
> around the evie library using agentic AI models. Verify their results
> independently, for example by calling the library functions directly or with
> the MATLAB implementation. Both print this notice when they start.

This software is publicly available according to the NIST statements of
copyright, fair use and licensing; see
https://www.nist.gov/director/copyright-fair-use-and-licensing-statements-srd-data-and-software

## Quick Start

```bash
cd python

# Create and activate a virtual environment
python -m venv .venv
source .venv/Scripts/activate   # Windows / Git Bash / MSYS2
# source .venv/bin/activate     # Linux / macOS

# Install dependencies + EVIE in editable mode.  pyproject.toml is the single
# source of dependency truth -- there is no requirements.txt.
pip install -e .

# Optional extras: gui, ebsd, tda, gis, notebooks, test.  ALWAYS quote the
# brackets -- unquoted .[gui] is a glob in zsh (macOS default) and fails
# before pip runs.  Commands on this page assume you are in python/;
# from the repo root the equivalent is  pip install -e "python/[gui]".
# Canonical table: ../../README.md
# Licenses: [ebsd] (orix) and part of [tda] install GPL-3.0 code; pyproject.toml
# records each extra's licenses beside it.
pip install -e ".[gui]"

# Launch (interactive)
evie
evie --quick --dir data/sun
# alternative launch
python -m evie

# Quick-start — skip the parameter prompts, use defaults for G2Image
python -m evie --quick              # prompts only for dataset
python -m evie --quick --dir data/sun

# Quick-compare — skip the parameter prompts, use defaults for mmdG2Image
# Directory must contain 2+ subfolders (each subfolder = one ensemble)
python -m evie --quick_compare --dir data/sun_temporal
# (data/MPEG7 is fetched, not shipped: ./scripts/fetch_mpeg7.sh)
python -m evie --quick_compare --dir data/MPEG7   # smoke test: apples vs bats

# Headless — a complete saved configuration, no prompts, no graphics
python -m evie --headless --config run.evierc --dir data/sun_temporal

# Allow image directories outside the default data/ root
python -m evie --allow-external-paths
python -m evie --quick --dir /mnt/scans/sample1 --allow-external-paths
```

Quick-start runs the G2Image workflow with default parameters (morph
segmentation, scale=2, min_arc=5, r=40, n_re=500, no cut-locus removal).
Battery datasets get automatic sub-region cropping.

Quick-compare runs the mmdG2Image workflow with default parameters (morph
segmentation, scale=2, min_arc=5, r=[10, 50, 100], n_re=[250, 500, 750], alpha=0.05,
200 permutations). The `--dir` directory must contain at least two
subfolders — each subfolder becomes one ensemble for the two-sample test.

Both quick modes skip only the *parameter* prompts. They still offer the plot
menu and ask before saving, so they are for a person at a terminal. For a job
nobody is watching, use `--headless`.

By default, image directories must reside under `data/` to prevent path
traversal. Use `--allow-external-paths` to load images from any location.
The same rule covers every source directory a saved ensemble set names, and
the flag lifts it for those too, so use it with sets you built yourself. A
script calling the library with such a set opts in the same way:
`with evie.validation.allowing_external_sources(): ...` around the call.

## Headless runs

`--headless` runs one complete configuration and exits: no prompts, no
windows, results to an `.npz`, and everything the run reports to a log file.
It is meant for a cluster queue or anything else left unattended.

```bash
python -m evie --headless --config run.evierc --dir /scratch/data/sun_temporal \
    --allow-external-paths
```

The configuration is an `.evierc` with a `[run]` table. The simplest way to
get one is the dashboard: dial the run in, then **save config for headless
run**. The file records every setting, including the ones a profile cannot
hold (which two ensembles to compare, a scale sweep, the seed,
per-subdirectory segmentation), but not where the data lives. You supply that
with `--dir`, so the same file works on every machine.

```toml
[run]
workflow = "mmdg2image"      # or "g2image"
profile  = "sun_temporal"    # the [profile.*] holding the segmentation
seed     = 0                 # optional; also group_a/group_b, scales,
                             # output, log, img_dir

[mmd]                        # mmdg2image; g2image puts r, n_re, cut in the profile
r_vals = [10, 50, 100]
nre_vals = [250, 500, 750]
alpha = 0.05
shuff = 200
test = "both"

[profile.sun_temporal]
seg_type = "morph"
scale = 2.0
min_arc = 5.0
```

**It is strict.** A setting the run needs and the file does not state is an
error that lists every missing key, never a quietly substituted default. An
unknown key in `[run]` is refused too, so a typo cannot silently change the
comparison. Optional segmentation details (`tol_int`, method parameters) may be
left out, and the log names each built-in value it used.

**Outputs.** Results go to `--output`, else `[run] output`, else
`results/evie_<workflow>_<dataset>_<timestamp>.npz`. The log sits beside them
with a `.log` suffix unless `--log` or `[run] log` says otherwise. The log
records the complete run specification, every stage, the pipeline's own
printed reports, and the saved path, so the log alone is enough to reproduce
the run.

**A config names files; it does not choose folders.** `[run] output` and
`[run] log` must be plain file names, and they land in the results directory.
Configs are made to be passed around, so one you were given must not be able
to write anywhere you can. To write elsewhere, pass `--output` / `--log` on
the command line.

**Exit status:** `0` results saved · `1` the run failed or stopped (for example,
three ensembles and no choice between them; the log says why) · `2` the
configuration is incomplete or invalid · `3` the run asked a question, which a
headless run cannot answer. Nothing is saved on any non-zero status.

Headless runs go through the same engine as the terminal UI and the dashboard,
so the numbers are theirs. The `evie-g2image` / `evie-mmd-g2image` scripts are
something else: readable reference recipes that call the library directly, for
writing your own routines.

## EBSD orientation maps (optional extra)

Indexed `.ctf` / `.ang` maps become grain-boundary curves in Python — no MTEX,
no MATLAB. Because the curves come out in the same `bnd` form as image
boundaries, **a grain is simply a sample**: SRQD, PGA, MMD, clustering and the
dashboard all work unchanged.

```bash
pip install -e ".[ebsd]"       # adds orix (optional extra)
```

```python
from evie.ebsd import load_ebsd, reconstruct_grains, grain_boundaries

omap   = load_ebsd('data/ebsd/scan.ctf')
grains = reconstruct_grains(omap)
curves = grain_boundaries(grains)
```

`import_and_segment` also dispatches on extension, so a directory of `.ctf`/`.ang`
files runs through the ordinary workflow with no EBSD-specific call.

**Parameters.** EBSD has its own block, because the grayscale segmentation
methods are meaningless on a map of crystal orientations:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `misorientation_threshold` | `10.0` | Degrees. Neighboring points join one grain below this symmetry-reduced misorientation angle |
| `min_pixels` | `10` | Grains smaller than this are discarded |
| `ci_floor` | `None` | Quality floor. Direction is format-aware: `.ang` CI is a confidence (high is good), `.ctf` MAD is an error (low is good) |
| `phase` | `None` | Restrict to a single phase id |
| `two_pass` | `False` | Re-run once after dropping sub-threshold grains |
| `drop_irregular` | `True` | Discard stringy grains where `size < perimeter / 2` |

`scale`, `min_arc`, `tol_int`, `sub_reg` and `keep_border` are **shared** with the
grayscale path and behave identically. The grayscale-only fields (`seg_type`,
`morph_radius`, `slic_*`, `canny_sigma`, …) are **refused with an error** on EBSD
input rather than silently ignored — a discarded setting is a silent wrong answer.
Mixing orientation maps and ordinary images in one dataset is likewise refused.

**Speed.** A 715×811 scan reconstructs and traces in ~5 s; the two-map ice
dataset runs end to end in the dashboard in ~18 s. Two things get it there, both
exact rather than approximations: grain reconstruction skips the symmetry search
for the ~95% of edges whose *raw* angle already clears the threshold (valid
because the reduced angle can never exceed the raw one), and boundary extraction
smooths each grain's bounding box rather than the whole map. Together these
took a 715x811 scan from 27.4 s to 5.4 s with bit-identical results.

**Two caveats worth reading before trusting a number.**

- **Hexagonal *grids*** (common in EDAX `.ang`) are reconstructed on their true
  6-neighbor topology, so no misorientation is ever computed across a resampled
  point. Only the final integer label map is rasterized for contour tracing, under
  an explicit `HexGridWarning`; boundary geometry is then accurate to about half a
  scan step. Note this is the *scan grid*, a separate question from hexagonal
  *crystal symmetry*, which is exact.
- **Absolute orientations are convention-dependent.** orix and MTEX do not
  necessarily agree on the spatial/Euler reference frame. Grain reconstruction is
  unaffected — it uses only misorientation *angles* between neighboring points in
  a shared frame, which are invariant to a global frame change — but do not treat
  an absolute orientation from `OrientationMap` as frame-resolved until that is
  confirmed against a reference file.

## Web dashboard

A single-window browser dashboard over the same pipeline. It runs a local
FastAPI + WebSocket server (localhost-only, per-session token) and a
vanilla-JS frontend; the CLI above keeps working unchanged (both drive the
shared `evie.engine`).

Its purpose is to be an **HPC config writer and a live dashboard**: dial a run
in the browser, export a validated `.evierc`, then run it on a cluster with
`python -m evie --headless` (see [Headless runs](#headless-runs)). **It does not embed an AI agent** and there is no plan to — see
[`SECURITY.md`](../../SECURITY.md), "`evie` does not embed an AI agent".

```bash
pip install -e ".[gui]"        # fastapi + uvicorn + websockets (optional extra)
python -m evie.gui             # serve on 127.0.0.1:8765, open a browser
python -m evie.gui --no-browser --port 8800   # serve only (scripted/screenshots)
# --allow-external widens the *filesystem* scope only (segment image dirs
# outside data/); it does NOT change the bind — the server is always
# 127.0.0.1-only, with no flag to expose it on a network.
```

**One dashboard per port; restart it after updating.** The launcher takes its
port before it prints an address or opens a browser. If the port is in use it
starts nothing and says what holds it: usually an EVIE dashboard that is still
running. A running dashboard keeps the code it started with, so **after a
`git pull` or a reinstall, quit it with ⏻ and launch again**. Reloading the
page is not enough; if you do, the terminal says the server is out of date.

**The terminal** at the bottom of the dashboard does two things.

- **It narrates each run as the routines being called**, with the settings
  that matter and what each produced. For example:

  ```
  import_and_segment(img_dir=MPEG7, seg_type=morph, scale=2, min_arc=5) → images=40 · shapes=182
  srqd(n_re=120, stype=periodic) → curves=182
  pmmd(r=4, n_re=80, test=gr) → MMD=0.3154 · p=0.01961 · decision=reject
  ```

  Every two-sample grid cell gets its own line, including the ones left
  untested and why. Headless runs write the same lines to their log.
- **`help` opens the documentation.** `help` alone lists the sections;
  `help <topic>` opens a page, such as a routine name from the narration,
  which is a link. Also: `help search <words>`; and every setting's name in
  the run form is a link too (it glows under the pointer): click it to open
  that setting's page. See [Help](#workflows) for the terminal-UI equivalents.

**Headless smoke suite.** The dashboard's interactive states (pins, cluster
fills, witness columns, decision landscapes, …) are verified by a headless-Chrome
screenshot harness that is **deliberately not shipped with the repo**: driving
headless Chrome with a custom `--user-data-dir` is also how browser-profile
credential theft looks, so the script trips enterprise EDR and does not belong in
every clone. Maintainers keep it locally. The pytest suite (`python/tests/`)
covers the server, engine, and store surfaces that the harness exercises
visually.

**Security & remote access.** The server binds `127.0.0.1` only and requires a
per-session token on every `/api`+`/ws` call. To view a dashboard running on a
remote host, use an SSH tunnel (`ssh -L 8765:127.0.0.1:8765 you@host`) rather
than binding externally. Layered controls, the risk/reward rationale, and the
dependency audit history: [`SECURITY.md`](../../SECURITY.md).

g2image drives a fully interactive layout today (image / SST / fills / pinned
shape cards, distance scatter, normal coordinates, PGA spectrum, RMSE-vs-r,
clusters, Karcher mean + convergence, PGA mode sweep, per-shape RMSE); mmd
runs populate the unified per-sample view plus witness/decision tiles.

## Workflows

### 1 — Analyze Shapes (G2Image)

End-to-end shape analysis on a directory of images:

1. **Import & Segment** — load images, extract boundaries via `grey_seg`
2. **Preview** — segment 3 representative images, render overlay PNGs, accept or
   retry with different parameters
3. **SRQD** — reparameterize boundaries to a fixed landmark count
4. **Grassmannian PGA** — principal geodesic analysis on Gr(2, n), with optional
   cut-locus removal
5. **SPD PGA** — PGA on the symmetric positive-definite scaling manifold
6. **Reconstruction** — approximate shapes from the reduced basis, compute RMSE
7. **Clustering** — agglomerative clustering on product-manifold distances
8. **Visualization** — eigenvalue spectrum, distance distributions, PGA scatter,
   shape overlays colored by distance, reconstruction error convergence

### 2 — Compare Ensembles (mmdG2Image)

Two-sample hypothesis testing via Maximum Mean Discrepancy:

1. **Import & Segment** — images must live in 2+ subfolders (each subfolder = one
   ensemble)
2. **Preview** — same preview/retry loop as above
3. **MMD grid search** — runs `shapemmd` across a grid of `(r, n_re)` values.
   Both the `r` and `n_re` prompts accept either comma-separated values
   (`50,100,150`) or `start:step:stop` range notation (`50:50:200`), the same
   convention used by the scale sweep — handy for building the >= 2-value grids
   a decision landscape needs.
4. **Decision matrix** — tabulates Reject / Fail-to-reject for each grid cell
5. **Decision landscape** — when the parameter grid has >= 2 r-values and >= 2
   n_re values, generates 3-panel decision landscape figures (1D MMD scatter, 2D
   contour map, ambiguity stems)
6. **Scale sweep** (optional) — offered after plots; re-segments at each Gaussian
   smoothing scale, collects results into 4D arrays, generates scale sweep
   heatmaps; followed by an interactive per-scale decision landscape selector
7. **Witness function visualization** — 2x2 panel grid splitting each ensemble's
   shapes by the sign of the witness function (rows: `w > 0` / `w < 0`; columns:
   ensembles). Witness values are normalized globally to `[-1, 1]` so a single
   shared vertical colorbar (diverging `RdBu_r`) is symmetric around zero.
   Companion figure: overlaid distribution histograms.
8. **Visualization** — distance scatters, product-distance histograms, shape
   overlays per ensemble

### Additional Features

- **Decision landscapes** — 3-panel parameter sensitivity visualizations for MMD
  hypothesis tests (requires 2+ r and n_re values)
- **Scale sweep** — optional smoothing parameter study across multiple Gaussian
  scales with Rich progress bars
- **Load & inspect results** — reload saved `.npz` files (including scale sweep
  `.npz` from CLI or EVIE), display summary tables, regenerate plots; scale sweep
  files offer interactive per-scale decision landscape selection
- **Help** — one set of pages (glossary, every setting, every pipeline routine
  with its MATLAB twin), read from the TUI's `[?]` menu, from
  `python -m evie --help-topic <topic>`, and by typing `help` in the dashboard
  terminal. Defaults and valid ranges are read from the code, so the pages
  cannot drift from what runs
- **Config file** — save/load default parameters via `.evierc` TOML configuration

## Segmentation Preview

After entering segmentation parameters, EVIE picks 3 evenly-spaced images from
the directory, segments them, and displays an overlay figure. The preview
figure includes a **parameter annotation bar** at the bottom showing the active
settings (method, scale, min_arc, plus any method-specific parameters and crop
region), so you can see exactly what produced the displayed result. The console
prints boundary counts so you can inspect the results before committing to the
full batch. If the segmentation looks wrong, answer **No** to re-enter
parameters and preview again. On **Yes**, the pipeline proceeds.

Preview results are **reused downstream** — accepted boundaries are carried
forward so the workflow only segments the remaining files. When the dataset is
small enough that all files were previewed, segmentation is not repeated at all.
File discovery order is guaranteed identical between preview and full import via
the shared `_discover_file_label_pairs` helper.

## Per-image method fallback

`multi_otsu` requires more unique intensity levels than the requested class
count, so a binary image (≤ 2 unique levels) would otherwise abort the batch
with a scikit-image `ValueError`. EVIE catches this case **per image** in
`import_and_segment` (and in the preview path) and silently swaps the
`seg_type` to `mask` for that image only — common parameters (`scale`,
`min_arc`, `tol_int`, `sub_reg`, …) are preserved through the swap. The
actually-applied method is recorded on each `ImageInfo.method_used` and
surfaces as a `(fallback)` row in the *Segmentation summary* table.

A defensive guard inside `_segment` covers the nested case where `multi_otsu`
sneaks in as a sub-method of `musketeer` and the top-level fallback can't see
it.

## Per-subdirectory segmentation methods (mmd workflow)

When the image directory has 2+ subfolders, the mmdG2Image workflow asks
*"Different segmentation per subdirectory?"* (default: **N**, preserves the
single-method UX). Answering **Y** prompts for `prompt_seg_params` +
`preview_seg_loop` once per subdirectory, lets you pick the right method for
each ensemble (e.g. `mask` for binary masks, `musketeer` for grayscale
images), and stores them as `seg_kw_per_label: {label: seg_kw}`.

Scale sweeps remain over the **common (method-agnostic)** parameters: at each
scale, the swept value is applied to every per-subdir params dict via
`replace(scale=s)` while `seg_type` and method-specific fields stay put.

## Segmentation summary table

After segmentation completes (in both G2Image and mmdG2Image workflows), EVIE
prints a Rich table grouped by `(method, subdirectory)` with image counts and
total shape counts. Per-image fallbacks (item above) appear as a separate row
tagged `(fallback)`. Always-on, even for single-method single-subdir runs —
the table shape is consistent across runs.

## Loading saved results

The `[l] Load saved results` menu item reads any saved `.npz` and renders
two tables for mmd workflow files (and the analogous pair for g2 files):

1. **MMD Summary (loaded)** — high-level decision counts and ensemble sizes.
2. **Segmentation Parameters** — one row per (sub)directory with method,
   scale, min arc, sub-region, and method-specific parameters
   (`morph_radius`, `multi_otsu_classes`, `musketeer_methods`, …).
   Per-subdir runs render one row per subdir; single-method runs use a
   single row labeled `(all)`.

When you accept the *"View segmented image overlays?"* prompt, EVIE shows an
**Available images** Rich table listing every source image with its
subdirectory, the method that will be reapplied (per-subdir-aware), and the
previous shape count (when present in the save). Indices selected at the
prompt are passed straight through to `import_and_segment(indices=…)` so
only the requested files are re-segmented; per-subdir saves dispatch each
selected index to its own subdirectory's params.

## Project Layout

The `evie` package houses both the interactive TUI/CLI layer and the pipeline modules that mirror the MATLAB primitives.  See the [project root README](../../README.md) "Branches" section for the language-parity policy.

```
python/evie/
    __init__.py       # version, editable-install + venv guard
    __main__.py       # python -m evie entry point (--quick, --dir, --allow-external-paths)
    app.py            # main menu loop; applies .evierc [performance] overrides on startup
    banner.py         # ASCII art banner
    terminal.py       # the AI notice; commands escape what their output cannot encode
    preview.py        # segmentation preview / retry loop
    prompts.py        # reusable Rich prompt helpers
    save.py           # build result dicts, prompt to save .npz
    session.py        # session history persistence (JSON, schema-validated)
    theme.py          # EVIE_THEME (Rich Theme), make_console()
    validation.py     # centralized input validation (paths, params, images)
    load.py           # discover + dispatch saved .npz results
    load_display.py   # display routines for G2Image / MMD / scale-sweep .npz files
    help/             # help corpus: topics/*/*.md pages, loader, Rich reader
    config.py         # .evierc TOML config (defaults, profiles, mmd, performance)
    config_menu.py    # interactive config-management submenu (main menu [c])
    utils.py          # setup_paths() + small package-wide helpers
    schemas/
        session_schema.json  # JSON Schema for session records
    workflows/            # interactive drivers, prompt-driven (run(console, ...))
        __init__.py       # shared helpers (merge_preview_with_remainder, default params)
        g2_image.py       # G2Image pipeline driver
        mmd_g2_image.py   # mmdG2Image pipeline driver
    cli/                  # batch drivers, argparse (main()); same names on purpose
        g2_image.py       # installed as `evie-g2image`
        mmd_g2_image.py   # installed as `evie-mmd-g2image`
    # Pipeline subpackages (MATLAB-parity primitives; see project README "Architecture"):
    img_seg/           # Image I/O + segmentation (10 methods incl. musketeer fusion)
    planar_curves/     # SRQD, arc-length reparam, Procrustes, dedup, sst_approx
    grassmannian/      # Gr(p,n) intrinsic mean, PGA, log/exp maps, cut-locus removal
    spd/               # SPD(p) intrinsic mean, PGA, log/exp maps, spd_vec/unvec
    mmd/               # Two-sample MMD testing + decision_land
    plots/             # Matplotlib visualization (segmentation, SST, decision, witness)
```

> **Embedding dimension.** EVIE's interactive image workflows always produce
> planar (2D) boundaries, so they run on `Gr(2, n)` × `SPD(2)`. The underlying
> pipeline primitives (`srqd`, `Gr_PGA`, `SPD_PGA`, `sst_approx`,
> `arc_length_reparam`) are, however, generic in the ambient dimension `d` and
> also handle space curves (`d=3`, e.g. surface geodesics), on `Gr(3, n)` ×
> `SPD(3)`. Space curves need an open spline type (`natural` or `clamped`):
> the closed, periodic alignment is planar. `python/tests/test_embedding_dim_d.py`
> runs the pipeline on 3-D helices and is the place to see a worked call.

## Configuration

All parameters are prompted interactively via a two-step flow:

1. **Method selection** — a Rich table shows all 10 segmentation methods with
   short descriptions; select by number (1-10) or name.
2. **Parameter edit loop** — a numbered list shows all current values: method-specific
   parameters first, then common parameters (smoothing, min_arc, crop). Enter
   comma-separated numbers to adjust individual values, or press Enter to accept.
   Crop sub-regions use bracket notation (e.g. `[0 1024]` or `0 1024` or `0,1024`).

Default parameters can be saved to a `.evierc` TOML file via the config menu
(main menu `[c]`). EVIE loads `.evierc` from the current directory or home
directory on startup, and surfaces every `.evierc` value as the pre-filled
default at each prompt:

- `[defaults]` feeds `prompt_seg_params` and `prompt_pipeline_params`
- `[mmd]` feeds `prompt_mmd_params`
- `[profile.<name>]` overrides `[defaults]` when `[directories]` binds the
  working directory to that profile (longest-suffix match)
- `[performance]` overrides runtime tuning constants (currently
  `srqd_mp_threshold` — the SRQD multiprocess auto-dispatch cutoff). EVIE
  applies these on startup and prints a confirmation; standalone scripts
  pick them up via the lazy autoload in `evie.planar_curves.parallel`. The
  bundled default is 1000 curves, measured on a 12-core workstation; below
  it, starting worker processes costs more than it saves. If your machine
  differs, time a run at a few ensemble sizes with `n_jobs=1` and `n_jobs=-1`
  and set `srqd_mp_threshold` to the size where they cross.

Use the config menu to list, view, and delete profiles; save a profile from the
most recent session; bind directories to profiles; or create a starter
`~/.evierc` seeded with the built-in defaults.

### CLI Flags

| Flag | Description |
|------|-------------|
| `--quick` | Skip prompts, run G2Image with defaults |
| `--quick_compare` | Skip prompts, run mmdG2Image with defaults (r=[10,50,100], n_re=[250,500,750]) |
| `--dir <path>` | Specify image directory (with `--quick` or `--quick_compare`) |
| `--allow-external-paths` | Allow directories outside `data/` |
| `--load <path>` | Load and display a previously saved `.npz` results file |
| `--config <path>` | Load a specific `.evierc` file (overrides discovery) |
| `--save-profile <name>` | After the next run completes, save its seg + pipeline (+ MMD) parameters as a profile in `.evierc` |
| `--headless` | Run the complete configuration in `--config` unattended (see [Headless runs](#headless-runs)); with `--output`, `--log` |
| `--help-glossary` | Print the glossary, parameters and routines, and exit |
| `--help-topic <topic>` | Print one help page and exit (add `--full` for a routine's complete docstring) |

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `EVIE_MAX_FILE_BYTES` | `20971520` (20 MiB) | Max image file size before rejection |
| `EVIE_MAX_PIXELS` | `100000000` (100 MP) | Max pixel count of one image or page (width x height, from the header) before rejection |
| `EVIE_MAX_VOLUME_PIXELS` | `2000000000` | Max pixel count of a multi-page TIFF, all pages together |
| `EVIE_MAX_EBSD_BYTES` | `536870912` (512 MiB) | Max EBSD orientation-map file size |
| `EVIE_MAX_CURVE_BYTES` | `536870912` (512 MiB) | Max curve-file size (`.csv`, `.npz`, `.mat`, GIS) |
| `EVIE_MAX_CURVE_DECODED_BYTES` | `4294967296` (4 GiB) | Max size the arrays in a `.npz` or `.mat` curve file declare, read from their headers before loading |

Every input file is checked against these where it is read, before it is decoded,
not a sample of a dataset. A small compressed file can declare enormous
dimensions; the declared size is what is checked.

### Interactive Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `seg_type` | `morph` | Segmentation method (see table below) |
| `scale` | `5.0` | Gaussian smoothing sigma |
| `min_arc` | `20.0` | Minimum boundary arc-length |
| `sub_reg` | none | Optional crop region `((y1,y2),(x1,x2))` — auto-set for battery data |
| `r` | `40` | Reduced PGA dimension |
| `n_re` | `500` | Reparameterized landmark count |
| `cut` | `False` | Enable cut-locus removal on Grassmannian |

### Segmentation Methods

| Method | Description |
|--------|-------------|
| `morph` | Morphological top-hat + erosion + Otsu thresholding (default). Best for images with bright features on a dark background. |
| `watershed` | Watershed transform on the complement image. Splits touching objects along intensity ridges. |
| `adapt` | Adaptive (local) thresholding on the complement image. Handles uneven illumination. |
| `edge` | Canny edge detection. Finds sharp intensity gradients. |
| `mask` | Direct binary mask pass-through. Input must be a two-level image. |
| `chan_vese` | Chan-Vese region-based active contour. Evolves a level-set to separate foreground/background without needing strong edges. |
| `felzenszwalb` | Felzenszwalb graph-based segmentation. Merges neighboring pixels by intensity similarity; good for natural images. |
| `slic` | SLIC superpixels + RAG merge. Over-segments into superpixels, then merges neighbors with similar mean intensity via a Region Adjacency Graph. |
| `multi_otsu` | Multi-class Otsu thresholding. Separates the image into N intensity classes and keeps the brightest. |
| `musketeer` | Multi-method fusion ("all for one"). Runs 2+ user-selected methods and fuses results via **union** (collect all boundaries) or **vote** (majority consensus). Duplicate methods are allowed (e.g. three `morph` instances with different radii). |

### Per-Method Parameters

Parameters common to **all** methods:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `scale` | `5.0` | Gaussian smoothing sigma applied before segmentation (0 = no smoothing) |
| `min_arc` | `20.0` | Minimum boundary arc-length; boundaries shorter than this are discarded (0 = keep all) |
| `tol_int` | `1e-8` | Self-intersection tolerance for boundary filtering |
| `min_area` | `0.0` | Minimum enclosed area (0 = no area filter) |
| `sub_reg` | none | Optional crop region `((y1,y2),(x1,x2))`; auto-set for battery data |
| `keep_border` | `False` | Keep shapes touching the image frame instead of discarding them. Frame-hugging shapes are closed via pad-and-trace and tagged `SST.touches_border` / `SST.frame_frac`. Default `False` is bit-identical to the `clear_border` behavior. **Caveat:** the frame edge is synthetic, not material, so kept shapes carry an artificial boundary segment into the SST statistics |
| `frame_frac_warn` | `0.15` | Only with `keep_border`: on-frame arc-length fraction above which a kept shape triggers a warning |

**morph**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `morph_radius` | `50` | Radius of the disk structuring element for white top-hat. Larger values detect broader features. |
| `erosion_radius` | `2` | Radius of the erosion disk applied after top-hat. Larger values thin detected regions. |

**watershed**

No method-specific parameters. Operates on the complement of the smoothed image.

**adapt**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `adapt_block` | `35` | Local neighborhood size (pixels) for the adaptive threshold. Must be odd; even values are incremented automatically. Larger blocks smooth out local variation. |

**edge**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `canny_sigma` | `1.0` | Standard deviation of the Gaussian filter inside the Canny detector. Higher values suppress noise but blur edges. |

**mask**

No method-specific parameters. The input image must be binary (at most 2 intensity levels).

**chan_vese**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `cv_mu` | `0.25` | Edge-length penalty (smoothness weight). Higher values produce smoother contours. |
| `cv_iterations` | `200` | Maximum number of level-set evolution iterations. |

**felzenszwalb**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `fz_scale` | `100.0` | Free parameter controlling segment coarseness. Larger values merge more aggressively. |
| `fz_min_size` | `50` | Minimum component size in pixels. Small segments are merged into neighbors. |

**slic**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `slic_n_segments` | `200` | Target number of initial superpixels before RAG merging. |
| `slic_compactness` | `0.1` | Balances color proximity vs. spatial proximity. Must be low for grayscale images (scikit-image recommends exploring 0.01–1.0 on a log scale). |
| `slic_rag_thresh` | `0.08` | RAG merge threshold on mean-intensity difference. Higher values merge more superpixels, producing coarser regions. |

**multi_otsu**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `multi_otsu_classes` | `3` | Number of intensity classes to separate (capped at `5`). The brightest class is kept as foreground. The cap exists because scikit-image's `threshold_multiotsu` does an exhaustive combinatorial search; runtime grows roughly as `O(256^(C-1))`, so values above 5 quickly become impractical (and uninterruptible while in the native code path). On a binary image (≤ 2 unique levels), EVIE silently falls back to the `mask` method per-image — see *Per-image method fallback*. |

**musketeer**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `musketeer_methods` | `()` | Tuple/list of 2+ method names to fuse. Duplicates allowed (e.g. `('morph', 'morph', 'morph')`). All methods except `mask` and `musketeer` are eligible. |
| `musketeer_mode` | `"union"` | Fusion strategy: `"union"` collects all boundaries from all methods; `"vote"` keeps pixels where a majority of methods agree. |
| `musketeer_overrides` | `{}` | Dict mapping **position index** (int) to per-method parameter overrides, e.g. `{0: {"morph_radius": 10}, 1: {"morph_radius": 30}}`. |

All per-method parameters can be set via scripting:
`SegParams(seg_type='morph', morph_radius=30)`.

MMD-specific parameters (`r_vals`, `nre_vals`, `alpha`, `shuff`, `test`) are
prompted separately in the mmdG2Image workflow.

## Session History

Each completed run is appended to `results/evie_sessions.json`. The most recent
session is shown in the startup banner. Session records include the timestamp,
workflow name, image directory, shape count, parameter snapshots, and a one-line
summary.

On startup, if a previous session has stored parameters, EVIE offers to re-run
it with the same settings — no need to re-enter segmentation or pipeline params.

## Dependencies

EVIE itself only requires `rich` (declared in `pyproject.toml`, which is the
single source of dependency truth). The underlying pipeline modules need the
full stack, all of it in that file's `dependencies`:

- **numpy**, **scipy** — numerical computing
- **scikit-image**, **Pillow** — image I/O and segmentation
- **matplotlib** — visualization (optional; plots are skipped if missing)
- **numba** — JIT acceleration for the pMMD permutation kernel. **Core, not optional**: a dependency that changes how fast an answer arrives must never be the difference between two environments. Not used by SRQD, whose parallelism is process-based; see the project root README's *Performance Notes*.

## Security

EVIE validates all user-supplied input before processing. See
[`SECURITY.md`](../../SECURITY.md) for the full posture statement: the
validation boundary, parameter bounds, the dashboard's layered controls, the
deserialization commitment, and the dependency audit history.

---

## Developer Reference

### Runtime Flow

```mermaid
flowchart TD
    entry["python -m evie<br/><code>__main__.py</code>"]
    app["app.main()<br/><code>app.py</code>"]
    banner["render_banner()<br/><code>banner.py</code>"]
    sessions["load_sessions()<br/>get_replayable_by_workflow()<br/><code>session.py</code>"]
    replay_tbl["format_replay_table()<br/><code>session.py</code>"]
    menu["prompt_menu()<br/><code>prompts.py</code>"]

    entry --> app
    app -->|"--quick"| g2
    app -->|"--quick_compare"| mmd
    app -->|interactive| banner
    banner --> sessions
    sessions -->|replayable found| replay_tbl
    replay_tbl --> menu
    sessions -->|none| menu

    menu -->|"[1] G2Image"| g2
    menu -->|"[2] mmdG2Image"| mmd
    menu -->|"[q] Quit"| quit_check["Warn if unsaved<br/><code>app.py</code>"]
    menu -->|"replay"| g2 & mmd

    subgraph g2 ["G2Image — g2_image.py"]
        direction TB
        g2_dir["prompt_data_directory()<br/><code>prompts.py</code>"]
        g2_val["validate_input_dir() · validate_seg_params()<br/>validate_pipeline_params() · validate_image_file()<br/><code>validation.py</code>"]
        g2_seg["prompt_seg_params()<br/><code>prompts.py</code>"]
        g2_prev["preview_seg_loop()<br/>returns reusable boundaries<br/><code>preview.py</code>"]
        g2_pipe["prompt_pipeline_params()<br/><code>prompts.py</code>"]
        g2_s1["import_and_segment()<br/>reuses preview + segments remainder<br/><code>evie.img_seg</code>"]
        g2_s2["srqd()<br/><code>evie.planar_curves</code>"]
        g2_s3["Gr_intrinsicmean() → Gr_PGA()<br/><code>evie.grassmannian</code>"]
        g2_s4["SPD_intrinsicmean() → SPD_PGA()<br/><code>evie.spd</code>"]
        g2_s5["sst_approx() · sst_rmse()<br/><code>evie.planar_curves</code>"]
        g2_s6["linkage() · fcluster()<br/><code>scipy</code>"]
        g2_plot["plot_segimg() · plot_sst()<br/><code>evie.plots</code>"]
        g2_save["prompt_save()<br/><code>save.py</code>"]
        g2_sess["save_session()<br/><code>session.py</code>"]

        g2_dir --> g2_val --> g2_seg --> g2_prev --> g2_pipe
        g2_pipe --> g2_s1 --> g2_s2 --> g2_s3 --> g2_s4
        g2_s4 --> g2_s5 --> g2_s6 --> g2_plot --> g2_save --> g2_sess
    end

    subgraph mmd ["mmdG2Image — mmd_g2_image.py"]
        direction TB
        m_dir["prompt_data_directory()<br/><code>prompts.py</code>"]
        m_val["validate_input_dir() · validate_seg_params()<br/>validate_image_file()<br/><code>validation.py</code>"]
        m_seg["prompt_seg_params()<br/><code>prompts.py</code>"]
        m_prev["preview_seg_loop()<br/>returns reusable boundaries<br/><code>preview.py</code>"]
        m_mmd["prompt_mmd_params()<br/><code>prompts.py</code>"]
        m_s1["import_and_segment()<br/>reuses preview + segments remainder<br/><code>evie.img_seg</code>"]
        m_split{{"Split by label<br/>or recovery menu"}}
        m_recov["_recover_second_directory()<br/>_recover_subreg_partition()"]
        m_s2["shapemmd()<br/><code>evie.mmd.shapemmd</code>"]
        m_table["Decision tables<br/>(Gr and/or SPD)"]
        m_plot["plot_segimg() · plot_sst()<br/><code>evie.plots</code>"]
        m_save["prompt_save()<br/><code>save.py</code>"]
        m_sess["save_session()<br/><code>session.py</code>"]

        m_dir --> m_val --> m_seg --> m_prev --> m_mmd
        m_mmd --> m_s1 --> m_split
        m_split -->|"2+ groups"| m_s2
        m_split -->|"1 group"| m_recov --> m_s2
        m_s2 --> m_table --> m_plot --> m_save --> m_sess
    end
```

### File Dependency Map

Which EVIE file imports what — for tracing bugs and planning changes.

```
__main__.py
 └─ app.main(quick=, quick_compare=, img_dir_override=, allow_external=)

app.py
 ├─ banner.render_banner()
 ├─ session.load_sessions, format_latest, get_replayable_by_workflow, format_replay_table
 ├─ prompts.prompt_menu
 ├─ theme.EVIE_THEME
 ├─ workflows/g2_image.run()          [lazy import]
 └─ workflows/mmd_g2_image.run()      [lazy import]

workflows/__init__.py
 ├─ validation.validate_image_file
 ├─── evie.img_seg.image_io._IMG_EXTS
 └─ merge_preview_with_remainder()     [preview ↔ import_and_segment interleave]

workflows/g2_image.py
 ├─ prompts.prompt_data_directory, prompt_seg_params, prompt_pipeline_params
 ├─ validation.validate_input_dir, validate_seg_params, validate_pipeline_params, validate_image_file
 ├─ session.SessionRecord, save_session, format_replay_table
 ├─ preview.preview_seg_loop           [lazy import; returns 6-tuple with reusable boundaries]
 ├─ workflows.merge_preview_with_remainder  [lazy import, only when partial preview]
 ├─ save.build_save_dict_g2, prompt_save  [lazy import]
 ├─── evie.img_seg.SegParams, import_and_segment
 ├─── evie.planar_curves.srqd, SSTResult, sst_approx, sst_rmse
 ├─── evie.grassmannian.Gr_intrinsicmean, Gr_PGA
 ├─── evie.spd.SPD_intrinsicmean, SPD_PGA
 ├─── scipy.cluster.hierarchy.linkage, fcluster
 └─── evie.plots.plot_sst, plot_segimg

workflows/mmd_g2_image.py
 ├─ prompts.prompt_data_directory, prompt_menu, prompt_seg_params,
 │          prompt_subreg_pair, prompt_mmd_params, prompt_scale_sweep_params
 ├─ validation.validate_input_dir, validate_seg_params, validate_image_file
 ├─ session.SessionRecord, save_session, format_replay_table
 ├─ preview.preview_seg_loop           [lazy import; returns 6-tuple with reusable boundaries]
 ├─ workflows.merge_preview_with_remainder  [lazy import, only when partial preview]
 ├─ save.build_save_dict_mmd, prompt_save  [lazy import]
 ├─── evie.img_seg.SegParams, import_and_segment
 ├─── evie.mmd.shapemmd.shapemmd, MMDParams
 ├─── evie.planar_curves.sst_approx
 ├─── evie.plots.plot_sst, plot_segimg, plot_witness_shapes, plot_witness_hist
 ├─── evie.plots.plot_decision, plot_scale_sweep
 └─── evie.load.prompt_scale_landscape  [lazy import, after scale sweep]

preview.py
 ├─ prompts.prompt_seg_params          [lazy import, retry loop]
 ├─ prompts._METHOD_PARAMS             [lazy import, in _build_param_summary]
 ├─── evie.img_seg.image_io._discover_file_label_pairs
 ├─── evie.img_seg.SegParams, import_and_segment
 └─── matplotlib.pyplot

prompts.py
 ├─ _METHOD_PARAMS, _METHOD_DESCRIPTIONS  [module-level registries]
 ├─ _parse_range()                         [bracket-notation parser]
 └─── evie.img_seg.image_io._IMG_EXTS  [lazy, in _scan_data_dirs]
 └─── evie.img_seg.load_image          [lazy, in _get_image_extents]

session.py     ── jsonschema, schemas/session_schema.json (pure JSON I/O)
banner.py      ── no pipeline dependencies (pure Rich output); evie.terminal
terminal.py    ── standard library only (textwrap)
save.py        ── numpy only (np.savez_compressed)
load.py        ── numpy, rich, evie.plots.plot_decision [lazy] (loads .npz, displays summary tables, per-scale landscape selector)
help/          ── rich + tomllib; reads SegParams / RunSpec / evie.validation lazily, for values
config.py      ── tomllib, pathlib (reads/writes .evierc TOML, [performance] block, apply_performance_overrides)
theme.py       ── rich.theme only
validation.py  ── os, pathlib, PIL.Image (no pipeline dependencies)
```

`[lazy import]` = imported inside a function body, not at module top.
Pipeline modules (`Img_Seg/`, `Planar_Curves/`, etc.) are always lazy-imported
inside workflow functions so that EVIE's UI layer loads instantly.
