# Running the MATLAB surface in Octave

The MATLAB pipeline runs under **GNU Octave** with no MATLAB licence. This page
is the on-ramp: what to install, what to run, and the handful of places where
Octave behaves differently enough to cost you an afternoon.

Verified against **Octave 10.3.0** on Windows.

## 1. Install

```octave
pkg install -forge image
pkg install -forge statistics
```

Both are required. You do not need to load them by hand — `setup()` does that.

## 2. Run something

From the repository root:

```octave
cd matlab
G2Image
```

`setup()` is called by the script itself. It detects Octave, loads the two
packages, puts `octave_compat/` at the front of the path, and clears the
function cache so the wrappers take precedence. You should see:

```
====================================================
 Initializing Octave Compatibility Layer
====================================================
  ✓ image package loaded
  ✓ statistics package loaded
  ✓ Compatibility directory added: .../matlab/octave_compat
  ✓ Function cache cleared
```

`G2Image` runs the whole single-dataset pipeline on `data/sun` — segmentation,
SRQD, both intrinsic means, both PGAs, reconstruction, clustering — and draws
ten figures. Verified end to end on Octave 10.3.

It is not quick. On the 2048×2048 solar frame it segments 460 curves, and the
defaults `r = 150`, `n_re = 1000` are production settings rather than demo ones,
so expect several minutes.

**If you would rather see one step at a time**, the worked examples are a much
gentler start and each runs in seconds:

```octave
addpath(fullfile(pwd, 'examples', 'matlab'));
run_all g2image
```

See [`examples/README.md`](../../examples/README.md).

## 3. Check the compatibility layer

```octave
cd matlab/octave_compat
test_compat_functions
```

This exercises the three wrappers directly — `csape_octave` (cubic splines,
including the periodic case), `strel_octave` (structuring elements) and
`fnder_octave` (derivatives) — and prints a pass line for each.

Expect one honest note in the output: `imdilate` and `imerode` may be reported
as unavailable depending on your `image` package build, while `imtophat` — the
one the `morph` segmentation path actually uses — works.

## 4. What the compatibility layer replaces

| MATLAB | Octave wrapper | Why |
|---|---|---|
| `csape` | `csape_octave` | Octave has no periodic cubic spline |
| `strel` | `strel_octave` | Octave's `strel` is a class and shadows a plain function |
| `fnder`, `fnval` | `fnder_octave`, `fnval_octave` | Curve-fitting toolbox functions |

⚠ **`csape_octave` implements a *true* periodic spline**, by periodic extension.
It previously faked periodicity with a clamped spline whose end slope was a
first-order difference — an O(h) error at the seam that cost the whole pipeline
an order of accuracy, O(h³) instead of O(h⁴). That was a defect in this shim
only; real MATLAB `csape` was never affected. `check_reparam_convergence.m`
asserts the **rate**, not a tolerance, precisely so an order loss cannot be
absorbed silently again.

## 5. Differences you will actually hit

**Visual.** Plain text instead of LaTeX labels; basic histograms instead of
kernel-density fits; console progress instead of a waitbar; manual colour
specification for multi-line plots.

**Numerical.** The core algorithms are intended to produce the same answers, and
the parity gates exist to check that rather than assert it — `check_gmmd_parity.m`,
`check_decision_land_parity.m` and `check_curve_io_parity.m` compare against
Python literals and are all Octave-runnable by design.

⚠ Two known rough edges rather than a claim of none: `SPD_log.m` has a reported
dimension mismatch under Octave, and the `strel` wrapper depends on path
precedence — which is why `setup()` clears the function cache.

**Speed.** Expect roughly 2–3× longer than MATLAB.

## 6. Two Octave mechanics worth knowing before they cost you time

### Headless figures need the toolkit named on the figure

`graphics_toolkit('gnuplot')` on its own is **not** sufficient. After that call
`graphics_toolkit()` correctly reports `gnuplot`, but a figure created with
`figure('visible','off')` still comes back on `fltk`, and printing it fails:

```
error: print: rendering with fltk toolkit requires visible figure
       (DISPLAY='needs-to-be-defined')
```

The working form names the toolkit on the figure itself:

```matlab
graphics_toolkit('gnuplot');
f = figure('visible', 'off', '__graphics_toolkit__', 'gnuplot');
```

`examples/matlab/example_figure.m` does this, and falls back to a *visible*
fltk figure when gnuplot is unavailable — which can be printed where an
invisible one cannot.

### The exit status can lie after segmentation

On this Windows build, an Octave process that has run `import_and_segment` on
the solar JPEG exits with `0xC0000005` — an ImageMagick access violation —
**after all work has completed and every figure has been written**. Bisected: no
`imread` exits 0, one MPEG7 PNG exits 0, and one 2048² solar JPEG exits 0; it is
the segmentation run that leaves ImageMagick faulting at teardown, and an
explicit `exit(0)` does not avoid it.

So when scripting Octave, check printed output rather than `$?`.
`examples/matlab/run_all.m` ends with `EXAMPLES: n/m PASSED` for exactly this
reason.

## 7. Troubleshooting

**`package image is not installed`** — `pkg install -forge image`, then rerun.
`setup()` loads it; it cannot install it.

**`undefined variable or function 'csape'`** — the compatibility layer did not
initialise. Run `setup()` from the `matlab/` directory rather than adding paths
by hand.

**Figures are blank or `print` errors** — see §6.

**Data not found** — `setup()` returns `DATA_PATH` and every script uses it, so
paths should not need editing. The committed demo datasets are `data/sun` (one
image) and `data/sun_temporal` (two groups). Two more are fetched rather than
committed: `data/MPEG7` by `scripts/fetch_mpeg7.sh` and `data/ice_ebsd` by
`scripts/fetch_ice_ebsd.sh`.

## Getting help

- Compatibility: `test_compat_functions`
- The parity gates: `check_reparam_convergence`, `check_gmmd_parity`,
  `check_decision_land_parity`, `check_sweep_mask_parity`, `check_curve_io_parity`
- Issues: <https://github.com/usnistgov/evie/issues>
