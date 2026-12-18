# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project uses
[semantic versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.1] — 2026-12-18

### Fixed

- `import evie` no longer fails outside a virtual environment. 1.0.0 took
  every install for an editable one (`pip install -e`), so in a conda
  environment, a system Python or a `--user` install the import stopped with
  "EVIE is installed in editable mode outside a virtual environment". Editable
  installs are now recognized from the record pip and uv write
  (`direct_url.json`), and one outside a virtual or conda environment gets a
  warning instead of an error.
- The dashboard's directory check refuses a path outside the data root before
  testing whether it exists, so a refusal no longer tells a caller whether a
  folder outside the root exists.
- The dashboard no longer places an event name in a browser-console format
  string (code scanning alert 1).

### Added

- A documentation site, <https://usnistgov.github.io/evie/>, built by Sphinx
  from `docs/site/`: the tutorials with their figures, a worked example for
  each processing step in both languages, the API reference (one page per
  package, each Python function beside its MATLAB twin), the glossary, every
  parameter with its default, and the conventions. Every page carries NIST's
  header and footer.
- A `[docs]` extra: what building the site needs.

### Changed

- The site shows the tutorials from copies of the notebooks that keep their
  stored outputs, in `docs/site/tutorials/`. They replace the rendered pages
  of `docs/rendered/`, and with them the JupyterLab stylesheets those pages
  embedded.
- The docstrings of `gmmd`, `srqd`, `sst_approx` and `polygon_centroid` are
  laid out so the reference renders them; their wording is unchanged.
- The `[test]` extra no longer installs nbconvert, which only the rendered
  pages needed, so it installs on any Python 3.11 again.

## [1.0.0] — 2026-12-14

First public release, and Version 1.0.0 of the NIST data publication
[doi:10.18434/mds2-4376](https://doi.org/10.18434/mds2-4376).

### Why the version is 1.0.0

This code has a private development history, released internally through a
`v2.1.0`. The public line does **not** continue that numbering. It starts at
1.0.0 so that the software and the NIST data publication that distributes it
carry one number, which is the number in the publication's citation.

Two consequences are worth knowing.

Saved artifacts — `.npz` results, `.evierc` configuration files — carry the
version that wrote them. The internal line also had a `1.0.0`, so a file
stamped `1.0.0` was written either by this release or by that early internal
build. The internal builds went no further than the project's own
collaborators, so a file from anyone else was written by a public release.

Under semantic versioning, 1.x is a promise: a change that breaks the public
interface needs 2.0.0. This is the first release outside the originating group,
and its first users may well find things that should change. When they do, the
major version will say so.

The internal 2.x line and this 1.0.0 are the same pipeline. This is a curated
subset of it: the analysis code in both languages, the tests, the
tutorials and small documented datasets. Unpublished work, unreviewed
experiments and non-redistributable data are not included.

### Added

- **Separable shape tensor pipeline** on Gr(*d*, *n*) × SPD(*d*), for planar
  (*d* = 2) and space curves (*d* = 3): arc-length reparameterization, SRQD,
  principal geodesic analysis with intrinsic means, low-rank reconstruction.
- **Maximum mean discrepancy testing** for two ensembles of shapes, including a
  gated decision tree that attributes a discrepancy to the undulation factor,
  the scaling factor, or their coupling, and an optional HSIC audit.
- **Four input modalities** — grayscale images, EBSD orientation maps
  (`.ctf` / `.ang`, via the `[ebsd]` extra), curve ensembles (`.csv` and packed
  `.npz` / `.mat`), and GIS geometry (`.shp` / `.geojson` / `.gpkg`, via
  `[gis]`).
- **EVIE**, an interactive terminal UI, and a local web dashboard (`[gui]`)
  bound to loopback with a per-session token. The dashboard writes complete
  run configurations, saves hand-built ensemble sets, and narrates each run
  as the routines it calls. Both are supplemental tools, created as wrappers
  around the library using agentic AI models; each prints a notice saying so
  when it starts. Verify their results independently.
- **Headless runs**: `python -m evie --headless --config run.evierc --dir DATA`
  runs a complete configuration unattended, writing results and a log.
- **In-app help**: one set of pages, read by the dashboard terminal (`help`),
  the terminal UI (`[?]`) and `python -m evie --help-topic`, with each
  setting's default and range read from the code.
- **Chart-free pairwise distances** (`sst_pdist` / `sst_pdist.m`) between
  every pair of curves on Gr(*d*, *n*), SPD(*d*) and their product.
- **Topological data analysis** (`[tda]`): persistence, diagram distances,
  merge trees, Mapper, and a bifiltration over sub-level sets.
- **A MATLAB/Octave implementation** of the same pipeline, with compatibility
  shims for Octave 10.3 and no proprietary toolbox required for the core.
- **Parity tests**, which check that the two languages agree: twelve
  MATLAB/Octave `check_*` scripts. Most compare deterministic quantities with
  Python reference values; the others check an invariant of the MATLAB code
  itself.
- **Seven tutorial notebooks**, from segmentation through the TDA
  bifiltration.

### Security

- **Nothing `evie` reads is unpickled.** Packed curve ensembles are flat
  coordinate arrays plus integer offsets, saved results hold only numbers,
  booleans and text, and every reader uses `allow_pickle=False`, so opening a
  file cannot execute code from it. See [SECURITY.md](SECURITY.md).
- `.npz` and `.mat` inputs are inspected rather than trusted by extension.
- Images are decoded only as PNG, JPEG, TIFF, BMP or GIF, and a GIS file only
  as the format its extension names. A file whose content is another format is
  refused rather than handed to whichever decoder recognizes it.
- Every input file is checked where it is read, before it is decoded: images
  by size and by the dimensions their headers declare (all pages of a TIFF
  volume included), EBSD maps and curve files by size, and compressed curve
  containers by the sizes their arrays declare.
- Input paths are validated against the resolved data root, and a headless
  configuration may name its output files but not choose their folder.
- A file that names a path gets no more trust than the path: the source
  directories of a saved ensemble set are held to the data-root rule wherever
  they would be opened, the terminal UI asks before reopening an image
  directory that a results file names, and on Windows a network path is
  refused before anything asks whether it exists.
- The dashboard checks its session token before anything else in a request,
  parameter validation included, on every route; a test sends every route a
  request without it.
- The dashboard serves a Content-Security-Policy that lets only its own script
  run, checks the Host header, refuses requests from any other origin (another
  port on the same machine included), keeps its session token off command
  lines and out of the address bar, and will not start on a port that is
  already in use.
- The dashboard reports each request it refuses in the terminal that started
  it: never with the token, with what the request supplied written as escape
  sequences, and at most one report every 10 seconds.
- The dashboard loads and saves sessions and configurations only as `.npz` and
  `.evierc`, only in its own folders, without creating folders, and replaces a
  file only when asked.
- MATLAB's `setup()` fetches its two dependencies at pinned commits, and the
  data fetch scripts verify each download's SHA-256.
- Continuous integration audits the declared minimum version of every
  dependency, not only the newest, and of the build requirement
  (`setuptools>=84.1.0`).
- [SECURITY.md](SECURITY.md) records a review against the OWASP Top 10 (2025),
  category by category.

### Known limitations

- **Closed and open curves require separate analyses.** An intrinsic mean taken
  across the closure boundary is not meaningful, so an ensemble mixing the two
  is refused rather than silently averaged. Combining the two coherently is
  future work.
- **The reported distance from the mean is a rank-*r* model radius**, not an
  ambient one. This is by design — selecting *r* is a modeling claim — but it
  means the value changes with *r*. Only the cut-locus validity test uses the
  full-rank distance.
- **Permutation p-values are not comparable between Python and MATLAB by
  default**, because the two seed independently. Deterministic
  quantities are. Python's `permutations='matlab'` option replays MATLAB's
  permutation draws for a seed, for work that must reproduce a MATLAB run.
- What evie prints to a terminal is plain ASCII, except help-page math and
  the names of your own files and folders. On Windows, output sent to a file
  or a pipe uses the system code page unless UTF-8 mode is on, so there a
  character outside it prints as its escape code (`≥` for the
  greater-or-equal sign), as Python's error output does; set `PYTHONUTF8=1`
  to keep the character itself. A console shows it either way.
- The GIS reader has no MATLAB counterpart, deliberately: shapefiles there
  require a proprietary toolbox with no Octave equivalent. Convert to CSV or
  the packed format, which both languages read.
- **Per-subdirectory segmentation is Python-only for now**: MATLAB segments
  every ensemble's folder with the same settings. See
  [docs/modules.md](docs/modules.md).
- **Five segmentation methods are Python-only**: `chan_vese`, `felzenszwalb`,
  `slic`, `multi_otsu` and `musketeer`. MATLAB/Octave offers `morph`,
  `watershed`, `edge`, `adapt` and `mask`. See [docs/modules.md](docs/modules.md).
- **The MMD test holds an (N₁ + N₂) × (N₁ + N₂) kernel matrix in memory**,
  N₁ + N₂ being the shapes in both ensembles together: about 0.8 GB at 10,000
  shapes and 20 GB at 50,000.
- **EBSD `.ang` files and hexagonal grids are validated on synthetic data
  only.** The real-data checks use square-grid `.ctf` scans.
