# evie

**Ensemble Visualization and Imaging Environment (EVIE)** — separable shape
tensors and topological data analysis for imaging data.

| | |
|---|---|
| NIST data publication | Ensemble Visualization and Imaging Environment (EVIE), Version 1.0.0 |
| DOI | <https://doi.org/10.18434/mds2-4376> |
| Author | Zach Grey, National Institute of Standards and Technology |
| Organization | Mathematical Analysis and Modeling Group, Applied and Computational Mathematics Division, Information Technology Laboratory, NIST |
| Contact | Zachary Grey, <zachary.grey@nist.gov> |

`evie` quantifies **shape** and **texture** in collections of curves: the
boundaries of segmented objects in an image, grain boundaries in an electron
back-scatter diffraction scan, or curve ensembles you already have. It
represents each shape as a point on a product of Riemannian manifolds —
Gr(*d*, *n*) for undulation and SPD(*d*) for anisotropic scaling — so that
"how different are these two populations of shapes?" becomes a question with a
geometric answer and a statistical test.

The same pipeline is implemented twice, in **Python** and in **MATLAB/Octave**.
Neither is a wrapper around the other, and tests check that the two give the
same results ("parity tests" below).

This collection is a supplement to, and is documented in:

> Grey, Z., Fisher, N., & Glaws, A. (2026). Explainable Binary Classification
> of Separable Shape Ensembles. *Journal of Mathematical Imaging and Vision*,
> 68(5). <https://doi.org/10.1007/s10851-026-01337-2>

**Documentation: <https://usnistgov.github.io/evie/>**: the tutorials with
their figures, a worked example for each processing step in both languages,
and the API reference, every Python function beside its MATLAB twin.

> **Status: 1.0.1, released 2026-12-18.** evie was first released publicly on
> 2026-12-14 (1.0.0), from a codebase developed privately since 2024. The interface may still change; a
> change that breaks it will raise the major version.

---

## Install

Requires Python 3.11 or newer; the `notebooks` and `docs` extras need 3.11.5 or
newer. The Python package is on PyPI:

```bash
pip install evie                 # the library and the evie command
pip install "evie[gui]"          # adds the web dashboard
```

Install from a clone, as below, for the MATLAB code, the examples, the
tutorials and the demo data.

Tested on Linux (Ubuntu, in CI) and Windows, with Python 3.11 and 3.12. macOS
is expected to work but is not tested. The MATLAB code is tested in MATLAB
R2024b and GNU Octave 10.3. Memory and run time grow with the number of shapes
and landmarks. For example, the two-sample test holds a kernel matrix over both
ensembles together: about 0.8 GB at 10,000 shapes and 20 GB at 50,000.

```bash
git clone https://github.com/usnistgov/evie.git
cd evie

python3 --version                # must print 3.11 or newer
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -e "python/"
```

If `python3` is older than 3.11, create the environment with a newer one
(for example `python3.11 -m venv .venv`). Upgrading pip first matters on older
systems: pip before 25.1 checks the Python version only after downloading
every other dependency.

Always **quote** the path when adding extras — unquoted `python/[gui]` is a
glob in zsh and fails before pip runs.

| Extra | Adds | For |
|---|---|---|
| `[gui]` | fastapi, uvicorn, websockets | the local web dashboard |
| `[ebsd]` | orix | reading `.ctf` / `.ang` orientation maps |
| `[tda]` | gudhi, ripser, persim, kmapper, networkx | persistence, merge trees, Mapper |
| `[gis]` | geopandas, shapely | shapefile / GeoJSON curve input |
| `[notebooks]` | jupyterlab, nbconvert, … | running the tutorials |
| `[docs]` | sphinx, pydata-sphinx-theme, myst-nb | building the documentation site |
| `[test]` | pytest, httpx2 | the test suite |

**Licenses of the extras.** The extras install other projects' software under
those projects' own licenses; evie contains none of it, and pip fetches it.
Two extras bring in GPL-3.0 code:

- `[ebsd]`: orix is GPL-3.0-or-later.
- `[tda]`: the bottleneck distance comes from GUDHI's CGAL-based module, which
  GUDHI describes as effectively GPL-3.0, and persim loads hopcroftkarp
  (GPL-3.0). The rest of what evie uses from GUDHI is MIT.

The core install and the other extras are permissive. If you redistribute
evie together with these packages, for example in a container image, the
combined distribution must comply with their licenses. `python/pyproject.toml`
records each extra's licenses beside it.

```bash
pip install -e "python/[gui,test]"      # a typical working set
```

`python/pyproject.toml` is the only list of dependencies; there is no
`requirements.txt`.

## Quick start

> **Note.** The terminal interface (`python -m evie`) and the web dashboard
> (`python -m evie.gui`) are supplemental tools. They were created as wrappers
> around the evie library using agentic AI models. Verify their results
> independently, for example by calling the library functions directly or with
> the MATLAB implementation. Both print this notice when they start.

### Interactive terminal UI

```bash
python -m evie
```

Point it at `data/sun` and take the defaults. That directory holds one solar
image, which segments into a whole ensemble of closed curves — a real dataset
from a single file, and the shortest path to a meaningful first run.

For a two-sample comparison, `data/sun_temporal` holds the same channel at two
observation times, one day apart, already split into two ensembles.

### Web dashboard

```bash
pip install -e "python/[gui]"
python -m evie.gui
```

Binds to `127.0.0.1` only, with a per-session token. It is a configuration
writer and a heads-up display, not a public service — see
[SECURITY.md](SECURITY.md).

### MATLAB or Octave

```matlab
cd matlab
G2Image              % calls setup() itself; defaults to data/sun
```

`setup()` configures every path and, under Octave, loads the compatibility
shims in `matlab/octave_compat/`. Octave 10.3 is supported and tested; no
proprietary toolbox is required for the core pipeline.

### Comparing two populations

Maximum mean discrepancy needs two groups, so the two-sample demos use
`data/sun_temporal` — the same EUV channel one day apart, one subdirectory per
date. Same instrument, same channel, different day, so the contrast is physical
and the answer genuinely open:

```bash
evie-mmd-g2image
```

```matlab
cd matlab/EBC
mmdG2Image
```

`data/MPEG7` (20 apples, 20 bats) contrasts by shape *class* instead, so its
answer is knowable — a fast check that the machinery runs. It is **fetched, not
shipped**: no license accompanies the CE-Shape-1 benchmark, so this repository
does not redistribute it and the script pulls it from the author's server.

```bash
./scripts/fetch_mpeg7.sh          # ~2.2 MB, once

evie-mmd-g2image --data-path data/MPEG7 --seg-type mask --keep-border
```

Both flags matter, and the reason is worth reading once. `morph` — the
default, and correct for the solar frames — is a **top-hat, a texture
operator**. These silhouettes are bilevel and have no texture, so it shatters
each into fragments (174 curves from 40 images, median arc 75 px) instead of
tracing the single outline each image contains; `mask` gives 40 from 40. And
without `--keep-border` the 9 bats that run off the frame are discarded,
leaving 20 apples against 11 bats — an imbalance created by exactly the shape
difference the test is meant to measure.

## Tutorials

`python/notebooks/` holds seven notebooks, in order — segmentation, SRQD,
Grassmannian PGA, reconstruction, the full pipeline, MMD testing, and the TDA
bifiltration.

**Read them without running anything on the documentation site:
<https://usnistgov.github.io/evie/tutorials/>** — every notebook with its
figures. The site shows copies of the notebooks that keep their stored outputs,
in `docs/site/tutorials/`, written when a release is made. They are **not**
re-executed, for the site or for a release: the figures are curated, and
several were computed from datasets that are not redistributed here, so a
re-run would silently replace a published figure with a different one.

The `.ipynb` files in `python/notebooks/` have their outputs stripped, which
keeps them small and their diffs readable. Run them yourself with
`pip install -e "python/[notebooks]"`.

## Documentation map

| Where | What |
|---|---|
| **<https://usnistgov.github.io/evie/>** | **the documentation site** — the tutorials with their figures, the worked examples, the API reference for Python and MATLAB, the glossary and every parameter, the conventions |
| this README | install, quick start, the pipeline in outline |
| [`REVIEWING.md`](REVIEWING.md) | **evaluating evie** — read the tutorials without installing, then run, then check; where the deliberate design decisions are argued |
| [`docs/site/`](docs/site/) | the documentation site's sources: `pip install -e "python/[docs]"`, then `python -m sphinx -W -b html docs/site _site` builds it into `_site/` |
| [`python/evie/README.md`](python/evie/README.md) | **the detailed user guide** — the terminal UI, the dashboard, EBSD input, workflows, saved results, configuration |
| [`examples/README.md`](examples/README.md) | **worked examples**, one per processing step of both workflows, in both languages |
| [`examples/VERIFYING.md`](examples/VERIFYING.md) | **how to check this works** — the test suite, the twelve parity tests, and what they do *not* cover |
| [`docs/modules.md`](docs/modules.md) | per-directory function listings, MATLAB and Python |
| [`docs/python-components.md`](docs/python-components.md) | the `evie.*` module inventory |
| [`docs/reparameterization.md`](docs/reparameterization.md) | the closure convention and the O(h⁴) accuracy claim |
| [`docs/mmd-conventions.md`](docs/mmd-conventions.md) | MMD scaling and p-value conventions |
| [`matlab/octave_compat/QUICK_START.md`](matlab/octave_compat/QUICK_START.md) | running the MATLAB code under Octave |
| [`SECURITY.md`](SECURITY.md) | the security posture, and how to report a vulnerability |

## How it works

```
images ─┐
EBSD   ─┼─► segmentation ─► SRQD ─► PGA on Gr(d,n) × SPD(d) ─► analysis
curves ─┘                                                       statistics
```

**SRQD** reparameterizes curves of differing length to a common landmark count
by arc length, then separates each into a Grassmannian factor (shape) and an
SPD factor (scale and anisotropy). **PGA** finds the intrinsic mean and
principal geodesic directions of the resulting ensemble. **MMD** then tests
whether two ensembles are drawn from the same distribution, with a gated
decision tree that attributes any discrepancy to the undulation factor, the
scaling factor, or their coupling.

Reference documentation is in [`docs/`](docs/):

- [`modules.md`](docs/modules.md) — per-module function listings
- [`python-components.md`](docs/python-components.md) — the `evie.*` inventory
- [`reparameterization.md`](docs/reparameterization.md) — the closure
  convention and the O(*h*⁴) accuracy claim
- [`mmd-conventions.md`](docs/mmd-conventions.md) — scaling and p-value
  conventions

Two conventions are worth knowing before you use the library seriously, because
both are deliberate and both will surprise you otherwise:

**Closed and open curves get separate charts.** An intrinsic mean taken across
the closure boundary is not meaningful, so an ensemble mixing the two is
refused rather than averaged.

**Selecting a rank *r* is a modeling claim.** The reported distance from the
mean is the radius *in the model you chose*, not in the full ambient tangent
space. Only the cut-locus validity test uses the full-rank distance, because a
validity test that depended on *r* would be circular.

## Input formats

| Input | Extensions | Notes |
|---|---|---|
| Grayscale images | `.tif` `.png` `.jpg` `.bmp` | Subdirectory names become ensemble labels |
| EBSD orientation maps | `.ctf` `.ang` | Needs `[ebsd]`. Each grain is a sample |
| Curve ensembles | `.csv` `.npz` `.mat` | Shapes supplied rather than computed |
| GIS geometry | `.shp` `.geojson` `.gpkg` | Needs `[gis]`. A polygon *is* a closed curve |

GIS input has no MATLAB counterpart, deliberately: shapefiles there require a
proprietary toolbox with no Octave equivalent, and putting a paid dependency on
the critical path for an input *format* is the wrong trade. Convert to CSV or
the packed format — both languages read those, and a parity test covers them.

A caution the reader inherits from geography rather than from us: shape
analysis on unprojected latitude/longitude measures degrees, which are not an
isotropic unit away from the equator. The reader warns when it sees a
geographic CRS. Reproject first.

Packed `.npz` / `.mat` ensembles are stored as **flat points plus offsets,
never an object array**. This is a security property, not a stylistic one: an
object array requires `allow_pickle=True` to read, and unpickling executes
arbitrary code — so opening a colleague's ensemble file would be a remote code
execution vector. The flat format cannot do that.

## Verifying an install

```bash
pytest python/tests -q
python python/scripts/engine_parity_check.py    # must print PASS, max|diff|=0.0
```

The parity tests run in MATLAB or Octave. Each prints `PASS` or raises an
error:

```matlab
cd matlab;  setup();          % once: paths, and the Octave shims under Octave
check_reparam_convergence     % O(h^4) rate, and the closure convention
check_srqd_traversal          % traversal and mirror invariance vs Python
check_sst_pdist_parity        % chart-free distances vs Python
check_pooled_sst_parity       % several ensembles in one shared chart vs Python
check_tpca_cut                % cut-locus removal in two-sample runs
check_gmmd_parity             % gated MMD vs Python
check_decision_land_parity    % decision landscapes vs Python
check_witness_cell_parity     % which test cell a witness belongs to
check_pmmd_pval               % p-values agree with their decisions
check_watershed_border        % 'watershed' boundaries vs scikit-image
check_sweep_mask_parity       % mask replay; skips without data/MPEG7
check_curve_io_parity         % curve I/O vs Python; needs its fixture first
```

Their expected values come from Python, generated by the `gen_*_fixture.py`
scripts in `python/scripts/`. `check_curve_io_parity`
is a round trip and needs `gen_curve_io_fixture.py` run first;
[`examples/VERIFYING.md`](examples/VERIFYING.md) has the three steps. P-values
are not compared between the two languages by default, because the two seed
independently; every deterministic quantity is.

## Data

`data/` ships only small, documented, redistributable datasets. Each directory
holds a README recording source, license and required attribution — including
the directories whose data is fetched rather than committed.

| Dataset | Contents |
|---|---|
| `sun/` | Solar imagery (NASA SDO). One image — the lead single-ensemble demo |
| `sun_temporal/` | The same SDO channel on two dates, one subdirectory each. The two-sample demo |
| `battery_images/` | SEM cross-sections of lithium-ion electrodes, new vs aged. A two-group set with a genuinely open answer. **Credit NLR — see its README** |
| `MPEG7/` | README only; apple and bat silhouettes fetched by `scripts/fetch_mpeg7.sh` |
| `ice_ebsd/` | README only; scans are fetched by `scripts/fetch_ice_ebsd.sh` |

A dataset is fetched rather than committed for one of two reasons, and the
distinction matters:

- **Size.** The ice EBSD scans run 26–486 MB each. They are redistributable
  (CC BY 4.0) and simply too large to commit; the script echoes the required
  attribution at fetch time.
- **Terms.** The MPEG-7 CE-Shape-1 silhouettes are tiny, but the benchmark was
  released with no stated license and no grant of redistribution — the archive
  carries no copyright notice and the author's download page no terms. Rather
  than pass them on without a right to, the script fetches them from the origin
  so the copy on your disk comes from the author.

## Contributing

Issues and pull requests are welcome. CI runs the test suite on Python 3.11 and
3.12, plus `pip-audit` and `bandit`, on every push and pull request. This
repository is generated from a private development repository, so an accepted
change is made there and arrives here with the next release.

The Python and MATLAB implementations are meant to stay equivalent. A change
that adds a Python primitive replacing a MATLAB one should update both, or say
explicitly why it does not; `docs/modules.md` records the agreed exceptions
and the reasons for them.

To report a security issue, see [SECURITY.md](SECURITY.md). Please do not open
a public issue for a vulnerability.

## Support

`evie` is research software, maintained by its author at NIST. Questions and
bug reports are welcome through GitHub issues or by email
(<zachary.grey@nist.gov>), and are answered on a best-effort basis. Fixes go
into the next release; only the latest release receives them. For security
problems, see [SECURITY.md](SECURITY.md).

## Citing

**For the method, cite the paper.** This code implements the method published
in:

> Z. Grey, N. Fisher and A. Glaws, "Explainable Binary Classification of
> Separable Shape Ensembles", *Journal of Mathematical Imaging and Vision*
> **68**(5), 2026. [doi:10.1007/s10851-026-01337-2](https://doi.org/10.1007/s10851-026-01337-2)

[`CITATION.cff`](CITATION.cff) carries the same reference as its
`preferred-citation`, so GitHub's "Cite this repository" button and any tool
that reads CFF will offer the paper.

**For the software itself**, when you need to say which code you ran, cite the
NIST data publication:

> Grey, Zachary (2026), Ensemble Visualization and Imaging Environment (EVIE),
> Version 1.0.0, National Institute of Standards and Technology,
> <https://doi.org/10.18434/mds2-4376> (Accessed: [give download date])

## Licensing

This software was developed at the National Institute of Standards and
Technology and is released under the NIST Software Licensing Statement
(SPDX: `NIST-Software`). See [`LICENSE`](LICENSE) for the full statement and
disclaimer.

It is publicly available according to the NIST statements of copyright, fair
use and licensing; see
<https://www.nist.gov/director/copyright-fair-use-and-licensing-statements-srd-data-and-software>.

Datasets under `data/` are not covered by the software statement and carry
their own terms; each dataset directory holds a README recording its source,
license and required attribution. [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md)
collects them, with the terms of what the software installs or fetches.

## Disclaimers

### AI-Generated Content Disclaimer

Portions of this software, including code, documentation, and test
suites, were developed with the assistance of AI coding tools
(Claude/Claude Code by Anthropic). All AI-generated content has been
reviewed, but may contain errors or inconsistencies. Users should
verify correctness for their specific applications.

This applies most of all to the two supplemental tools, the terminal
interface (`python -m evie`) and the web dashboard (`python -m evie.gui`):
they were created as wrappers around the evie library using agentic AI
models, and both say so when they start. Verify their results independently,
for example by calling the library functions directly or with the MATLAB
implementation.

### Commercial equipment and software

Certain commercial equipment and software referred to in this
repository are identified for informational purposes only, and do
not imply recommendation of or endorsement by the National Institute
of Standards and Technology, nor does it imply that the products so
identified are necessarily the best available for the purpose.

## Version history

| Version | |
|---|---|
| 1.0.1 (this version) | Fixes: `import evie` outside a virtual environment (conda included), and two hardening fixes in the dashboard |
| 1.0.0 | Initial release |

The NIST data publication is Version 1.0.0 and is cited by that number; patch
releases of the software (1.0.x) are distributed under the same publication.
[`CHANGELOG.md`](CHANGELOG.md) records what each version contains, and results
and configuration files are stamped with the version that wrote them.

## About this data publication

The entries NIST asks a data publication to record, and where this repository
answers them.

**Created.** Developed from 2024 to 2026.

**Sources.** The software is original. The datasets it ships or fetches come
from:

- NASA Solar Dynamics Observatory, AIA 193 Å browse imagery (`data/sun`,
  `data/sun_temporal`). Courtesy of NASA/SDO and the AIA, EVE, and HMI science
  teams, <https://sdo.gsfc.nasa.gov/>.
- Scanning-electron-microscopy cross-sections of lithium-ion battery
  electrodes (`data/battery_images`), provided by Andrew Glaws, National
  Laboratory of the Rockies (NLR). Credit NLR in anything derived from them.
- Fetched rather than included: the MPEG-7 CE-Shape-1 silhouettes
  (`scripts/fetch_mpeg7.sh`), and the ice EBSD scans of Fan et al. (2020),
  <https://doi.org/10.6084/m9.figshare.13456550>
  (`scripts/fetch_ice_ebsd.sh`).

Each dataset's README under `data/` gives its full citation and terms.

**Formats.** No domain-specific metadata standard applies. Images are TIFF,
JPEG and PNG; orientation maps are `.ctf` and `.ang`; curve ensembles are CSV,
flat arrays in `.npz` and `.mat`, or GIS geometry; results are `.npz`
([Input formats](#input-formats)). The citation metadata
is in [`CITATION.cff`](CITATION.cff) (Citation File Format 1.2.0).

**Methods.** [How it works](#how-it-works) outlines the pipeline, the paper
above is the full account, and [`docs/`](docs/) holds the conventions the
numbers depend on.

**Quality assurance.** The automated test suite, the parity tests and the
worked examples are described in
[Verifying an install](#verifying-an-install) and
[`examples/VERIFYING.md`](examples/VERIFYING.md), which also says what they do
not cover. Every push runs the tests on Python 3.11 and 3.12, and audits the
dependencies for known advisories.

**People.** See [Acknowledgements](#acknowledgements).

## Acknowledgements

Developed in the Mathematical Analysis and Modeling Group of the Applied and
Computational Mathematics Division, Information Technology Laboratory, NIST.

Nicholas Fisher and Andrew Glaws are co-authors of the paper above. Jeanie
Schreiber and Demi Qin contributed to the TDA bifiltration work. Gunay Dogan
and Adam Creuziger contributed discussion and advice. See
[`CITATION.cff`](CITATION.cff).
