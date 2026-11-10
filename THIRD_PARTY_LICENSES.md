# Third-party licences and terms

The NIST software statement in [`LICENSE`](LICENSE) covers the software
written at NIST. It does not cover the material below, which comes from
others and carries its own terms.

## Data in this repository

| Directory | Source | Terms |
|---|---|---|
| [`data/sun/`](data/sun/README.md), [`data/sun_temporal/`](data/sun_temporal/README.md) | NASA Solar Dynamics Observatory, AIA 193 Å browse imagery | Not copyrighted; credit is requested: "Courtesy of NASA/SDO and the AIA, EVE, and HMI science teams." |
| [`data/battery_images/`](data/battery_images/README.md) | Andrew Glaws, National Laboratory of the Rockies (NLR) | Redistributed on the condition that NLR is credited in any figure, talk or paper derived from the images |

## Data fetched, not included

The fetch scripts download these from their publishers, so no copy is
redistributed here.

| Directory | Source | Terms |
|---|---|---|
| [`data/ice_ebsd/`](data/ice_ebsd/README.md) | Fan et al. (2020), figshare, doi:10.6084/m9.figshare.13456550 | CC BY 4.0; the fetch script prints the required attribution |
| [`data/MPEG7/`](data/MPEG7/README.md) | MPEG-7 CE-Shape-1 (Latecki, Lakämper and Eckhardt) | No licence stated, so not redistributed; fetched from the author's server |

Each directory's README gives the full citation.

## Software

No third-party source code is included. The Python package installs its
dependencies from PyPI, each under its own licence. The optional extras
`[ebsd]` and `[tda]` bring in GPL-3.0 code: see "Licences of the extras" in the
[README](README.md), and `python/pyproject.toml`, which records each extra's
licences beside it.

MATLAB's `setup()` downloads two optional dependencies, at pinned commits,
into `external/`, which is not part of this repository: chebfun, under its own
BSD-style licence, and `crameri`, Chad Greene's MATLAB packaging of Fabio
Crameri's colour maps, whose repository states no licence. Neither is
redistributed here, and the pipeline runs without both.
