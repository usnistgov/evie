# Third-party licenses and terms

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
| [`data/MPEG7/`](data/MPEG7/README.md) | MPEG-7 CE-Shape-1 (Latecki, Lakämper and Eckhardt) | No license stated, so not redistributed; fetched from the author's server |

Each directory's README gives the full citation.

## Software

The software itself includes no third-party source code. The one third-party
material in this repository is in the generated documentation, described
below. The Python package installs its dependencies from PyPI, each under its
own license. The optional extras
`[ebsd]` and `[tda]` bring in GPL-3.0 code: see "Licenses of the extras" in the
[README](README.md), and `python/pyproject.toml`, which records each extra's
licenses beside it.

MATLAB's `setup()` downloads two optional dependencies, at pinned commits,
into `external/`, which is not part of this repository: chebfun, under its own
BSD-style license, and `crameri`, Chad Greene's MATLAB packaging of Fabio
Crameri's color maps, whose repository states no license. Neither is
redistributed here, and the pipeline runs without both.

## Generated documentation

The rendered tutorials in [`docs/rendered/`](docs/rendered/index.html), also
published at <https://usnistgov.github.io/evie/>, are
produced by Jupyter's `nbconvert` and embed, unmodified, the stylesheets it
generates. Those stylesheets come from JupyterLab and its PhosphorJS
foundation, and they keep their copyright notices in place:
"Copyright (c) Jupyter Development Team" and "Copyright (c) 2014-2017,
PhosphorJS Contributors". They are distributed under the BSD 3-Clause License,
reproduced here as JupyterLab publishes it:

```text
Copyright (c) 2015-2026 Project Jupyter Contributors
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

The same pages load MathJax 2.7.7 (Apache License 2.0) from a content
delivery network to typeset mathematics. It is not included here.
