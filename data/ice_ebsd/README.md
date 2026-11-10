# Ice EBSD dataset

The orientation maps in this directory are **not committed** — they are 26–486 MB
each, too large to keep in a git repository. Fetch them with:

```bash
./scripts/fetch_ice_ebsd.sh            # ~105 MB: one undeformed + two deformed scans
./scripts/fetch_ice_ebsd.sh --all      # adds ~130 MB of further deformed scans
./scripts/fetch_ice_ebsd.sh --series   # the 19-scan strain series + 2 baselines (~1.87 GB); see below
```

## Attribution (required)

> Fan, Sheng; Prior, David J.; Cross, Andrew J.; Goldsby, David L.; Hager,
> Travis; Negrini, Marianne; Qi, Chao (2020). *EBSD data for synthetic
> polycrystalline pure water ice samples deformed at high homologous
> temperatures.* figshare. Dataset. https://doi.org/10.6084/m9.figshare.13456550

**Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).** Attribution
is a condition of use — cite the dataset in any figure, talk or paper derived from
it, not just this repository.

## Layout

Subdirectory names are ensemble labels, so this is a two-group dataset and the
`mmdG2Image` two-sample workflow is available on it:

```
data/ice_ebsd/
  undeformed/Undeformed_medium-grained.ctf    26 MB · 715 x 811 · 68% indexed
  deformed/PIL176.ctf                         40 MB · 1093 x 807 ·  871 grains
  deformed/PIL184.ctf                         40 MB · 1098 x 819 · 1910 grains
```

`PIL184.ctf` is the scan behind
[`python/notebooks/07_tda_bifiltration.ipynb`](../../python/notebooks/07_tda_bifiltration.ipynb)
and its bifiltration figures, which is why it is fetched by default
rather than sitting behind `--all`. The choice between the two deformed scans is
not arbitrary: PIL184 resolves more than twice as many grains (1910 vs 871), and
the Betti₁ surface is correspondingly richer (peak β₁ = 29 vs 10).

## Strain series

`--series` fetches the 19 deformed scans that make up four **strain series**.
Within a series, the temperature and the deformation method are fixed and only
the strain changes, so a quantity computed per scan can be read against
strain. The scans go into their own flat directory, `data/ice_ebsd_series/`,
so that this directory stays a two-group demo.

| Series | Method | Scans, by increasing strain | Strain |
|---|---|---|---|
| −10 °C | constant displacement rate, fine-grained | PIL176, PIL163, PIL178, PIL177, PIL007 | 0.03, 0.05, 0.08, 0.12, 0.19 |
| −20 °C | constant displacement rate, fine-grained | PIL254, PIL182, PIL184, PIL185, PIL255 | 0.03, 0.04, 0.08, 0.12, 0.20 |
| −30 °C | constant displacement rate, fine-grained | PIL165, PIL162, PIL164, PIL166, PIL268 | 0.03, 0.05, 0.07, 0.12, 0.21 |
| −4 °C | constant load, medium-grained | OIL009, OIL008, OIL007, OIL006 | 0.01, 0.04, 0.08, 0.13 |

The strains are taken from each experiment's published Table 1:

- **PIL:** true axial strain, from Fan, S. et al. (2020), *Temperature and
  strain controls on ice deformation mechanisms*, The Cryosphere 14,
  3875–3905, https://doi.org/10.5194/tc-14-3875-2020. That table marks PIL007
  as an experiment from Qi et al. (2017).
- **OIL:** equivalent strain, from Fan, S. et al. (2021), *Using grain boundary
  irregularity to quantify dynamic recrystallization in ice*, Acta Materialia
  209, 116810, https://doi.org/10.1016/j.actamat.2021.116810.

**Compare scans within a series, not across the PIL/OIL divide.** The two
methods differ in more than temperature. The OIL samples were medium-grained
(~550 µm) and mapped at a 30 µm EBSD step. The PIL samples were fine-grained
(~300 µm) and mapped at 5 µm (Fan et al. 2021, §2.1–2.2). Any length scale
measured on the maps, such as a Rips edge length, therefore means different
things in the two families.

### Baselines (strain 0)

`--series` also fetches one undeformed sample per family into the same
directory, so every series can be compared against its starting material:

| Family | Baseline scan | Grid |
|---|---|---|
| PIL, fine-grained | undeformed_fine-grained | 5472 × 1821 at 5 µm |
| OIL, medium-grained | Undeformed_medium-grained | 715 × 811 at 30 µm |

The figshare record names them as the undeformed fine- and medium-grained
samples. They are matched to the families by grain-size class and EBSD step,
and both agree. A third undeformed sample, `undeformed_fine-grained_Vaughan`,
is published only in AZtec's binary `.cpr`/`.crc` format, which `evie.ebsd`
does not read.

## What this data is

Synthetic polycrystalline pure water ice, deformed at high homologous
temperatures. Oxford/HKL Channel Text File (`.ctf`) format from an AZtec system.
Phase is **ice Ih**, point group **`6/mmm`** — hexagonal, so this exercises the
**non-cubic** crystal-symmetry path rather than the more common cubic case.

Note the whole published set is `.ctf` plus Aztec `.cpr`/`.crc`; there is **no
`.ang`**, and the scans are on **square** grids. EDAX `.ang` support and
hexagonal *grid* handling therefore remain unvalidated against real data.

## Two things worth knowing before trusting a number

**1. These files carry a vendor grain segmentation.** The 9th column is
`grainId`, written by AZtec — an independent reference we can check against
without MTEX. On `Undeformed_medium-grained.ctf` our reconstruction finds 1172
grains against AZtec's 1087, with pixel purity 0.986 (ours→vendor) and 0.953
(vendor→ours). That is the scientific-equivalence evidence for the modality.

**2. That same column is a trap.** The standard `.ctf` layout puts `MAD` in slot
9, so `orix` reports these integer grain labels *as* `MAD`. A `ci_floor` set
against them would silently filter on grain IDs and look like it worked.
`load_ebsd` cross-checks the header's own column names and exposes the column as
`vendor_grain_id` instead — a reference, never an input.

## Reference frame

The dataset's own MTEX snippet declares
`crystalSymmetry('6/mmm', [4.5113 4.5113 7.3463], 'X||a*', 'Y||b', 'Z||c*')` and
does **not** call `convertSpatial2EulerReferenceFrame`. The `a` vs `a*` choice is
a 30° rotation about **c**, which lies in the normaliser of `6/mmm` and so cannot
change the misorientation reduction. Grain reconstruction is therefore unaffected;
**absolute** orientations remain convention-dependent. That argument is specific
to `6/mmm` and does not generalise to lower-symmetry phases.

## Running it

```bash
pip install -e "python/[ebsd]"      # optional extra: orix
python -m evie.gui                  # dashboard; pick "ice_ebsd"
```

Opt-in tests against a real file:

```bash
EVIE_EBSD_FIXTURE=data/ice_ebsd/undeformed/Undeformed_medium-grained.ctf \
  pytest python/tests/test_ebsd_real_file.py
```

The EBSD modality is described in
[`docs/python-components.md`](../../docs/python-components.md).
