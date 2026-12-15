# Reviewing evie

A route through this repository for anyone evaluating it: read first, then
run, then check. Each step stands on its own, so stop wherever you have what you
need.

---

## 1. Read the tutorials — nothing to install

The seven tutorial notebooks are on the documentation site, with every figure:
**<https://usnistgov.github.io/evie/tutorials/>**.

Read them in order — segmentation, SRQD, Grassmannian PGA, reconstruction, the
full pipeline, MMD testing, the TDA bifiltration. Each builds on the one before.
The same site has a worked example for each processing step, in Python and in
MATLAB, and the API reference, every Python function beside its MATLAB twin.

Two things to know while reading:

- **The pages show stored results; they were not re-run to produce the docs.** The
  figures are curated, and several were computed from datasets that are not
  redistributed here. The `.ipynb` files in `python/notebooks/` have their
  outputs stripped to keep the clone small; run them yourself with
  `pip install -e "python/[notebooks]"` if you want to reproduce a figure.
- **What the site loads from elsewhere:** NIST's stylesheet and the federal
  Digital Analytics Program script, as NIST's public sites do, and MathJax,
  pinned to an exact version, to typeset a handful of expressions in
  notebook 06.

To read offline, build the site from a clone: `pip install -e
"python/[docs]"`, then `python -m sphinx -b html docs/site _site`, and open
`_site/index.html`.

## 2. Run it

evie needs **Python 3.11 or newer**; the `notebooks` and `docs` extras need
3.11.5 or newer. Install into a **fresh** virtual environment. A venv you have
used before can hold packages this project never asked for, which hides a
missing dependency.

```bash
python3 --version                  # must print 3.11 or newer
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e "python/[gui,test]"
```

If `python3` is older, use a newer interpreter (for example
`python3.12 -m venv .venv`). Upgrading pip first matters on older systems: pip
before 25.1 checks the Python version only after downloading every other
dependency.

Then try the three entry points:

```bash
python -m evie                     # interactive terminal UI; point it at data/sun
python -m evie.gui                 # local web dashboard (127.0.0.1 only)
evie-mmd-g2image                   # a two-sample comparison on data/sun_temporal
```

Both interfaces carry their own documentation. In the dashboard, type `help`
in the terminal pane, or click any setting's name in the run form; in the
terminal UI, use the `[?]` menu. The same pages are available from the command
line as `python -m evie --help-topic <topic>`.

[`README.md`](README.md) walks through each, and
[`python/evie/README.md`](python/evie/README.md) is the detailed user guide.
[`examples/README.md`](examples/README.md) has one worked example per
processing step, in both Python and MATLAB/Octave.

## 3. Check it

[`examples/VERIFYING.md`](examples/VERIFYING.md) is the checklist: the test
suite, the worked examples, the parity tests, and — as important
— **what those checks do not cover**. Its first section is three commands and
about three minutes.

## 4. Where to look closely

These are the places where a design decision is deliberate and a reasonable
reviewer might otherwise read it as a defect:

| Topic | Where it is argued |
|---|---|
| Closed and open curves are never averaged together | [`README.md`](README.md#how-it-works), [`docs/reparameterization.md`](docs/reparameterization.md) |
| The distance from the mean depends on the chosen rank *r*; the cut-locus test does not | [`README.md`](README.md#how-it-works) |
| Packed curve files are flat arrays, never pickled objects | [`README.md`](README.md#input-formats) |
| MMD scaling, p-values, and why p-values are not compared between the languages by default | [`docs/mmd-conventions.md`](docs/mmd-conventions.md) |
| Python-only features and why they have no MATLAB twin | [`docs/modules.md`](docs/modules.md) |
| The dashboard's network posture, and the absence of any embedded AI agent | [`SECURITY.md`](SECURITY.md) |

## 5. Comments

Open an issue on this repository for anything you find — a defect, an unclear
passage, a claim you could not verify. For a **security** issue, follow
[`SECURITY.md`](SECURITY.md) instead of opening an issue.
