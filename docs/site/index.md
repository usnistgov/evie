# evie

**Ensemble Visualization and Imaging Environment (EVIE)**: separable shape
tensors and topological data analysis for imaging data.

evie quantifies **shape** and **texture** in collections of curves: the
boundaries of segmented objects in an image, grain boundaries in an electron
back-scatter diffraction scan, or curve ensembles you already have. It
represents each shape as a point on a product of Riemannian manifolds,
Gr(*d*, *n*) for undulation and SPD(*d*) for anisotropic scaling, so that "how
different are these two populations of shapes?" becomes a question with a
geometric answer and a statistical test.

The same pipeline is implemented twice, in **Python** and in **MATLAB/Octave**.
Neither is a wrapper around the other, and tests check that the two give the
same results. The reference shows each Python function beside its MATLAB twin.

{doc}`getting-started`
: Install the Python package, or clone the repository for MATLAB, the
  examples and the demo data.

{doc}`tutorials/index`
: Seven notebooks, from segmentation to the two-sample test, with their
  figures.

{doc}`howto/index`
: One small script per processing step of both workflows, each in Python and
  in MATLAB, and how to check that everything works.

{doc}`explanation/index`
: How the pipeline works, and the conventions the results depend on.

{doc}`reference/index`
: Every public function and class, one page per package, each with its MATLAB
  twin.

{doc}`glossary/index` and {doc}`parameters/index`
: The terms the methods use, and every parameter with its default.

{doc}`project/index`
: Citing evie, contributing, security, licenses and the changelog.

This site documents the libraries. The terminal interface and the web
dashboard have their own guide,
[`python/evie/README.md`](https://github.com/usnistgov/evie/blob/main/python/evie/README.md).

```{toctree}
:hidden:

getting-started
tutorials/index
howto/index
explanation/index
reference/index
glossary/index
parameters/index
project/index
```
