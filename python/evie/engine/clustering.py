"""Clustering methods available to the dashboard, as a registry.

A method is a :class:`ClusterMethod` record — a label, a callable, and the
theory text the UI shows — so adding one means adding an entry here rather
than editing the store.

**What the caveat field is for.**  A
tangent space *is* a Euclidean space — we have flattened the manifold, and
Euclidean methods on normal coordinates are not violating anything.  More
precisely, the log map at the Karcher mean is a **radial isometry**: ``‖v‖``
equals the geodesic distance from the mean *exactly* (Gauss lemma).

**The isometry applies to the full log map, not to a truncated coordinate
vector** (clarified 2026-08-26).  ``gr_coords = U_r.T @ Delta`` keeps only the
``r`` retained principal directions, so ``‖gr_coords‖`` — and hence ``dGr`` — is
a radius **in
the rank-r PGA model**, which coincides with the manifold distance only at full
rank.

That is the intended convention, not a shortfall.  Choosing ``r`` *is* the claim
that the retained modes carry the structure; a radius that ignored the choice
would charge every sample for modes PGA judged negligible, and would not move
when you changed ``r``, which is precisely what a model radius should do.
``dSPD`` is the same convention on the other factor — ``sst_tPCA`` runs
``SPD_PGA`` at the full ``d(d+1)/2`` deliberately, because a 3-dimensional
tangent space has no nuisance modes to drop — so both axes of ``dProd`` are
radii in their own retained model.

The manifold distance is a *different* quantity, wanted for a different
question: whether a shape lies inside the region where this model is valid at
all (the cut locus).  ``Gr_PGA`` returns it as ``.dist``.  That test must not
depend on ``r``, since pruning changes the surviving population, hence the
mean, hence the basis, hence ``gr_coords`` itself.

What flattening does cost is **non-radial** structure: separation *between* two
points that are not radially related, and angles, are distorted increasingly
with distance from the base point.  So the rule is about the scope of the
claim, not the legitimacy of the method — conclusions drawn here are **local**
(relative to the mean, inside the convexity radius π/4; see ``Gr_PGA``) and
should not be restated as global statements about the manifold.

This is also why ``radial`` exists below: nested annuli use only the coordinate
the log map preserves exactly, so it is the geometrically natural clustering
over normal coordinates rather than merely a permissible one.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np


@dataclass(frozen=True)
class ClusterMethod:
    """One clustering method: how to run it, and what it assumes."""
    key: str
    label: str
    #: (features (N, d), k) -> 1-based integer labels of length N
    fn: Callable[[np.ndarray, int], np.ndarray]
    #: What the method does, in a sentence or two.
    theory: str
    #: When it is the right choice.
    use_when: str
    #: The method's own assumptions, and the scope its conclusions support.
    caveat: str
    #: False when k is an outcome rather than an input (e.g. density methods).
    takes_k: bool = True
    #: True when the method's own label order is meaningful (radial shells),
    #: so the store must NOT relabel by cluster size.
    ordered: bool = False


def _linkage(method: str):
    def run(data: np.ndarray, k: int) -> np.ndarray:
        from scipy.cluster.hierarchy import linkage, fcluster
        Z = linkage(data, method=method)
        return fcluster(Z, t=k, criterion="maxclust")
    return run


def _radial_annuli(data: np.ndarray, k: int) -> np.ndarray:
    """Nested annuli: cluster on the radial coordinate alone.

    ``rho = ‖feature‖`` is the one quantity the log map preserves exactly, so
    partitioning it is the geometrically natural grouping over normal
    coordinates — concentric shells of "how far from the mean shape".  For the
    scalar bases (``dGr``/``dSPD``) this is simply the distance itself.

    1-D k-means is used rather than equal-width or quantile bins so the shell
    boundaries follow the actual density (a gap in the radius distribution
    becomes a boundary).  In one dimension k-means cells are always contiguous
    intervals, so the result really is nested annuli.  Labels are returned
    ordered **inner to outer**, which is why this method sets ``ordered=True``.
    """
    from scipy.cluster.vq import kmeans2
    arr = np.atleast_2d(np.asarray(data, dtype=float))
    if arr.shape[0] != len(arr) or arr.ndim == 1:      # defensive
        arr = arr.reshape(len(np.asarray(data)), -1)
    rho = np.linalg.norm(arr, axis=1)
    cent, lab = kmeans2(rho[:, None], k, minit="++", seed=0, missing="warn")
    # relabel by center radius so 0 = innermost shell
    order = np.argsort(np.asarray(cent).ravel())
    remap = {int(c): i for i, c in enumerate(order)}
    return np.array([remap[int(x)] + 1 for x in lab], dtype=int)


def _kmeans(data: np.ndarray, k: int) -> np.ndarray:
    # scipy rather than sklearn: already a dependency, and the extra
    # machinery sklearn brings is not needed for k centroids.
    from scipy.cluster.vq import kmeans2
    # 'points' init + a fixed seed keeps repeat views of one run stable;
    # 'minit=++' can still land differently between calls.
    _, lab = kmeans2(data, k, minit="++", seed=0, missing="warn")
    return np.asarray(lab, dtype=int) + 1


_METHODS: Dict[str, ClusterMethod] = {
    "radial": ClusterMethod(
        key="radial", label="radial annuli", fn=_radial_annuli, ordered=True,
        theory=(
            "Groups shapes by their <i>distance from the mean shape</i> alone, "
            "splitting the radius into k concentric shells with 1-D k-means so "
            "boundaries follow gaps in the distribution. Clusters are numbered "
            "inner to outer."),
        use_when=(
            "You want to stratify an ensemble by how far it departs from the "
            "mean — the typical core, the intermediate band, the outliers — "
            "rather than find modes in a scatter."),
        caveat=(
            "Uses only the radius, so two shapes that differ in <i>kind</i> but "
            "sit at the same distance land in the same shell. That is a "
            "deliberate trade: the radius is the coordinate the log map "
            "preserves exactly, so this is the one grouping here that involves "
            "no flattening distortion at all."),
    ),
    "average": ClusterMethod(
        key="average", label="agglomerative · average", fn=_linkage("average"),
        theory=(
            "Hierarchical agglomerative clustering. Starts with every shape in "
            "its own cluster and repeatedly merges the two whose <i>average</i> "
            "pairwise distance is smallest, then cuts the resulting tree to "
            "leave k groups."),
        use_when=(
            "A sensible default. Makes no assumption about cluster shape or "
            "size and is stable against a few outliers."),
        caveat=(
            "Uses pairwise separation, which the flattening distorts away from "
            "the mean — so read the result as local structure relative to the "
            "mean, not as a global statement about the manifold."),
    ),
    "ward": ClusterMethod(
        key="ward", label="agglomerative · ward", fn=_linkage("ward"),
        theory=(
            "Agglomerative clustering that merges whichever pair increases "
            "total within-cluster variance the least — the hierarchical "
            "analogue of what k-means optimizes."),
        use_when=(
            "You expect compact, roughly equal-sized groups and want crisper "
            "boundaries than average linkage gives."),
        caveat=(
            "Actively prefers equal-sized clusters, so it will split one "
            "genuinely large population rather than report it. Minimizing "
            "variance is well defined on normal coordinates (a tangent space "
            "is Euclidean); it is less natural applied to raw geodesic "
            "distances as a feature."),
    ),
    "complete": ClusterMethod(
        key="complete", label="agglomerative · complete", fn=_linkage("complete"),
        theory=(
            "Agglomerative clustering that merges the pair whose <i>furthest</i> "
            "two members are closest, so every cluster has a bounded diameter."),
        use_when=(
            "You want tight, compact clusters and would rather over-split than "
            "chain two groups together."),
        caveat=(
            "Driven by the single worst pair, so one outlier can hold a merge "
            "back indefinitely."),
    ),
    "single": ClusterMethod(
        key="single", label="agglomerative · single", fn=_linkage("single"),
        theory=(
            "Agglomerative clustering that merges the pair whose <i>closest</i> "
            "two members are nearest — a nearest-neighbour chain."),
        use_when=(
            "Clusters are elongated or filamentary rather than blobs, e.g. a "
            "family of shapes deforming continuously along a path."),
        caveat=(
            "Prone to chaining: a thin bridge of intermediate shapes will fuse "
            "two otherwise distinct populations into one."),
    ),
    "kmeans": ClusterMethod(
        key="kmeans", label="k-means", fn=_kmeans,
        theory=(
            "Places k centroids and alternates between assigning each shape to "
            "its nearest centroid and recomputing the centroids, minimizing "
            "within-cluster squared distance."),
        use_when=(
            "Large ensembles where the agglomerative methods' pairwise-distance "
            "matrix becomes expensive."),
        caveat=(
            "Assumes isotropic, similarly-sized clusters. Centroids are "
            "arithmetic means in the chosen coordinates — legitimate in a "
            "tangent space, but note a centroid is a point in normal "
            "coordinates, not a Karcher mean of the shapes it covers. Seeded "
            "for reproducibility, though it can still settle in a local "
            "optimum."),
    ),
}


def available() -> List[ClusterMethod]:
    return list(_METHODS.values())


def get(key: str) -> ClusterMethod:
    k = str(key).lower()
    if k not in _METHODS:
        raise ValueError(
            f"unknown clustering method {key!r}; "
            f"available: {sorted(_METHODS)}")
    return _METHODS[k]
