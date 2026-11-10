"""
Opt-in validation against a real, published EBSD file.

**Skipped unless the data is present.**  The reference dataset is 26-486 MB per
file and the repository already has a large-file problem on ``tda``, so nothing
here is committed.  To run these:

    # CC BY 4.0, Fan et al. (2020), doi:10.6084/m9.figshare.13456550
    curl -L -o Undeformed_medium-grained.ctf \
        https://ndownloader.figshare.com/files/25843976
    EVIE_EBSD_FIXTURE=/path/to/Undeformed_medium-grained.ctf pytest tests/test_ebsd_real_file.py

Why this file: it is the smallest ``.ctf`` in the set (26 MB), it is hexagonal
ice Ih (``6/mmm``) so it exercises the **non-cubic** symmetry path on real data,
and it carries a ``grainId`` column written by AZtec -- a vendor grain
segmentation we can compare against **without MTEX**, which is the only
independent reference available on an Octave-only machine.
"""

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("orix", reason="needs the optional [ebsd] extra")

from evie.ebsd import EBSDParams, load_ebsd, reconstruct_grains  # noqa: E402

FIXTURE = os.environ.get("EVIE_EBSD_FIXTURE", "")
pytestmark = pytest.mark.skipif(
    not FIXTURE or not Path(FIXTURE).is_file(),
    reason="set EVIE_EBSD_FIXTURE to a real .ctf/.ang file to run these",
)


@pytest.fixture(scope="module")
def omap():
    return load_ebsd(FIXTURE)


@pytest.fixture(scope="module")
def grains(omap):
    return reconstruct_grains(
        omap,
        EBSDParams(misorientation_threshold=10.0, min_pixels=10, keep_border=True),
    )


class TestRealFileLoad:

    def test_header_geometry_is_recovered(self, omap):
        assert omap.shape[0] > 0 and omap.shape[1] > 0
        assert omap.step[0] > 0 and omap.step[1] > 0
        assert omap.grid in ("square", "hex")

    def test_point_group_is_read_from_the_header(self, omap):
        """Ice Ih is 6/mmm.

        Regression guard: ``xmap.phases`` iterates as ``(id, Phase)`` **tuples**,
        not Phase objects.  Getting that wrong produced an empty symmetry map,
        and the failure only surfaced much later as a confusing "no point group
        recorded" from deep inside reconstruction.
        """
        assert omap.phase_symmetry, "no phase point group was read from the header"
        assert all(isinstance(v, str) and v for v in omap.phase_symmetry.values())

    def test_partial_indexing_is_represented(self, omap):
        """Real scans are not fully indexed; non-indexed points must be marked."""
        frac = omap.indexed.mean()
        assert 0.0 < frac < 1.0

    def test_quality_column_is_not_taken_on_trust(self, omap):
        """A column named `grainId` must never be accepted as a quality metric.

        orix maps .ctf columns *positionally* against the standard layout
        (Phase X Y Bands Error Euler1-3 MAD BC BS).  This dataset writes
        `grainId` in slot 9, which orix reports as "MAD" -- values are integer
        grain labels in the thousands, so a `ci_floor` would have silently
        filtered on grain IDs and looked like it worked.
        """
        if omap.ci is not None:
            ci = omap.ci[omap.indexed]
            assert not np.all(ci == np.round(ci)) or ci.max() < 100, (
                "the 'quality' column looks like integer labels, not MAD/CI"
            )


class TestVendorAgreement:
    """Scientific equivalence against the acquisition software's own grains."""

    def test_vendor_segmentation_is_exposed(self, omap):
        if omap.vendor_grain_id is None:
            pytest.skip("this file carries no grainId column")
        assert omap.vendor_grain_id.shape == omap.shape

    def test_grain_count_is_the_same_order(self, omap, grains):
        if omap.vendor_grain_id is None:
            pytest.skip("this file carries no grainId column")
        vendor_n = len(np.unique(omap.vendor_grain_id[omap.vendor_grain_id > 0]))
        assert 0.5 * vendor_n <= grains.n_grains <= 2.0 * vendor_n, (
            f"we found {grains.n_grains} grains against the vendor's {vendor_n}"
        )

    def test_pixelwise_agreement_is_high(self, omap, grains):
        """Purity: how much of each grain lands in a single grain of the other.

        This is the honest gate -- decision 3 asks for *scientific equivalence*,
        not identical output.  The vendor used its own threshold, minimum size
        and border handling, so exact agreement is neither expected nor wanted.
        Measured 2026-08-13 on Undeformed_medium-grained.ctf: 0.986 / 0.953.
        """
        if omap.vendor_grain_id is None:
            pytest.skip("this file carries no grainId column")

        ours, theirs = grains.grain_id, omap.vendor_grain_id
        both = (ours > 0) & (theirs > 0)
        assert both.sum() > 1000, "too few co-assigned pixels to compare"

        a, b = ours[both], theirs[both]
        # Contingency maxima via a single sparse pass -- no Python loop over pixels.
        from scipy.sparse import coo_matrix
        cont = coo_matrix(
            (np.ones(a.size, dtype=np.int64), (a, b)),
            shape=(a.max() + 1, b.max() + 1),
        ).tocsr()
        purity_ours = cont.max(axis=1).toarray().sum() / a.size
        purity_theirs = cont.max(axis=0).toarray().sum() / a.size

        assert purity_ours > 0.85, f"ours->vendor purity only {purity_ours:.3f}"
        assert purity_theirs > 0.85, f"vendor->ours purity only {purity_theirs:.3f}"


class TestRealFilePipeline:

    def test_boundaries_feed_srqd(self, grains):
        """The architectural claim, on real data rather than a fixture."""
        from evie.ebsd import grain_boundaries
        from evie.img_seg import SegParams
        from evie.planar_curves import srqd

        biggest = sorted(grains.sizes, key=grains.sizes.get, reverse=True)[:8]
        curves = grain_boundaries(
            grains, SegParams(scale=2.0, min_arc=20.0), labels=biggest
        )
        assert len(curves) >= 3
        sst = srqd(curves[:8], n_re=120, stype="periodic")
        assert sst.Xstnd.shape[0] == 120
        assert np.isfinite(sst.Xstnd).all()
