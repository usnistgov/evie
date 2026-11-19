"""
Curve ensembles as an input modality.

The pipeline could always *compute* shapes; it could not *accept* them. These
cover the two formats and the dispatch that routes to them.

**Closure is the whole difficulty**, and the two formats differ on purpose:
CSV infers it from geometry, NPZ requires it stated. Geometry cannot
distinguish a closed polygon missing its seam point from a genuine arc, so a
producer who knows must be able to say so -- and a closed/open mix cannot share
a coordinate chart at all, because the intrinsic mean across that boundary is
not a meaningful object.

Author: Claude Code
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from evie.curve_io import (
    CURVE_EXTS,
    PACKED_FORMAT,
    CurveEnsemble,
    CurveFormatError,
    infer_closure,
    read_curve_csv,
    read_curves_npz,
    split_by_closure,
    write_curves_npz,
)


def _closed(n=30, r=1.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.column_stack([r * np.cos(t), r * np.sin(t)])
    return np.vstack([pts, pts[0:1]])          # raw seam point


def _open(n=25):
    t = np.linspace(0, np.pi, n)
    return np.column_stack([np.cos(t), np.sin(t)])


class TestCsv:
    def test_closure_is_inferred(self, tmp_path):
        for name, arr, want in (("c.csv", _closed(), True),
                                ("o.csv", _open(), False)):
            p = tmp_path / name
            np.savetxt(p, arr, delimiter=",")
            pts, closed = read_curve_csv(p)
            assert len(pts) == len(arr)
            assert closed is want

    def test_a_closed_polygon_without_its_seam_reads_as_open(self, tmp_path):
        """Correct, not a bug. We genuinely cannot tell it from an arc --
        which is exactly why the packed format requires the flag."""
        p = tmp_path / "noseam.csv"
        np.savetxt(p, _closed()[:-1], delimiter=",")
        assert read_curve_csv(p)[1] is False

    def test_header_row_is_tolerated(self, tmp_path):
        p = tmp_path / "h.csv"
        with open(p, "w") as f:
            f.write("x,y\n")
            np.savetxt(f, _closed(), delimiter=",")
        pts, closed = read_curve_csv(p)
        assert len(pts) == 31 and closed

    def test_too_few_points_is_refused(self, tmp_path):
        p = tmp_path / "t.csv"
        np.savetxt(p, np.array([[0.0, 0.0], [1.0, 1.0]]), delimiter=",")
        with pytest.raises(CurveFormatError, match="not a curve"):
            read_curve_csv(p)

    def test_one_column_is_refused(self, tmp_path):
        p = tmp_path / "one.csv"
        np.savetxt(p, np.arange(10.0), delimiter=",")
        with pytest.raises(CurveFormatError, match="at least 2 columns"):
            read_curve_csv(p)


class TestPacked:
    def test_round_trip_is_exact(self, tmp_path):
        p = tmp_path / "e.npz"
        curves = [_closed(), _open(), _closed(40, 2.0)]
        flags = [True, False, True]
        write_curves_npz(p, curves, flags, labels=["a", "a", "b"])
        ens = read_curves_npz(p)
        assert len(ens) == 3
        for got, want in zip(ens.curves, curves):
            assert np.array_equal(got, want)
        assert list(ens.closed) == flags
        assert ens.labels == ["a", "a", "b"]

    def test_the_stored_flag_is_authoritative(self, tmp_path):
        """A closed polygon written without its seam is still closed if the
        file says so. That is the entire reason this format exists."""
        p = tmp_path / "f.npz"
        write_curves_npz(p, [_closed()[:-1]], [True])
        ens = read_curves_npz(p)
        assert ens.closed[0]
        assert not infer_closure(ens.curves[0])     # geometry disagrees

    def test_closure_flags_are_required(self, tmp_path):
        with pytest.raises(ValueError, match="one flag per curve"):
            write_curves_npz(tmp_path / "x.npz", [_closed()], [])

    def test_a_generic_npz_is_refused(self, tmp_path):
        """.npz is a container, not a format. Refuse what we do not recognize
        rather than guessing at someone's unrelated arrays."""
        p = tmp_path / "junk.npz"
        np.savez(p, foo=np.arange(5), bar=np.eye(3))
        with pytest.raises(CurveFormatError, match="not an evie curve ensemble"):
            read_curves_npz(p)

    def test_never_unpickles(self, tmp_path):
        """Reading a pickled array executes arbitrary code, so the format is
        flat points + offsets and reads with allow_pickle=False. This asserts
        no object arrays are written."""
        p = tmp_path / "e.npz"
        write_curves_npz(p, [_closed(), _open()], [True, False])
        with np.load(p, allow_pickle=False) as z:     # must not raise
            assert str(z["format"]) == PACKED_FORMAT
            assert z["xy"].dtype == np.float64
            assert z["offsets"].dtype == np.int64

    def test_degenerate_curves_warn_on_read(self, tmp_path):
        """Real segment data contains them -- a wall can be one scan step --
        and they are fatal in SRQD, so say so at the door."""
        p = tmp_path / "d.npz"
        write_curves_npz(p, [_closed(), np.array([[0.0, 0.0], [1.0, 1.0]])],
                         [True, False])
        with pytest.warns(UserWarning, match="fewer than 3 points"):
            ens = read_curves_npz(p)
        assert len(ens.subset([len(c) >= 3 for c in ens.curves])) == 1

    def test_ragged_lengths_survive(self, tmp_path):
        p = tmp_path / "r.npz"
        curves = [_closed(n) for n in (10, 40, 7, 100)]
        write_curves_npz(p, curves, [True] * 4)
        ens = read_curves_npz(p)
        assert [len(c) for c in ens.curves] == [11, 41, 8, 101]


class TestMatlabTwin:
    """The .mat packed form -- same layout, so an ensemble crosses between the languages.

    MATLAB does not read .npz (unzipping and parsing .npy from Octave is a
    liability nobody needs), so .mat is the exchange format and Python reads
    and writes it too. The full parity test is
    ``matlab/Img_Seg/check_curve_io_parity.m`` plus
    ``scripts/gen_curve_io_fixture.py --verify``; these cover the Python half.
    """

    def test_mat_round_trip_is_exact(self, tmp_path):
        from evie.curve_io import read_curves_mat, write_curves_mat
        p = tmp_path / "e.mat"
        curves = [_closed(), _open(), _closed(40, 2.0)]
        flags = [True, False, True]
        write_curves_mat(p, curves, flags, labels=["A", "A", "B"])
        ens = read_curves_mat(p)
        assert len(ens) == 3
        for got, want in zip(ens.curves, curves):
            assert np.allclose(got, want, atol=1e-12)
        assert list(ens.closed) == flags
        assert ens.labels == ["A", "A", "B"]

    def test_offsets_are_zero_based_on_disk(self, tmp_path):
        """The sharpest trap between the languages.

        MATLAB adds the 1 when slicing. If either side stored 1-based offsets
        the same file would mean two different things -- every curve shifted
        by one point, silently, with no error anywhere.
        """
        from scipy.io import loadmat
        from evie.curve_io import write_curves_mat
        p = tmp_path / "o.mat"
        write_curves_mat(p, [_closed(10), _closed(20)], [True, True])
        offsets = loadmat(str(p), squeeze_me=True)["offsets"].ravel()
        assert offsets[0] == 0
        assert list(offsets) == [0, 11, 32]

    def test_npz_and_mat_agree(self, tmp_path):
        from evie.curve_io import (read_curves_mat, read_curves_npz,
                                 write_curves_mat, write_curves_npz)
        curves = [_closed(), _open(), _closed(15)]
        flags = [True, False, True]
        write_curves_npz(tmp_path / "a.npz", curves, flags, labels=["x"] * 3)
        write_curves_mat(tmp_path / "a.mat", curves, flags, labels=["x"] * 3)
        a, b = read_curves_npz(tmp_path / "a.npz"), read_curves_mat(tmp_path / "a.mat")
        assert list(a.closed) == list(b.closed)
        assert a.labels == b.labels
        for x, y in zip(a.curves, b.curves):
            assert np.allclose(x, y, atol=1e-12)

    def test_a_generic_mat_is_refused(self, tmp_path):
        from scipy.io import savemat
        from evie.curve_io import read_curves_mat
        p = tmp_path / "g.mat"
        savemat(str(p), {"foo": np.arange(5.0)})
        with pytest.raises(CurveFormatError, match="not an evie curve ensemble"):
            read_curves_mat(p)

    def test_a_generic_mat_is_not_discovered_as_input(self, tmp_path):
        """It must be invisible to discovery, not merely refused on read --
        this project writes plenty of unrelated .mat files."""
        from scipy.io import savemat
        from evie.img_seg.image_io import _is_curve_file
        p = tmp_path / "workspace.mat"
        savemat(str(p), {"results": np.eye(4)})
        assert not _is_curve_file(p)


class TestGis:
    """Shapefiles / GeoJSON as curve ensembles.

    A polygon **is** a closed curve, so a geospatial vector file is already an
    ensemble of shapes. Closure comes from the geometry *type* here, which is
    stronger evidence than coordinates: a ring is closed by definition, so this
    is knowledge rather than the inference CSV has to fall back on.

    Skipped without the [gis] extra, like the orix and gudhi suites.
    """

    @staticmethod
    def _ring(cx=0.0, cy=0.0, r=1.0, n=40):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in t]

    @pytest.fixture
    def gis(self):
        pytest.importorskip("geopandas", reason="[gis] extra not installed")
        pytest.importorskip("shapely", reason="[gis] extra not installed")
        import geopandas as gpd
        from shapely.geometry import LineString, MultiPolygon, Polygon
        return gpd, Polygon, LineString, MultiPolygon

    def _write(self, gis, tmp_path, name="f.geojson", crs="EPSG:3857"):
        gpd, Polygon, LineString, _ = gis
        gdf = gpd.GeoDataFrame({
            "LABEL": ["a", "a", "b"],
            "geometry": [
                Polygon(self._ring()),
                Polygon(self._ring(5, 0, 2), [self._ring(5, 0, 0.5)]),
                LineString([(0, 0), (1, 2), (3, 1), (5, 4)]),
            ],
        }, crs=crs)
        p = tmp_path / name
        gdf.to_file(p, driver="GeoJSON")
        return p

    def test_polygons_closed_linestrings_inferred(self, gis, tmp_path):
        from evie.curve_io import read_curves_gis
        ens = read_curves_gis(self._write(gis, tmp_path))
        assert len(ens) == 3
        assert list(ens.closed) == [True, True, False]

    def test_label_field_is_picked_up(self, gis, tmp_path):
        from evie.curve_io import read_curves_gis
        ens = read_curves_gis(self._write(gis, tmp_path))
        assert ens.labels == ["a", "a", "b"]

    def test_source_records_ring_versus_line(self, gis, tmp_path):
        """Provenance worth keeping: closure was decided differently for each."""
        from evie.curve_io import read_curves_gis
        ens = read_curves_gis(self._write(gis, tmp_path))
        assert ens.source[0].endswith(":ring")
        assert ens.source[2].endswith(":line")

    def test_holes_are_opt_in(self, gis, tmp_path):
        """A hole is a distinct shape from the polygon containing it."""
        from evie.curve_io import read_curves_gis
        p = self._write(gis, tmp_path)
        assert len(read_curves_gis(p)) == 3
        assert len(read_curves_gis(p, include_holes=True)) == 4

    def test_multipolygon_becomes_several_curves(self, gis, tmp_path):
        from evie.curve_io import read_curves_gis
        gpd, Polygon, _, MultiPolygon = gis
        gdf = gpd.GeoDataFrame({"name": ["m"], "geometry": [
            MultiPolygon([Polygon(self._ring()), Polygon(self._ring(4))])]},
            crs="EPSG:3857")
        p = tmp_path / "m.geojson"
        gdf.to_file(p, driver="GeoJSON")
        ens = read_curves_gis(p)
        assert len(ens) == 2 and ens.closed.all()

    def test_geographic_crs_warns(self, gis, tmp_path):
        """Degrees are not a metric space. A degree of longitude is ~111 km at
        the equator and ~0 at the poles, so an SST on lat/lon is fitted to the
        projection as much as to the shape."""
        from evie.curve_io import GeographicCRSWarning, read_curves_gis
        p = self._write(gis, tmp_path, name="ll.geojson", crs="EPSG:4326")
        with pytest.warns(GeographicCRSWarning, match="geographic"):
            read_curves_gis(p)

    def test_projected_crs_does_not_warn(self, gis, tmp_path):
        from evie.curve_io import GeographicCRSWarning, read_curves_gis
        p = self._write(gis, tmp_path)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            read_curves_gis(p)
        assert not [w for w in caught
                    if issubclass(w.category, GeographicCRSWarning)]

    def test_dispatch_routes_a_shapefile(self, gis, tmp_path):
        """A shapefile holds ONE geometry type, so polygons only -- a .shp can
        never be a mixed-closure ensemble by itself; GeoJSON can."""
        from evie.img_seg import SegParams, import_and_segment
        gpd, Polygon, _, _ = gis
        gdf = gpd.GeoDataFrame({"LABEL": ["a", "b"], "geometry": [
            Polygon(self._ring()), Polygon(self._ring(4))]}, crs="EPSG:3857")
        gdf.to_file(tmp_path / "outlook.shp")
        bnd, labels, info, meta = import_and_segment(
            tmp_path, SegParams(), return_meta=True)
        assert len(bnd) == 2
        assert info[0].method_used == "curves"
        assert meta.closed.all()

    def test_gis_extensions_are_claimed_on_extension(self):
        """Unlike .npz/.mat, a .shp is not plausibly anything but geometry, so
        discovery claims it without importing geopandas."""
        from evie.img_seg.image_io import _is_curve_file
        assert _is_curve_file(Path("nowhere/x.shp"))
        assert _is_curve_file(Path("nowhere/x.geojson"))


class TestSplitByClosure:
    def test_partitions_and_each_part_is_homogeneous(self):
        ens = CurveEnsemble(
            curves=[_closed(), _open(), _closed(), _open(), _open()],
            labels=["a"] * 5,
            closed=np.array([True, False, True, False, False]),
        )
        assert ens.is_mixed
        parts = split_by_closure(ens)
        assert len(parts["closed"]) == 2 and len(parts["open"]) == 3
        assert parts["closed"].closed.all()
        assert not parts["open"].closed.any()

    def test_a_homogeneous_ensemble_yields_one_part(self):
        ens = CurveEnsemble(curves=[_closed()] * 3, labels=["a"] * 3,
                            closed=np.ones(3, dtype=bool))
        assert not ens.is_mixed
        assert set(split_by_closure(ens)) == {"closed"}


class TestDispatch:
    def test_extension_sets_agree(self):
        """_CURVE_EXTS is duplicated in img_seg to avoid an import cycle, the
        same arrangement as _EBSD_EXTS. Pin them together."""
        from evie.img_seg.image_io import _CURVE_EXTS
        assert set(_CURVE_EXTS) == set(CURVE_EXTS)

    def test_a_csv_directory_routes_to_curves(self, tmp_path):
        from evie.img_seg import SegParams, import_and_segment
        for i in range(3):
            np.savetxt(tmp_path / f"c{i}.csv", _closed(), delimiter=",")
        bnd, labels, info = import_and_segment(tmp_path, SegParams())
        assert len(bnd) == 3
        assert info[0].method_used == "curves"

    def test_mixed_without_meta_is_refused(self, tmp_path):
        """The caller would have no way to learn closure, would hit srqd's
        default stype='periodic', and every open curve would be silently
        closed. Refusing is the only honest option."""
        from evie.img_seg import SegParams, import_and_segment
        from evie.img_seg.image_io import MixedModalityError
        np.savetxt(tmp_path / "c.csv", _closed(), delimiter=",")
        np.savetxt(tmp_path / "o.csv", _open(), delimiter=",")
        with pytest.raises(MixedModalityError, match="mixed"):
            import_and_segment(tmp_path, SegParams())

    def test_mixed_with_meta_returns_the_flags(self, tmp_path):
        from evie.img_seg import SegParams, import_and_segment
        np.savetxt(tmp_path / "c.csv", _closed(), delimiter=",")
        np.savetxt(tmp_path / "o.csv", _open(), delimiter=",")
        bnd, labels, info, meta = import_and_segment(
            tmp_path, SegParams(), return_meta=True)
        assert meta.closed is not None
        assert sorted(meta.closed.tolist()) == [False, True]

    def test_packed_file_labels_survive(self, tmp_path):
        """One .npz can carry both groups of a two-sample test."""
        from evie.img_seg import SegParams, import_and_segment
        write_curves_npz(tmp_path / "e.npz", [_closed()] * 4, [True] * 4,
                         labels=["A", "A", "B", "B"])
        bnd, labels, info = import_and_segment(tmp_path, SegParams())
        assert sorted(set(labels)) == ["A", "B"]

    def test_curves_mixed_with_images_is_refused(self, tmp_path):
        from PIL import Image
        from evie.img_seg import SegParams, import_and_segment
        from evie.img_seg.image_io import MixedModalityError
        np.savetxt(tmp_path / "a.csv", _closed(), delimiter=",")
        Image.fromarray(np.zeros((20, 20), np.uint8)).save(tmp_path / "b.png")
        with pytest.raises(MixedModalityError, match="mixes modalities"):
            import_and_segment(tmp_path, SegParams())

    def test_image_input_still_carries_no_closure_flag(self, tmp_path):
        """closed stays None for the modalities where every boundary is closed
        by construction -- the flag would be noise."""
        from PIL import Image
        from evie.img_seg import SegParams, import_and_segment
        a = np.zeros((60, 60), np.uint8)
        a[20:40, 20:40] = 255
        Image.fromarray(a).save(tmp_path / "i.png")
        _, _, _, meta = import_and_segment(
            tmp_path, SegParams(scale=1.0, min_arc=5.0), return_meta=True)
        assert meta.closed is None
