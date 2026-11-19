"""A file is decoded only as a format evie reads, whatever its name says.

Pillow (images) and GDAL (GIS curve files) choose a decoder from a file's
content, not its name. Without a check, a file named ``scan.png`` holding EPS,
WebP or JPEG 2000 reached that decoder, and for EPS Pillow starts Ghostscript
where it is installed. A ``.geojson`` holding a GDAL VRT document made GDAL
open whatever path the document names. Both are refused now, before any
decoder runs. A real image with the wrong extension (a JPEG saved as ``.png``)
still opens, as it always has.
"""

import io
import subprocess

import numpy as np
import pytest
from PIL import Image

from evie.curve_io import CurveFormatError, read_curves_gis
from evie.img_seg.image_io import load_image
from evie.validation import validate_image_file

EPS = b"%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 8 8\n%%EndComments\nshowpage\n"


def _foreign_images():
    """Blank 8x8 images in formats evie does not read, plus an EPS."""
    out = {"EPS": EPS}
    for fmt in ("WEBP", "JPEG2000", "PCX", "SGI", "TGA", "ICNS"):
        buf = io.BytesIO()
        try:
            Image.new("RGB", (8, 8)).save(buf, format=fmt)
        except (OSError, KeyError, ValueError):   # a Pillow built without it
            continue
        out[fmt] = buf.getvalue()
    return out


FOREIGN = _foreign_images()


@pytest.mark.parametrize("fmt", sorted(FOREIGN))
def test_other_formats_named_png_are_refused_before_any_decoder(tmp_path, monkeypatch, fmt):
    path = tmp_path / "scan.png"
    path.write_bytes(FOREIGN[fmt])
    started = []
    for name in ("Popen", "run", "call", "check_call"):
        monkeypatch.setattr(subprocess, name, lambda *a, _n=name, **k: started.append(_n))
    with pytest.raises(ValueError, match="is not a PNG, JPEG, TIFF, BMP or GIF image"):
        validate_image_file(path)
    with pytest.raises(ValueError, match="is not a PNG, JPEG, TIFF, BMP or GIF image"):
        load_image(path)
    assert started == []          # for EPS: Ghostscript never started


def test_a_real_image_with_the_wrong_extension_still_opens(tmp_path):
    path = tmp_path / "photo.png"                      # a JPEG, misnamed
    Image.fromarray(np.full((8, 8), 200, np.uint8)).save(path, format="JPEG")
    assert validate_image_file(path) == 1
    assert load_image(path).shape[:2] == (8, 8)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "TIFF", "BMP", "GIF"])
def test_every_format_evie_reads_still_opens(tmp_path, fmt):
    path = tmp_path / f"img.{fmt.lower()}"
    Image.fromarray(np.full((8, 8), 100, np.uint8)).save(path, format=fmt)
    assert validate_image_file(path) == 1


VRT = ('<OGRVRTDataSource><OGRVRTLayer name="x"><SrcDataSource>{src}'
       '</SrcDataSource></OGRVRTLayer></OGRVRTDataSource>\n')


@pytest.mark.parametrize("name", ["areas.geojson", "areas.shp", "areas.gpkg"])
def test_a_gis_file_must_be_the_format_its_name_says(tmp_path, name):
    # Runs without the [gis] extra: the check comes before GDAL is imported.
    path = tmp_path / name
    path.write_text(VRT.format(src=tmp_path / "named_inside.csv"))
    with pytest.raises(CurveFormatError, match="refusing to let GDAL guess"):
        read_curves_gis(path)


def test_a_real_geojson_still_reads(tmp_path):
    pytest.importorskip("geopandas")
    path = tmp_path / "one.geojson"
    path.write_text(
        '\n  {"type": "FeatureCollection", "features": [{"type": "Feature",'
        ' "properties": {}, "geometry": {"type": "Polygon", "coordinates":'
        ' [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}}]}')
    assert len(read_curves_gis(path)) == 1
