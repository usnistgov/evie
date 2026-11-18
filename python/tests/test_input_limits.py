"""Every input file is checked where it is read, not a sample of them.

Security sweep U2/U3 (2026-11-18).  Before it:

- only the first five files of a dataset were checked
  (``discover_and_validate_images``); the rest were decoded unchecked;
- every TIFF was decoded in full to learn whether it held several pages,
  before any check, and a single-page RGB TIFF came out a "volume" of
  one-row slices;
- EBSD maps beyond the sample skipped their size cap, curve files had none,
  and discovery read a ``.npz``'s ``format`` array whatever size it declared;
- the workflows' check refused every curve dataset as an unsupported image.
"""

import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from evie.img_seg import SegParams, import_and_segment
from evie.img_seg.image_io import _is_curve_file, load_image
from evie.validation import (npz_member_bytes, validate_curve_file,
                             validate_image_file)
from evie.workflows import discover_and_validate_images

SEG = SegParams(seg_type="mask", scale=0, min_arc=5)


def _square(size):
    img = np.zeros((size, size), np.uint8)
    q = size // 4
    img[q:3 * q, q:3 * q] = 255
    return img


def _npz_declaring(path, name, shape, descr="<f8"):
    """An .npz whose one array header declares *shape* and holds no data."""
    from numpy.lib import format as npy_format
    buf = io.BytesIO()
    npy_format.write_array_header_1_0(
        buf, {"descr": descr, "fortran_order": False, "shape": shape})
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{name}.npy", buf.getvalue())


# -- images ------------------------------------------------------------------

def test_every_image_is_checked_where_it_is_read(tmp_path, monkeypatch):
    for k in range(6):
        Image.fromarray(_square(20)).save(tmp_path / f"a{k}.png")    # 400 px
    Image.fromarray(_square(48)).save(tmp_path / "z_big.png")        # 2304 px
    monkeypatch.setenv("EVIE_MAX_PIXELS", "1000")
    with pytest.raises(ValueError, match="z_big.png"):
        import_and_segment(str(tmp_path), SEG)


def test_load_image_refuses_before_decoding(tmp_path, monkeypatch):
    big = tmp_path / "big.png"
    Image.fromarray(_square(48)).save(big)
    monkeypatch.setenv("EVIE_MAX_PIXELS", "1000")
    from skimage import io as skio
    decoded = []
    monkeypatch.setattr(skio, "imread", lambda *a, **k: decoded.append(a))
    with pytest.raises(ValueError, match="exceeding the limit"):
        load_image(big)
    assert decoded == []


def test_a_volume_is_counted_by_pages_and_capped_in_all(tmp_path, monkeypatch):
    frames = [Image.fromarray(_square(20)) for _ in range(5)]
    vol = tmp_path / "vol.tif"
    frames[0].save(vol, save_all=True, append_images=frames[1:])
    single = tmp_path / "one.tif"
    frames[0].save(single)
    assert validate_image_file(vol) == 5 and validate_image_file(single) == 1
    monkeypatch.setenv("EVIE_MAX_VOLUME_PIXELS", "1500")          # 5 x 400 = 2000
    with pytest.raises(ValueError, match="EVIE_MAX_VOLUME_PIXELS"):
        validate_image_file(vol)
    assert validate_image_file(single) == 1         # the volume cap is not its cap


def test_tiff_pages_decide_a_volume_not_the_array_shape(tmp_path):
    rgb_dir = tmp_path / "rgb"
    rgb_dir.mkdir()
    Image.fromarray(np.stack([_square(32)] * 3, axis=-1)).save(rgb_dir / "rgb.tif")
    _, _, info = import_and_segment(str(rgb_dir), SEG)
    assert [i.name for i in info] == ["rgb"]        # one image, not 32 row "slices"

    vol_dir = tmp_path / "vol"
    vol_dir.mkdir()
    frames = [Image.fromarray(_square(32)) for _ in range(5)]
    frames[0].save(vol_dir / "stack.tif", save_all=True, append_images=frames[1:])
    _, _, info = import_and_segment(str(vol_dir), SEG)
    assert [i.name for i in info] == [f"stack_s{k}" for k in range(5)]


# -- curves ------------------------------------------------------------------

def test_curve_datasets_pass_the_workflow_check(tmp_path):
    t = np.linspace(0, 2 * np.pi, 40)
    for k in range(3):
        np.savetxt(tmp_path / f"c{k}.csv", np.c_[np.cos(t), np.sin(t)],
                   delimiter=",")
    assert len(discover_and_validate_images(str(tmp_path))) == 3


def test_saved_results_beside_the_data_are_not_inputs(tmp_path):
    for k in range(2):
        Image.fromarray(_square(20)).save(tmp_path / f"a{k}.png")
    np.savez(tmp_path / "evie_g2_image_x.npz", workflow=np.array("g2_image"))
    found = discover_and_validate_images(str(tmp_path))
    assert sorted(p.name for p in found) == ["a0.png", "a1.png"]


def test_npz_sizes_come_from_headers_before_anything_is_loaded(tmp_path, monkeypatch):
    bomb = tmp_path / "bomb.npz"
    _npz_declaring(bomb, "xy", (10 ** 9, 2))
    assert npz_member_bytes(bomb) == {"xy": 16 * 10 ** 9}
    with pytest.raises(ValueError, match="declares"):
        validate_curve_file(bomb)

    # discovery never loads a 'format' array declaring more than a short tag
    tag = tmp_path / "tag.npz"
    _npz_declaring(tag, "format", (10 ** 9,), descr="<U8")
    loaded = []
    monkeypatch.setattr(np, "load", lambda *a, **k: loaded.append(a))
    assert _is_curve_file(tag) is False
    assert loaded == []


def test_curve_file_caps(tmp_path, monkeypatch):
    csv = tmp_path / "c.csv"
    np.savetxt(csv, np.random.default_rng(0).random((50, 2)), delimiter=",")
    monkeypatch.setenv("EVIE_MAX_CURVE_BYTES", "100")
    with pytest.raises(ValueError, match="EVIE_MAX_CURVE_BYTES"):
        validate_curve_file(csv)
    monkeypatch.delenv("EVIE_MAX_CURVE_BYTES")

    from scipy.io import savemat
    mat = tmp_path / "c.mat"
    savemat(str(mat), {"format": "evie-curves-1", "xy": np.zeros((100, 2))})
    validate_curve_file(mat)                        # 1600 declared bytes: fine
    monkeypatch.setenv("EVIE_MAX_CURVE_DECODED_BYTES", "1000")
    with pytest.raises(ValueError, match="declares"):
        validate_curve_file(mat)


def test_curve_extensions_agree():
    from evie.curve_io import CURVE_EXTS
    from evie.validation import _CURVE_FILE_EXTS
    assert set(_CURVE_FILE_EXTS) == set(CURVE_EXTS)


# -- EBSD --------------------------------------------------------------------

def test_every_ebsd_map_is_checked_where_it_is_read(tmp_path, monkeypatch):
    for k in range(2):
        (tmp_path / f"m{k}.ctf").write_text("Channel Text File\n" + "x" * 100)
    monkeypatch.setenv("EVIE_MAX_EBSD_BYTES", "50")
    import evie.ebsd
    read = []
    monkeypatch.setattr(evie.ebsd, "load_ebsd", lambda p: read.append(p))
    with pytest.raises(ValueError, match="EVIE_MAX_EBSD_BYTES"):
        import_and_segment(str(tmp_path), SegParams())
    assert read == []
