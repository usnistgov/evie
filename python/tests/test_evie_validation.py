"""Tests for evie.validation — input sanitization utilities."""

import os
import struct
from pathlib import Path
from unittest.mock import patch

import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evie.validation import (
    _project_root,
    _data_root,
    validate_path,
    validate_seg_params,
    validate_pipeline_params,
    validate_image_file,
)


# ---------------------------------------------------------------------------
# _project_root / _data_root
# ---------------------------------------------------------------------------

class TestRoots:
    def test_project_root_is_repo(self):
        root = _project_root()
        # validation.py is at python/evie/validation.py → root is 2 up
        assert root.is_dir()
        assert (root / "python" / "evie").is_dir()

    def test_data_root_is_under_project(self):
        assert _data_root() == _project_root() / "data"


# ---------------------------------------------------------------------------
# validate_path
# ---------------------------------------------------------------------------

class TestValidatePath:
    def test_valid_path_under_data_root(self, tmp_path):
        """A directory under data root should pass."""
        sub = tmp_path / "images"
        sub.mkdir()
        with patch("evie.validation._data_root", return_value=tmp_path):
            result = validate_path(str(sub))
        assert result == str(sub.resolve())

    def test_nonexistent_path_raises(self, tmp_path):
        fake = tmp_path / "does_not_exist"
        with patch("evie.validation._data_root", return_value=tmp_path):
            with pytest.raises(ValueError, match="does not exist"):
                validate_path(str(fake))

    def test_path_outside_data_root_raises(self, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        data = tmp_path / "data"
        data.mkdir()
        with patch("evie.validation._data_root", return_value=data):
            with pytest.raises(ValueError, match="outside the allowed"):
                validate_path(str(outside))

    def test_outside_path_refused_the_same_whether_or_not_it_exists(
            self, tmp_path):
        """The data-root check comes first: an outside path that does not
        exist gets the same refusal as one that does, so the answer does not
        tell a caller whether a folder outside the root exists."""
        data = tmp_path / "data"
        data.mkdir()
        real = tmp_path / "real"
        real.mkdir()
        with patch("evie.validation._data_root", return_value=data):
            for p in (real, tmp_path / "missing"):
                with pytest.raises(ValueError, match="outside the allowed"):
                    validate_path(str(p))

    def test_file_not_directory_raises(self, tmp_path):
        f = tmp_path / "afile.txt"
        f.write_text("hi")
        with patch("evie.validation._data_root", return_value=tmp_path):
            with pytest.raises(ValueError, match="not a directory"):
                validate_path(str(f))

    def test_tilde_expansion(self, tmp_path):
        sub = tmp_path / "imgs"
        sub.mkdir()
        home = str(tmp_path)
        with patch("evie.validation._data_root", return_value=tmp_path):
            with patch.dict(os.environ, {"HOME": home, "USERPROFILE": home}):
                result = validate_path(os.path.join("~", "imgs"))
        assert result == str(sub.resolve())

    def test_nested_subdirectory_passes(self, tmp_path):
        deep = tmp_path / "a" / "b" / "c"
        deep.mkdir(parents=True)
        with patch("evie.validation._data_root", return_value=tmp_path):
            result = validate_path(str(deep))
        assert result == str(deep.resolve())

    def test_allow_external_skips_root_check(self, tmp_path):
        outside = tmp_path / "external"
        outside.mkdir()
        data = tmp_path / "data"
        data.mkdir()
        with patch("evie.validation._data_root", return_value=data):
            # Without allow_external, this would raise
            result = validate_path(str(outside), allow_external=True)
        assert result == str(outside.resolve())

    def test_allow_external_still_checks_existence(self, tmp_path):
        fake = tmp_path / "nope"
        with pytest.raises(ValueError, match="does not exist"):
            validate_path(str(fake), allow_external=True)


# ---------------------------------------------------------------------------
# Paths a FILE names: saved ensemble sets, and network locations
# ---------------------------------------------------------------------------

def _write_set(dest, source_dirs):
    """A minimal saved ensemble set naming *source_dirs* (one per ensemble)."""
    import json
    dest.mkdir(parents=True)
    (dest / "manifest.json").write_text(json.dumps({
        "schema": 1, "name": dest.stem, "ensembles": [
            {"label": f"e{k}", "sources": [{"dir": str(d), "indices": [0]}]}
            for k, d in enumerate(source_dirs)]}), encoding="utf-8")
    return dest


class TestEnsembleSources:
    """A saved set's directory passing validate_path says nothing about the
    directories its manifest names.  A manifest is a file: it can be edited,
    or handed over by someone else, and it can name any path at all."""

    def _roots(self, tmp_path):
        data, outside = tmp_path / "data", tmp_path / "elsewhere"
        (data / "imgs").mkdir(parents=True)
        outside.mkdir()
        return data, outside

    def test_a_source_outside_the_data_root_is_refused(self, tmp_path):
        from evie.validation import (validate_ensemble_sources,
                                     validate_input_dir)
        data, outside = self._roots(tmp_path)
        ens = _write_set(data / "given.ensemble", [data / "imgs", outside])
        with patch("evie.validation._data_root", return_value=data):
            # the set's own directory is inside the root, and passes ...
            assert validate_path(str(ens)) == str(ens.resolve())
            # ... which is exactly why its sources need their own check
            with pytest.raises(ValueError, match="outside the allowed"):
                validate_ensemble_sources(str(ens))
            with pytest.raises(ValueError, match="given.ensemble"):
                validate_input_dir(str(ens))

    def test_sources_inside_the_root_pass(self, tmp_path):
        from evie.validation import validate_input_dir
        data, _ = self._roots(tmp_path)
        ens = _write_set(data / "mine.ensemble", [data / "imgs", data / "imgs"])
        with patch("evie.validation._data_root", return_value=data):
            assert validate_input_dir(str(ens)) == str(ens.resolve())

    def test_allow_external_extends_to_the_sources(self, tmp_path):
        from evie.validation import validate_input_dir
        data, outside = self._roots(tmp_path)
        ens = _write_set(data / "ext.ensemble", [outside, outside])
        with patch("evie.validation._data_root", return_value=data):
            assert validate_input_dir(str(ens), allow_external=True) \
                == str(ens.resolve())

    def test_a_missing_source_is_left_for_resolve_to_report(self, tmp_path):
        """Only WHERE a source lies is checked here.  A source that has gone
        missing gets resolve()'s message, which says what to do about it."""
        from evie.ensembles import EnsembleManifestError, resolve
        from evie.validation import validate_ensemble_sources
        data, _ = self._roots(tmp_path)
        ens = _write_set(data / "moved.ensemble",
                         [data / "gone", data / "gone"])
        with patch("evie.validation._data_root", return_value=data):
            validate_ensemble_sources(str(ens))             # no objection
        with pytest.raises(EnsembleManifestError, match="missing"):
            resolve(ens)

    def test_a_set_used_as_a_source_is_checked_in_turn(self, tmp_path):
        from evie.validation import validate_ensemble_sources
        data, outside = self._roots(tmp_path)
        inner = _write_set(data / "inner.ensemble", [outside, outside])
        outer = _write_set(data / "outer.ensemble", [inner, inner])
        with patch("evie.validation._data_root", return_value=data):
            with pytest.raises(ValueError, match="inner.ensemble"):
                validate_ensemble_sources(str(outer))

    def test_a_loop_of_sets_does_not_recurse(self, tmp_path):
        from evie.validation import validate_ensemble_sources
        data, _ = self._roots(tmp_path)
        a, b = data / "a.ensemble", data / "b.ensemble"
        _write_set(a, [b, b])
        _write_set(b, [a, a])
        with patch("evie.validation._data_root", return_value=data):
            validate_ensemble_sources(str(a))    # resolve() reports the loop

    def test_an_ordinary_directory_is_untouched(self, tmp_path):
        from evie.validation import validate_ensemble_sources
        data, _ = self._roots(tmp_path)
        with patch("evie.validation._data_root", return_value=data):
            validate_ensemble_sources(str(data / "imgs"))

    @pytest.mark.parametrize("shape", [
        "[]", '"text"', '{"ensembles": "no"}', '{"ensembles": ["a", "b"]}',
        '{"schema": "x", "ensembles": []}',
        '{"ensembles": [{"label": "a", "sources": "s"},'
        ' {"label": "b", "sources": "s"}]}',
        '{"ensembles": [{"label": "a", "sources": [{}]},'
        ' {"label": "b", "sources": [{}]}]}',
        "{not json",
    ])
    def test_a_malformed_manifest_raises_the_manifest_error(self, tmp_path,
                                                            shape):
        """Whatever is wrong with a manifest, callers get the one error they
        handle -- not an AttributeError that fails a whole dataset listing."""
        from evie.ensembles import (EnsembleManifestError, count_images,
                                    read_manifest)
        from evie.validation import validate_ensemble_sources
        ens = tmp_path / "bad.ensemble"
        ens.mkdir()
        (ens / "manifest.json").write_text(shape, encoding="utf-8")
        with pytest.raises(EnsembleManifestError):
            read_manifest(ens)
        assert count_images(ens) == 0
        with patch("evie.validation._data_root", return_value=tmp_path):
            validate_ensemble_sources(str(ens))      # resolve() reports it


class TestNetworkLocations:
    r"""On Windows, asking whether ``\\server\share`` exists connects to that
    server and offers it the user's credentials.  So a network path is
    recognized from its text and refused before anything opens it."""

    def test_form_is_recognised_from_the_text(self):
        from evie.validation import _is_network_form
        for p in (r"\\server\share\x", "//server/share/x", r"\\?\UNC\s\sh",
                  r"\\.\pipe\x", r"\/server/share"):
            assert _is_network_form(p, "nt"), p
        for p in (r"C:\data\x", "data/x", r"\data\x", "/data/x", "", "x"):
            assert not _is_network_form(p, "nt"), p
        # elsewhere a leading // is an ordinary local path
        assert not _is_network_form("//server/share/x", "posix")

    def test_refused_before_it_is_opened(self, tmp_path):
        from evie import validation
        from evie.validation import inside_data_root
        unc = r"\\files.invalid\share\scans"
        real = validation._is_network_form      # judged as Windows would
        opened = []
        with patch("evie.validation._data_root", return_value=tmp_path), \
             patch("evie.validation._is_network_form",
                   side_effect=lambda p, os_name=None: real(p, "nt")), \
             patch.object(Path, "resolve",
                          side_effect=lambda *a, **k: opened.append("resolve")), \
             patch.object(Path, "is_dir",
                          side_effect=lambda *a, **k: opened.append("is_dir")):
            with pytest.raises(ValueError, match="Network path"):
                validate_path(unc)
            assert inside_data_root(unc) is False
        assert opened == [], f"the network path was opened: {opened}"

    def test_a_share_holding_the_data_root_is_not_refused_here(self):
        """A clone kept on a network drive: paths on that same share go on to
        the ordinary containment check."""
        from evie import validation
        real = validation._is_network_form
        root = Path(r"\\nas\lab\evie\data")
        with patch("evie.validation._data_root", return_value=root), \
             patch("evie.validation._is_network_form",
                   side_effect=lambda p, os_name=None: real(p, "nt")):
            validation._refuse_network_location(r"\\nas\lab\evie\data\sun")
            validation._refuse_network_location(r"\\NAS\Lab\evie\data\sun")
            with pytest.raises(ValueError, match="Network path"):
                validation._refuse_network_location(r"\\other\lab\evie\data")


class TestSavedFiles:
    """Files the dashboard saves and loads (sessions, configurations): the
    right kind only, in evie's own folders only, never a network location.
    ``--allow-external`` lifts the two location rules, never the kind."""

    @pytest.fixture
    def roots(self, tmp_path, monkeypatch):
        results, data = tmp_path / "results", tmp_path / "data"
        results.mkdir()
        data.mkdir()
        monkeypatch.setenv("EVIE_RESULTS_DIR", str(results))
        with patch("evie.validation._data_root", return_value=data):
            yield results, data

    def test_evies_own_folders_are_accepted(self, roots):
        from evie.validation import validate_saved_file
        results, data = roots
        for target in (results / "s.npz", results / "deep" / "S.NPZ",
                       data / "set" / "s.npz"):
            assert validate_saved_file(str(target), suffix=".npz") \
                == target.resolve()
        cfg = results / "run.evierc"
        assert validate_saved_file(str(cfg), suffix=".evierc") == cfg.resolve()

    def test_anywhere_else_is_refused_unless_allowed(self, roots, tmp_path):
        from evie.validation import validate_saved_file
        results, _ = roots
        elsewhere = tmp_path / "elsewhere" / "s.npz"
        for target, suffix in ((elsewhere, ".npz"),
                               (results / ".." / "s.npz", ".npz"),
                               (Path.home() / ".evierc", ".evierc")):
            with pytest.raises(ValueError, match="--allow-external"):
                validate_saved_file(str(target), suffix=suffix)
        assert validate_saved_file(str(elsewhere), suffix=".npz",
                                   allow_external=True) == elsewhere.resolve()

    def test_the_kind_of_file_is_never_lifted(self, roots):
        from evie.validation import validate_saved_file
        results, _ = roots
        for name in ("s.npy", "s.npz.bat", "sitecustomize.py", "run.toml", ""):
            for allow in (False, True):
                with pytest.raises(ValueError):
                    validate_saved_file(str(results / name) if name else "",
                                        suffix=".npz", allow_external=allow)

    def test_a_load_needs_the_file_a_save_does_not(self, roots):
        from evie.validation import validate_saved_file
        results, _ = roots
        with pytest.raises(FileNotFoundError):
            validate_saved_file(str(results / "nope.npz"), suffix=".npz",
                                must_exist=True)
        assert validate_saved_file(str(results / "new.npz"), suffix=".npz") \
            == (results / "new.npz").resolve()

    def test_a_link_out_of_the_folder_is_refused(self, roots, tmp_path):
        from evie.validation import validate_saved_file
        results, _ = roots
        outside = tmp_path / "outside"
        outside.mkdir()
        link = results / "link"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("cannot create a symlink here")
        with pytest.raises(ValueError, match="outside evie's folders"):
            validate_saved_file(str(link / "s.npz"), suffix=".npz")

    def test_a_network_path_is_refused_before_it_is_opened(self, roots):
        from evie import validation
        real = validation._is_network_form      # judged as Windows would
        opened = []
        record = lambda name: (lambda *a, **k: opened.append(name))  # noqa: E731
        with patch("evie.validation._is_network_form",
                   side_effect=lambda p, os_name=None: real(p, "nt")), \
             patch.object(Path, "resolve", side_effect=record("resolve")), \
             patch.object(Path, "is_file", side_effect=record("is_file")), \
             patch.object(Path, "exists", side_effect=record("exists")):
            for unc, suffix in ((r"\\files.invalid\share\s.npz", ".npz"),
                                ("//files.invalid/share/c.evierc", ".evierc")):
                with pytest.raises(ValueError, match="Network path"):
                    validation.validate_saved_file(unc, suffix=suffix,
                                                   must_exist=True)
        assert opened == [], f"the network path was opened: {opened}"


class TestResolveRefusesByDefault:
    """``ensembles.resolve`` is the one function that opens the directories a
    manifest names, so it enforces the data-root rule itself.  A caller that
    forgets the rule -- a new route, a script, the command-line recipes -- is
    refused rather than led off the data root."""

    @staticmethod
    def _tree(tmp_path):
        import numpy as np
        from PIL import Image
        data, outside = tmp_path / "data", tmp_path / "elsewhere"
        for d in (data / "imgs", outside):
            d.mkdir(parents=True)
            for k in range(2):
                Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(
                    d / f"i{k}.png")
        return data, outside

    def test_an_outside_source_is_refused_and_not_opened(self, tmp_path):
        from evie.ensembles import EnsembleManifestError, resolve
        data, outside = self._tree(tmp_path)
        ens = _write_set(data / "given.ensemble", [outside, outside])
        listed = []
        with patch("evie.validation._data_root", return_value=data), \
             patch("evie.img_seg.image_io._discover_file_label_pairs",
                   side_effect=lambda d: listed.append(d) or []):
            with pytest.raises(EnsembleManifestError,
                               match="outside the allowed"):
                resolve(ens)
        assert listed == []

    def test_inside_sources_resolve_with_no_scope(self, tmp_path):
        from evie.ensembles import resolve
        data, _ = self._tree(tmp_path)
        ens = _write_set(data / "mine.ensemble", [data / "imgs", data / "imgs"])
        with patch("evie.validation._data_root", return_value=data):
            assert [lab for _, lab in resolve(ens)] == ["e0", "e1"]

    def test_the_argument_or_a_scope_allows_outside_sources(self, tmp_path):
        from evie.ensembles import EnsembleManifestError, resolve
        from evie.validation import allowing_external_sources
        data, outside = self._tree(tmp_path)
        ens = _write_set(data / "ext.ensemble", [outside, outside])
        with patch("evie.validation._data_root", return_value=data):
            assert len(resolve(ens, allow_external=True)) == 2
            with allowing_external_sources():
                assert len(resolve(ens)) == 2
                # the innermost scope decides, and an explicit False wins
                with allowing_external_sources(False):
                    with pytest.raises(EnsembleManifestError):
                        resolve(ens)
                with pytest.raises(EnsembleManifestError):
                    resolve(ens, allow_external=False)
            # the scope is gone after the block, even one left by an error
            with pytest.raises(RuntimeError):
                with allowing_external_sources():
                    raise RuntimeError("boom")
            with pytest.raises(EnsembleManifestError):
                resolve(ens)

    def test_a_library_call_is_refused_unless_it_opts_in(self, tmp_path):
        """What a script, or the evie-g2image recipe, meets."""
        from evie.ensembles import EnsembleManifestError
        from evie.img_seg import _discover_file_label_pairs
        from evie.validation import allowing_external_sources
        data, outside = self._tree(tmp_path)
        ens = _write_set(data / "given.ensemble", [outside, outside])
        with patch("evie.validation._data_root", return_value=data):
            with pytest.raises(EnsembleManifestError):
                _discover_file_label_pairs(ens)
            with allowing_external_sources():
                assert len(_discover_file_label_pairs(ens)) == 2

    def test_a_network_source_is_refused_before_it_is_touched(self, tmp_path):
        from evie import validation
        from evie.ensembles import EnsembleManifestError, resolve
        data, _ = self._tree(tmp_path)
        unc = r"\\files.invalid\share\scans"
        ens = _write_set(data / "net.ensemble", [unc, unc])
        real = validation._is_network_form
        real_is_dir = Path.is_dir
        touched = []

        def is_dir(self):
            if "files.invalid" in str(self):
                touched.append(str(self))
            return real_is_dir(self)

        with patch("evie.validation._data_root", return_value=data), \
             patch("evie.validation._is_network_form",
                   side_effect=lambda p, os_name=None: real(p, "nt")), \
             patch.object(Path, "is_dir", is_dir):
            with pytest.raises(EnsembleManifestError):
                resolve(ens)
        assert touched == []

    def test_a_scope_does_not_reach_a_new_thread(self):
        """Why the engine carries the flag on the RunSpec: a run's thread or
        child process starts refused, whatever its parent allowed."""
        import threading
        from evie.validation import (allowing_external_sources,
                                     external_sources_allowed)
        seen = []
        with allowing_external_sources():
            assert external_sources_allowed()
            t = threading.Thread(
                target=lambda: seen.append(external_sources_allowed()))
            t.start()
            t.join()
        assert seen == [False]
        assert not external_sources_allowed()

    def test_the_decorator_reads_the_entry_points_own_flag(self):
        from evie.validation import (external_sources_allowed,
                                     scoped_external_sources)

        @scoped_external_sources
        def entry(*, allow_external=False):
            return external_sources_allowed()

        assert entry() is False
        assert entry(allow_external=False) is False
        assert entry(allow_external=True) is True
        assert not external_sources_allowed()


# ---------------------------------------------------------------------------
# validate_seg_params
# ---------------------------------------------------------------------------

class TestValidateSegParams:
    def test_valid_params_pass_through(self):
        p = {"seg_type": "morph", "scale": 5.0, "min_arc": 20, "tol_int": 1e-8}
        assert validate_seg_params(p) is p

    def test_empty_dict_passes(self):
        assert validate_seg_params({}) == {}

    def test_valid_seg_type(self):
        validate_seg_params({"seg_type": "morph"})  # should not raise

    def test_mask_seg_type_valid(self):
        validate_seg_params({"seg_type": "mask"})  # should not raise

    def test_invalid_seg_type_raises(self):
        with pytest.raises(ValueError, match="Unknown segmentation method"):
            validate_seg_params({"seg_type": "magic"})

    def test_non_numeric_scale_raises(self):
        with pytest.raises(ValueError, match="scale must be a number"):
            validate_seg_params({"scale": "big"})

    def test_scale_too_low_raises(self):
        with pytest.raises(ValueError, match="scale must be within"):
            validate_seg_params({"scale": -0.1})

    def test_scale_too_high_raises(self):
        with pytest.raises(ValueError, match="scale must be within"):
            validate_seg_params({"scale": 100})

    def test_scale_zero_passes(self):
        validate_seg_params({"scale": 0.0})  # should not raise

    def test_scale_boundary_low(self):
        validate_seg_params({"scale": 0.1})  # should not raise

    def test_scale_boundary_high(self):
        validate_seg_params({"scale": 20})  # should not raise

    def test_non_numeric_min_arc_raises(self):
        with pytest.raises(ValueError, match="min_arc must be a number"):
            validate_seg_params({"min_arc": "ten"})

    def test_min_arc_too_low_raises(self):
        with pytest.raises(ValueError, match="min_arc must be >= 0"):
            validate_seg_params({"min_arc": -1})

    def test_min_arc_zero_passes(self):
        p = {"min_arc": 0.0}
        assert validate_seg_params(p) is p

    def test_non_numeric_tol_int_raises(self):
        with pytest.raises(ValueError, match="tol_int must be a number"):
            validate_seg_params({"tol_int": "small"})

    def test_tol_int_zero_raises(self):
        with pytest.raises(ValueError, match="tol_int must be > 0"):
            validate_seg_params({"tol_int": 0})

    def test_tol_int_negative_raises(self):
        with pytest.raises(ValueError, match="tol_int must be > 0"):
            validate_seg_params({"tol_int": -1e-5})

    def test_valid_sub_reg(self):
        p = {"sub_reg": [(0, 100), (50, 200)]}
        validate_seg_params(p)  # should not raise

    def test_sub_reg_wrong_length_raises(self):
        with pytest.raises(ValueError, match="two coordinate pairs"):
            validate_seg_params({"sub_reg": [(0, 100)]})

    def test_sub_reg_non_numeric_raises(self):
        with pytest.raises(ValueError, match="must be numeric"):
            validate_seg_params({"sub_reg": [(0, "a"), (1, 2)]})

    def test_sub_reg_bad_corner_shape_raises(self):
        with pytest.raises(ValueError, match="pair of numbers"):
            validate_seg_params({"sub_reg": [(0,), (1, 2)]})

    # --- Method-specific parameter validation ---

    def test_morph_radius_valid(self):
        validate_seg_params({"morph_radius": 50})  # should not raise

    def test_morph_radius_too_low_raises(self):
        with pytest.raises(ValueError, match="morph_radius must be within"):
            validate_seg_params({"morph_radius": 0})

    def test_morph_radius_too_high_raises(self):
        with pytest.raises(ValueError, match="morph_radius must be within"):
            validate_seg_params({"morph_radius": 501})

    def test_morph_radius_not_int_raises(self):
        with pytest.raises(ValueError, match="morph_radius must be an integer"):
            validate_seg_params({"morph_radius": 50.5})

    def test_erosion_radius_boundary(self):
        validate_seg_params({"erosion_radius": 1})   # lower bound
        validate_seg_params({"erosion_radius": 100})  # upper bound

    def test_erosion_radius_too_high_raises(self):
        with pytest.raises(ValueError, match="erosion_radius must be within"):
            validate_seg_params({"erosion_radius": 101})

    def test_adapt_block_valid_odd(self):
        validate_seg_params({"adapt_block": 35})  # should not raise

    def test_adapt_block_even_raises(self):
        with pytest.raises(ValueError, match="adapt_block must be odd"):
            validate_seg_params({"adapt_block": 34})

    def test_adapt_block_too_low_raises(self):
        with pytest.raises(ValueError, match="adapt_block must be within"):
            validate_seg_params({"adapt_block": 1})

    def test_canny_sigma_valid(self):
        validate_seg_params({"canny_sigma": 1.0})  # should not raise

    def test_canny_sigma_too_low_raises(self):
        with pytest.raises(ValueError, match="canny_sigma must be within"):
            validate_seg_params({"canny_sigma": 0.0})

    def test_cv_mu_valid(self):
        validate_seg_params({"cv_mu": 0.25})  # should not raise

    def test_cv_iterations_too_high_raises(self):
        with pytest.raises(ValueError, match="cv_iterations must be within"):
            validate_seg_params({"cv_iterations": 10001})

    def test_cv_iterations_zero_raises(self):
        with pytest.raises(ValueError, match="cv_iterations must be within"):
            validate_seg_params({"cv_iterations": 0})

    def test_fz_scale_valid(self):
        validate_seg_params({"fz_scale": 100.0})  # should not raise

    def test_fz_scale_too_low_raises(self):
        with pytest.raises(ValueError, match="fz_scale must be within"):
            validate_seg_params({"fz_scale": 0.0})

    def test_fz_min_size_valid(self):
        validate_seg_params({"fz_min_size": 50})  # should not raise

    def test_fz_min_size_zero_raises(self):
        with pytest.raises(ValueError, match="fz_min_size must be within"):
            validate_seg_params({"fz_min_size": 0})

    def test_slic_n_segments_valid(self):
        validate_seg_params({"slic_n_segments": 200})  # should not raise

    def test_slic_n_segments_too_low_raises(self):
        with pytest.raises(ValueError, match="slic_n_segments must be within"):
            validate_seg_params({"slic_n_segments": 1})

    def test_slic_compactness_valid(self):
        validate_seg_params({"slic_compactness": 0.1})  # should not raise

    def test_slic_compactness_too_low_raises(self):
        with pytest.raises(ValueError, match="slic_compactness must be within"):
            validate_seg_params({"slic_compactness": 0.0})

    def test_slic_rag_thresh_valid(self):
        validate_seg_params({"slic_rag_thresh": 0.08})  # should not raise

    def test_slic_rag_thresh_too_high_raises(self):
        with pytest.raises(ValueError, match="slic_rag_thresh must be within"):
            validate_seg_params({"slic_rag_thresh": 1.5})

    def test_multi_otsu_classes_valid(self):
        validate_seg_params({"multi_otsu_classes": 3})  # should not raise

    def test_multi_otsu_classes_at_cap_valid(self):
        # Cap is 5 — chosen because skimage's exhaustive threshold search
        # becomes prohibitively slow above this.
        validate_seg_params({"multi_otsu_classes": 5})

    def test_multi_otsu_classes_too_low_raises(self):
        with pytest.raises(ValueError, match="multi_otsu_classes must be within"):
            validate_seg_params({"multi_otsu_classes": 1})

    def test_multi_otsu_classes_too_high_raises(self):
        # 6 is one past the cap; bumped down from 11 (old cap was 10).
        with pytest.raises(ValueError, match="multi_otsu_classes must be within"):
            validate_seg_params({"multi_otsu_classes": 6})

    def test_non_numeric_method_param_raises(self):
        with pytest.raises(ValueError, match="must be a number"):
            validate_seg_params({"morph_radius": "big"})

    def test_multiple_method_params_validated(self):
        """All method-specific params in a single dict are validated."""
        validate_seg_params({
            "seg_type": "morph",
            "morph_radius": 30,
            "erosion_radius": 3,
            "scale": 5.0,
        })  # should not raise

    # --- Musketeer validation ---

    def test_musketeer_valid(self):
        """Valid musketeer config with 2+ methods passes."""
        validate_seg_params({
            "seg_type": "musketeer",
            "musketeer_methods": ["morph", "adapt"],
            "musketeer_mode": "union",
        })  # should not raise

    def test_musketeer_missing_methods_raises(self):
        with pytest.raises(ValueError, match="at least 2 methods"):
            validate_seg_params({
                "seg_type": "musketeer",
                "musketeer_methods": [],
            })

    def test_musketeer_single_method_raises(self):
        with pytest.raises(ValueError, match="at least 2 methods"):
            validate_seg_params({
                "seg_type": "musketeer",
                "musketeer_methods": ["morph"],
            })

    def test_musketeer_mask_excluded(self):
        """Mask should not be allowed as a musketeer sub-method."""
        with pytest.raises(ValueError, match="Invalid musketeer sub-method"):
            validate_seg_params({
                "seg_type": "musketeer",
                "musketeer_methods": ["morph", "mask"],
            })

    def test_musketeer_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="musketeer_mode must be"):
            validate_seg_params({
                "seg_type": "musketeer",
                "musketeer_methods": ["morph", "adapt"],
                "musketeer_mode": "average",
            })

    def test_musketeer_duplicate_methods_valid(self):
        """Duplicate methods should be accepted."""
        validate_seg_params({
            "seg_type": "musketeer",
            "musketeer_methods": ["morph", "morph", "morph"],
            "musketeer_mode": "union",
            "musketeer_overrides": {
                0: {"morph_radius": 10},
                1: {"morph_radius": 20},
                2: {"morph_radius": 30},
            },
        })  # should not raise

    def test_musketeer_override_index_out_of_range(self):
        """Override index beyond methods list should raise."""
        with pytest.raises(ValueError, match="must be an int index"):
            validate_seg_params({
                "seg_type": "musketeer",
                "musketeer_methods": ["morph", "adapt"],
                "musketeer_overrides": {5: {"morph_radius": 10}},
            })

    def test_musketeer_override_string_key_raises(self):
        """String override keys (old format) should raise."""
        with pytest.raises(ValueError, match="must be an int index"):
            validate_seg_params({
                "seg_type": "musketeer",
                "musketeer_methods": ["morph", "adapt"],
                "musketeer_overrides": {"morph": {"morph_radius": 10}},
            })


# ---------------------------------------------------------------------------
# validate_pipeline_params
# ---------------------------------------------------------------------------

class TestValidatePipelineParams:
    def test_valid_params(self):
        assert validate_pipeline_params(40, 500, False) == (40, 500, False)

    def test_boundary_low(self):
        assert validate_pipeline_params(1, 10, True) == (1, 10, True)

    def test_boundary_high(self):
        assert validate_pipeline_params(500, 2000, False) == (500, 2000, False)

    def test_r_too_high_raises(self):
        with pytest.raises(ValueError, match="r must be in the range"):
            validate_pipeline_params(501, 500, False)

    def test_r_zero_raises(self):
        with pytest.raises(ValueError, match="r must be in the range"):
            validate_pipeline_params(0, 500, False)

    def test_r_not_int_raises(self):
        with pytest.raises(ValueError, match="r must be an integer"):
            validate_pipeline_params(40.5, 500, False)

    def test_n_re_too_high_raises(self):
        with pytest.raises(ValueError, match="n_re must be in the range"):
            validate_pipeline_params(40, 2001, False)

    def test_n_re_too_low_raises(self):
        with pytest.raises(ValueError, match="n_re must be in the range"):
            validate_pipeline_params(40, 5, False)

    def test_n_re_not_int_raises(self):
        with pytest.raises(ValueError, match="n_re must be an integer"):
            validate_pipeline_params(40, 500.0, False)

    def test_cut_not_bool_raises(self):
        with pytest.raises(ValueError, match="cut must be a boolean"):
            validate_pipeline_params(40, 500, 1)

    def test_cut_string_raises(self):
        with pytest.raises(ValueError, match="cut must be a boolean"):
            validate_pipeline_params(40, 500, "false")


# ---------------------------------------------------------------------------
# validate_image_file
# ---------------------------------------------------------------------------

def _make_tiny_png(path: Path) -> None:
    """Write a minimal valid 1x1 white PNG file."""
    import zlib
    sig = b'\x89PNG\r\n\x1a\n'
    # IHDR
    ihdr_data = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
    ihdr_crc = zlib.crc32(b'IHDR' + ihdr_data) & 0xffffffff
    ihdr = struct.pack('>I', 13) + b'IHDR' + ihdr_data + struct.pack('>I', ihdr_crc)
    # IDAT
    raw = zlib.compress(b'\x00\xff\xff\xff')
    idat_crc = zlib.crc32(b'IDAT' + raw) & 0xffffffff
    idat = struct.pack('>I', len(raw)) + b'IDAT' + raw + struct.pack('>I', idat_crc)
    # IEND
    iend_crc = zlib.crc32(b'IEND') & 0xffffffff
    iend = struct.pack('>I', 0) + b'IEND' + struct.pack('>I', iend_crc)
    path.write_bytes(sig + ihdr + idat + iend)


class TestValidateImageFile:
    def test_valid_png(self, tmp_path):
        img = tmp_path / "test.png"
        _make_tiny_png(img)
        validate_image_file(img)  # should not raise

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(ValueError, match="not found"):
            validate_image_file(tmp_path / "nope.png")

    def test_bad_extension_raises(self, tmp_path):
        f = tmp_path / "script.py"
        f.write_text("print('hi')")
        with pytest.raises(ValueError, match="Unsupported image extension"):
            validate_image_file(f)

    def test_oversized_file_raises(self, tmp_path):
        img = tmp_path / "big.png"
        _make_tiny_png(img)
        # Set a very low limit
        with patch.dict(os.environ, {"EVIE_MAX_FILE_BYTES": "10"}):
            with pytest.raises(ValueError, match="exceeds size limit"):
                validate_image_file(img)

    def test_corrupt_header_raises(self, tmp_path):
        f = tmp_path / "bad.png"
        f.write_bytes(b"not a real image at all")
        with pytest.raises(ValueError, match="Unable to read image header"):
            validate_image_file(f)

    def test_pixel_count_exceeded_raises(self, tmp_path):
        img = tmp_path / "test.png"
        _make_tiny_png(img)
        # 1x1 = 1 pixel, set limit to 0
        with patch.dict(os.environ, {"EVIE_MAX_PIXELS": "0"}):
            with pytest.raises(ValueError, match="exceeding the limit"):
                validate_image_file(img)

    def test_allowed_extensions(self, tmp_path):
        """All supported extensions should be accepted (not rejected by ext check)."""
        for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"]:
            f = tmp_path / f"test{ext}"
            f.write_bytes(b"fake")
            # Will fail at header check, not extension check
            with pytest.raises(ValueError, match="(Unable to read|Failed to decode)"):
                validate_image_file(f)
