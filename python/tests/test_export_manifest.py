"""What the public export selects -- the whitelist must mean what it reads.

**Why this file exists.** ``_matches`` used ``fnmatch``, whose ``*`` matches
``/`` as well. So ``matlab/*.m`` in the allow list silently meant
``matlab/**/*.m``: it selected every ``.m`` at any depth, including
``matlab/TDA_legacy/`` and ``matlab/Planar_Curves/demos/``. Nothing wrong
actually shipped, because the denylist named those paths and caught all 18 --
but that is the point. The DENYLIST was the only thing standing between the
project and publishing unreviewed work. A whitelist that quietly matches
subdirectories provides no guarantee, and any *new* subdirectory added under
``matlab/`` would have shipped by default, with no denylist entry to stop it.

Two gates only work as two gates if each one holds on its own.

This is also the first test of the export machinery at all. It decides what
becomes public, which makes it the highest-consequence code in the repo, and
it had no coverage.

**This test file itself ships** (the allow list takes ``python/tests/**``)
while ``scripts/export_public.py`` and ``export/manifest.toml`` do NOT. So
every test here must skip cleanly when the export machinery is absent --
otherwise the public tree's own test suite fails on a first ``pip install``,
which is exactly the class of defect the clean-venv export run exists to catch.

Author: Claude Code
"""

import importlib.util
import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "export_public.py"
MANIFEST = REPO / "export" / "manifest.toml"

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists() or not MANIFEST.exists(),
    reason="export machinery is not part of the public tree",
)


def _load():
    spec = importlib.util.spec_from_file_location("export_public", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["export_public"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def xp():
    return _load()


@pytest.fixture(scope="module")
def manifest(xp):
    with open(MANIFEST, "rb") as f:
        return tomllib.load(f)


def test_temp_trees_go_even_when_files_are_read_only(xp, tmp_path):
    """Git writes its object files read-only.  On Windows that stopped the
    exit-time ``rmtree(..., ignore_errors=True)``, so every push left its
    clone of the target in the temp folder (found 2026-11-18)."""
    import os
    import stat
    objects = tmp_path / "evie-publish-x" / "repo" / ".git" / "objects" / "ab"
    objects.mkdir(parents=True)
    obj = objects / "cdef0123"
    obj.write_bytes(b"blob")
    os.chmod(obj, stat.S_IREAD)
    xp._remove_tree(tmp_path / "evie-publish-x")
    assert not (tmp_path / "evie-publish-x").exists()
    xp._remove_tree(tmp_path / "never-made")          # absent: no error
    # every temp tree the script registers for removal goes through it
    assert "atexit.register(shutil.rmtree" not in SCRIPT.read_text(encoding="utf-8")


class TestGlobSemantics:
    """A single ``*`` stops at a path separator; ``**`` crosses them."""

    def test_star_does_not_cross_a_separator(self, xp):
        # The regression. Every one of these is a real path that
        # `matlab/*.m` used to select.
        for rel in [
            "matlab/TDA_legacy/mesa_sublevel.m",
            "matlab/TDA_legacy/JavaPlex_Examples/texture_ex.m",
            "matlab/Planar_Curves/demos/Planar_Demo.m",
            "matlab/EBC/mmdG2tiff.m",
        ]:
            assert not xp._matches(rel, ["matlab/*.m"]), rel

    def test_star_still_matches_within_one_segment(self, xp):
        assert xp._matches("matlab/G2Image.m", ["matlab/*.m"])
        assert xp._matches("matlab/setup.m", ["matlab/*.m"])
        assert xp._matches("docs/modules.md", ["docs/*.md"])
        assert xp._matches("python/notebooks/01_segmentation.ipynb",
                           ["python/notebooks/0*.ipynb"])

    def test_double_star_suffix_spans_depth(self, xp):
        assert xp._matches("python/evie/mmd/mmd.py", ["python/evie/**"])
        assert xp._matches("python/evie/gui/static/fonts/plex-400.woff2",
                           ["python/evie/**"])
        assert not xp._matches("python/scripts/x.py", ["python/evie/**"])

    def test_double_star_prefix_matches_at_any_depth(self, xp):
        for rel in ["CLAUDE.md", "python/CLAUDE.md", "a/b/c/CLAUDE.md"]:
            assert xp._matches(rel, ["**/CLAUDE.md"]), rel
        assert not xp._matches("NOT_CLAUDE.md", ["**/CLAUDE.md"])

    def test_extension_denies_span_depth(self, xp):
        for rel in ["data/x.ctf", "data/ice_ebsd/PIL184.ctf"]:
            assert xp._matches(rel, ["**/*.ctf"]), rel
        assert xp._matches("python/evie/__pycache__/x.pyc",
                           ["**/__pycache__/**"])

    def test_exact_path_matches_only_itself(self, xp):
        assert xp._matches(".secrets.baseline", [".secrets.baseline"])
        assert not xp._matches("python/.secrets.baseline", [".secrets.baseline"])


class TestRealManifest:
    """Properties of the actual curation, not of a synthetic pattern set."""

    def test_the_allow_list_alone_excludes_unreviewed_work(self, xp, manifest):
        """The whitelist must hold WITHOUT help from the denylist.

        Defense in depth means each layer is independently sufficient for the
        things it names. Before the glob fix this failed for all 18 files.
        """
        allow = manifest["files"]["allow"]
        must_not_be_selected = [
            "matlab/TDA_legacy/mesa_sublevel.m",
            "matlab/Planar_Curves/demos/quickstart_demo.m",
            "matlab/EBC/mmdG2tiff.m",
            "python/scripts/gated_toy_study.py",
            "python/notebooks/pure_coupling_example.ipynb",
            "python/notebooks/figures/gated_toy_study.json",
            # data/battery_images was here until 2026-09-13, when NLR cleared
            # it for release. It is now selected by the allow list on purpose.
            "python/SO3/so3.py",
            "CLAUDE.md",
            ".secrets.baseline",
        ]
        leaked = [r for r in must_not_be_selected if xp._matches(r, allow)]
        assert not leaked, f"allow list alone would ship: {leaked}"

    def test_denylist_never_fires_in_the_steady_state(self, xp, manifest):
        """`deny` is an alarm, so in a healthy manifest it catches nothing.

        Routine carve-outs belong in `exclude`. If `deny` fires, the allow list
        has drifted into private or unreviewed territory and the export is
        supposed to FAIL -- so this test going red also turns the export red.
        """
        _, _, blocked = xp.select(manifest)
        assert blocked == [], (
            f"the allow list is selecting must-never-ship paths: {blocked}"
        )

    def test_carve_outs_are_expected_and_live_in_exclude(self, xp, manifest):
        """The rbf cluster is carved out, not denied -- the distinction is real.

        It is excluded because it is unnecessary for the public release and carries a
        third-party attribution, NOT because shipping it would be a breach.
        Filing it under `deny` would permanently redline the alarm and make
        every future denylist hit unreadable.
        """
        _, carved, _ = xp.select(manifest)
        assert set(carved) == {
            # Dead RBF cluster carrying a third-party attribution.
            "matlab/MMD/DistanceMatrix_sparse.m",
            "matlab/MMD/rbf_approx.m",
            "matlab/MMD/rbf_fit.m",
            # Experimental, zero callers.
            "matlab/Img_Seg/img_multimorph.m",
            # Harvest material for the docs, not shipped reference.
            "python/tests/MAN_TESTS.md",
            "python/tests/TESTS.md",
            # Tests make_web_demo.py, maintainer tooling that does not ship.
            "python/tests/test_web_demo.py",
            # The frozen design mockup. The fonts are NOT here -- they were
            # deleted outright, because a file nothing references should
            # not exist in one tree and be missing from the other.
            "python/evie/gui/static/demo.js",
            # Scripts with no data, no README and nothing to run against.
            "data/data_mining/mnist_mining.py",
            "data/data_mining/npz_to_mat.py",
            "data/noaa_spc/extract_spc_vertices.py",
            # Older files nothing references any more, kept privately.
            # (piecewise_walk_v2 is NOT here: the app drivers call it.)
            "matlab/octave_compat/FIX_SUMMARY.md",
            "matlab/Grassmannian/piecewise_walk.m",
            "matlab/Planar_Curves/intersect_polyareas.m",
            "matlab/Plots/plot_int.m",
            "matlab/octave_compat/test_octave_compatibility.m",
            "matlab/octave_compat/test_wrapper_loading.m",
            "matlab/octave_compat/test_plot_witness_unequal_N.m",
        }, carved

    def test_nothing_that_ships_names_a_carved_out_file(self, xp, manifest):
        """A carve-out stays in this repository but is absent from the export,
        so a shipped file that still names one works here and breaks there: a
        dead link, a missing function, or a test that passes in the tree it was
        run in and fails in the tree it shipped to.

        MATLAB calls a function by its name, so a carved-out ``.m`` is searched
        for as a word; anything else by its file name.  Overlay files ship too,
        so they are searched as well.  Only this file may name carve-outs: it
        skips wherever the export machinery is absent.
        """
        kept, carved, _ = xp.select(manifest)
        patterns = {
            c: re.compile(rf"\b{re.escape(Path(c).stem)}\b" if c.endswith(".m")
                          else re.escape(Path(c).name))
            for c in carved
        }
        text = {".py", ".m", ".md", ".js", ".css", ".html", ".toml", ".yml",
                ".yaml", ".txt", ".cff", ".ipynb", ".json", ".sh"}
        shipped = [REPO / r for r in kept]
        shipped += [p for p in (REPO / "export" / "overlay").rglob("*")
                    if p.is_file()]
        me = Path(__file__).resolve()
        hits = []
        for path in shipped:
            if path.suffix not in text or path.resolve() == me:
                continue
            body = path.read_text(encoding="utf-8", errors="replace")
            hits += [f"{path.relative_to(REPO).as_posix()} names {c}"
                     for c, pat in patterns.items() if pat.search(body)]
        assert not hits, "\n".join(hits)

    def test_the_dashboard_ships_no_font_binaries(self, xp, manifest):
        """No bundled typeface, and no CSS reference to one.

        The fonts were dropped by decision, not for compliance -- but a
        stylesheet still pointing at `fonts/plex-*.woff2` would 404 on every
        dashboard load, so the two have to move together.
        """
        kept, _, _ = xp.select(manifest)
        assert not [r for r in kept if r.endswith((".woff", ".woff2", ".ttf",
                                                   ".otf", ".eot"))]
        css = (REPO / "python/evie/gui/static/tokens.css").read_text(
            encoding="utf-8")
        assert "@font-face" not in css, "CSS still declares a bundled face"
        assert "plex-" not in css, "CSS still references the removed woff2 files"

    def test_the_shipped_pre_commit_config_can_actually_run(self, xp, manifest,
                                                            tmp_path):
        """Every hook the exported config declares must have what it needs.

        A config that names a file the tree does not contain is broken on
        arrival: `pre-commit run --all-files` fails for anyone who clones it.

        The published tree carries no secret-scanning hook. GitHub secret
        scanning with push protection does that job server-side, where a
        contributor cannot skip it, so the overlay ships its own config without
        `detect-secrets` and no `.secrets.baseline`. The source repository is
        private, has no push protection, and keeps the hook in its own config.
        """
        out = tmp_path / "tree"
        xp.materialise(list(xp.select(manifest)[0]), manifest, out)

        cfg = out / ".pre-commit-config.yaml"
        assert cfg.is_file()
        text = cfg.read_text(encoding="utf-8")

        for referenced in re.findall(r"'(\.[\w.-]+)'", text):
            assert (out / referenced).is_file(), (
                f".pre-commit-config.yaml names {referenced}, which the export "
                f"does not contain -- the hook cannot run"
            )

        assert "detect-secrets" not in text, (
            "the exported config still declares detect-secrets; the overlay's "
            "config replaces the source's, which keeps it"
        )
        assert not (out / ".secrets.baseline").exists(), (
            "the export ships a .secrets.baseline with no hook to read it"
        )

    def test_the_dashboard_does_not_load_the_removed_mockup(self, xp):
        """index.html must not <script src> a file the export carves out."""
        html = (REPO / "python/evie/gui/static/index.html").read_text(
            encoding="utf-8")
        assert 'src="demo.js"' not in html

    def test_a_denied_path_is_reported_not_silently_dropped(self, xp, manifest):
        """Pin the behavior the manifest header always claimed.

        `deny` used to filter silently: the file was dropped, a note printed,
        and the export exited 0. A gate that reports a breach and returns
        success is not a gate.
        """
        poisoned = dict(manifest)
        poisoned["files"] = dict(manifest["files"])
        # Something the allow list definitely selects.
        poisoned["files"]["deny"] = manifest["files"]["deny"] + ["matlab/setup.m"]
        kept, _, blocked = xp.select(poisoned)
        assert blocked == ["matlab/setup.m"]
        assert "matlab/setup.m" not in kept

    def test_nothing_denied_or_carved_survives(self, xp, manifest):
        kept, _, _ = xp.select(manifest)
        unwanted = manifest["files"]["deny"] + manifest["files"].get("exclude", [])
        survivors = [r for r in kept if xp._matches(r, unwanted)]
        assert not survivors, f"excluded paths in the export: {survivors}"

    def test_agent_instructions_never_ship(self, xp, manifest):
        """CLAUDE.md is untracked so a PR cannot alter what agents load.

        That property matters MORE once the repo is public, not less, so it is
        asserted here rather than relied on.
        """
        kept, _, _ = xp.select(manifest)
        assert not [r for r in kept if Path(r).name == "CLAUDE.md"]

    def test_materialised_tree_stays_within_budget(self, xp, manifest, tmp_path):
        """The budget applies POST-transform, which is the only honest measure.

        The raw selection is ~13.8 MB and 78% of that is stored notebook
        outputs; stripping takes them to roughly 80 KB. Asserting on the
        pre-transform total would fail against a budget it was never meant to
        be measured against.

        This also exercises materialise() end to end -- copy, the site's
        notebook copies, strip, version rewrite, URL rewrite, provenance --
        which nothing else covered. It needs no extra: the transforms use plain
        `json`. (Until 2026-12-14 the notebooks were rendered to HTML with
        nbconvert, which `[test]` carried for this reason alone.) The site's
        copies keep their outputs, so the budget must be measured after them.
        """
        out = tmp_path / "tree"
        report = xp.materialise(list(xp.select(manifest)[0]), manifest, out)
        final = xp.tree_size_mb(out)
        budget = manifest["meta"]["size_budget_mb"]
        assert final < budget, f"{final:.2f} MB exceeds the {budget} MB budget"

        # The transforms actually ran.
        assert report["version"], "version was not rewritten to the public one"
        assert (out / "PROVENANCE").is_file(), "no PROVENANCE record"
        assert manifest["meta"]["version"] in (
            out / "python" / "evie" / "__init__.py").read_text(encoding="utf-8")

    def test_the_public_commit_identity_comes_from_the_manifest(self, xp,
                                                               manifest):
        """`--push` commits under [publish], never the machine's git identity:
        the review repository's history got a personal address from one
        machine and ``login@hostname`` from another."""
        name, email = xp.commit_identity(manifest)
        assert name and email.endswith("@nist.gov"), (name, email)
        for broken in ({}, {"publish": {"author_name": "x"}},
                       {"publish": {"author_name": "x", "author_email": "x"}},
                       {"publish": {"author_name": "", "author_email": "a@b.gov"}}):
            with pytest.raises(ValueError, match=r"\[publish\]"):
                xp.commit_identity(broken)

    def test_the_export_publishes_to_the_nist_repository(self, manifest):
        assert manifest["repo"]["url"] == "https://github.com/usnistgov/evie"

    def test_tutorial_pages_keep_their_figures(self, xp, manifest, tmp_path):
        """The site's copies are taken BEFORE stripping; the order fails silently.

        `strip_notebook` empties the copied originals in place, so copying after
        it gives seven tutorial pages that build cleanly and show no figures at
        all -- the outcome the copies exist to prevent, and one no size check
        would catch, because a page without figures is merely small.

        Counting stored image outputs is what makes the ordering testable.
        """
        out = tmp_path / "tree"
        xp.materialise(list(xp.select(manifest)[0]), manifest, out)

        pages_dir = out / manifest["transforms"]["notebook_pages"]
        pages = sorted(pages_dir.glob("*.ipynb"))
        assert pages, "no notebooks were copied for the documentation site"

        # Every notebook that ships has its page, and only those.
        shipped = sorted(p.name for p in out.rglob("*.ipynb")
                         if pages_dir not in p.parents)
        assert sorted(p.name for p in pages) == shipped

        figures = 0
        for page in pages:
            for cell in json.loads(page.read_text(encoding="utf-8"))["cells"]:
                figures += sum("image/png" in o.get("data", {})
                               for o in cell.get("outputs", []))
        assert figures > 20, (
            f"only {figures} stored figures across {len(pages)} pages -- the "
            "copies were almost certainly taken AFTER strip_notebook_outputs")

        # ...while the notebooks a reader runs are stripped.
        for nb in out.rglob("*.ipynb"):
            if pages_dir in nb.parents:
                continue
            data = json.loads(nb.read_text(encoding="utf-8"))
            for cell in data.get("cells", []):
                if cell.get("cell_type") == "code":
                    assert not cell.get("outputs"), f"{nb.name} kept outputs"

    def test_tutorial_pages_link_into_the_public_repository(self, xp, manifest,
                                                           tmp_path):
        """A relative link in a notebook resolves only in a clone.

        On the site it must name the file in the public repository, and that
        file must ship there, or the site publishes a dead link.
        """
        out = tmp_path / "tree"
        xp.materialise(list(xp.select(manifest)[0]), manifest, out)
        pages_dir = out / manifest["transforms"]["notebook_pages"]
        blob = manifest["repo"]["url"].rstrip("/") + "/blob/main/"
        rewritten = 0
        for page in sorted(pages_dir.glob("*.ipynb")):
            for cell in json.loads(page.read_text(encoding="utf-8"))["cells"]:
                if cell["cell_type"] != "markdown":
                    continue
                text = "".join(cell["source"])
                assert not xp._RELATIVE_LINK_RE.search(text), (
                    f"{page.name} keeps a relative link")
                for m in re.finditer(re.escape(blob) + r"([^)#\s]+)", text):
                    rewritten += 1
                    assert (out / m.group(1)).exists(), (page.name, m.group(1))
        # Notebook 07 links the README of its data; if that link goes, so can
        # this line.
        assert rewritten, "no relative link was rewritten"

    def test_a_notebook_without_outputs_is_refused(self, xp, tmp_path):
        """Its page would show no figures, so the export stops instead."""
        nb = tmp_path / "python" / "notebooks" / "01_x.ipynb"
        nb.parent.mkdir(parents=True)
        nb.write_text(json.dumps({"cells": [
            {"cell_type": "code", "source": "1", "outputs": [],
             "execution_count": None, "metadata": {}}],
            "metadata": {}, "nbformat": 4, "nbformat_minor": 5}), encoding="utf-8")
        with pytest.raises(SystemExit, match="no stored outputs"):
            xp.notebook_pages(tmp_path, "docs/site/tutorials",
                              "https://github.com/usnistgov/evie")

    def test_site_loads_only_pinned_or_named_remote_code(self):
        """The site may load remote code only from a pinned or named source.

        MathJax must name an exact release: a URL naming only the major
        version (Sphinx's default, ``mathjax@4``) runs whatever release is
        newest, chosen after publication -- the mutable-pointer problem the CI
        action SHA pins exist to remove. The page template may load NIST's
        stylesheet and the federal analytics script, nothing else; NIST's header
        and footer are built in and carry no script.
        """
        site = REPO / "docs" / "site"
        conf = (site / "conf.py").read_text(encoding="utf-8")
        m = re.search(r'^mathjax_path\s*=\s*"([^"]+)"', conf, re.M)
        assert m and re.search(r"/mathjax@\d+\.\d+\.\d+/", m.group(1)), (
            "MathJax must be pinned to an exact release")

        allowed = ("https://pages.nist.gov/nist-header-footer/css/nist-combined.css",
                   "https://dap.digitalgov.gov/Universal-Federated-Analytics-Min.js?")
        layout = (site / "_templates" / "layout.html").read_text(encoding="utf-8")
        remote = re.findall(r"<(?:script|link)[^>]+(?:src|href)=\"(https?://[^\"]+)\"",
                            layout)
        assert remote and all(u.startswith(allowed) for u in remote), remote
        for f in (site / "_templates" / "nist").glob("*.html"):
            assert "<script" not in f.read_text(encoding="utf-8").lower(), f.name
        assert not re.search(r"^html_js_files\s*=.*https?:", conf, re.M)

    def test_export_carries_no_agent_or_internal_paths_on_disk(
            self, xp, manifest, tmp_path):
        """Belt and braces: check the MATERIALIZED tree, not just the plan.

        `--dry-run` reasons about paths; this looks at what actually landed.
        """
        out = tmp_path / "tree"
        xp.materialise(list(xp.select(manifest)[0]), manifest, out)
        offenders = [
            str(p.relative_to(out)) for p in out.rglob("*")
            if p.is_file() and (
                p.name in {"CLAUDE.md", "SECURITY-INTERNAL.md",
                           "LESSONS-INTERNAL.md", "gui_smoke.py"}
                or p.suffix in {".ctf", ".ang", ".pyc"}
                or "TDA_legacy" in p.parts
                # "battery_images" was listed here until 2026-09-13. NLR
                # cleared it for release, so it is no longer an internal path;
                # test_battery_images_ship_with_their_attribution below now
                # guards the thing that actually matters about it.
            )
        ]
        assert not offenders, f"internal paths in the exported tree: {offenders}"

        # The source's `.secrets.baseline` (Windows path keys, references to
        # deleted files) must never reach the export, and the export ships no
        # baseline of its own: push protection replaced the hook there.
        assert not (out / ".secrets.baseline").exists(), (
            "a .secrets.baseline reached the export"
        )

    def test_battery_images_never_ship_without_their_attribution(
            self, xp, manifest, tmp_path):
        """The NLR credit is a TERM OF USE, not a courtesy.

        `data/battery_images` was denied outright until 2026-09-13. The
        condition Andrew Glaws gave for releasing it is that the National
        Laboratory of the Rockies is credited, so the images and the README
        carrying that credit are a package: shipping the TIFFs with the README
        dropped would breach the terms we are redistributing under, and would
        do it silently, because nothing else in the pipeline looks at why a
        file is present.

        Written as an implication rather than a flat assertion so it keeps
        working if the dataset is ever withdrawn again -- no images, nothing to
        attribute, test passes.
        """
        out = tmp_path / "tree"
        xp.materialise(list(xp.select(manifest)[0]), manifest, out)

        bat = out / "data" / "battery_images"
        images = [p for p in bat.rglob("*") if p.suffix.lower() in
                  {".tif", ".tiff", ".png", ".jpg", ".jpeg"}] if bat.is_dir() else []
        if not images:
            pytest.skip("data/battery_images does not ship in this manifest")

        readme = bat / "README.md"
        assert readme.is_file(), (
            f"{len(images)} battery image(s) ship with no README.md to credit "
            "NLR -- that is the condition they are redistributed under"
        )
        text = readme.read_text(encoding="utf-8")
        assert "National Laboratory of the Rockies" in text, (
            "the battery README must name the National Laboratory of the "
            "Rockies in full; 'NLR' alone is not an attribution to a reader "
            "who has never seen the acronym"
        )

    def test_no_stale_repo_slug_survives_in_the_exported_tree(
            self, xp, manifest, tmp_path):
        """Every self-reference must name the repo ``[repo].url`` points at.

        The slug lives in three unrelated places that do not track each other:
        ``python/pyproject.toml``'s ``[project.urls]``, prose in shipped docs,
        and literals in overlay files (``CITATION.cff``, the public
        ``README.md``) that are copied verbatim. ``rewrite_urls()`` once
        covered only the first, and ran before the overlay was applied -- so
        the files a reader actually cites could never follow ``[repo].url``
        when the export was retargeted, which is exactly what the move to the
        ``usnistgov`` organization does.

        Nothing else catches this. ``--check-links`` only resolves RELATIVE
        links, and a wrong-but-well-formed GitHub URL resolves fine for a
        reader while citing the wrong repository -- so the failure mode is a
        published citation pointing at a repo that is not the one they are
        reading. Matching is restricted to OUR OWN names; third-party slugs
        (``actions/checkout``, ``pypa/gh-action-pypi-publish``) are legitimately
        other people's repositories.
        """
        out = tmp_path / "tree"
        xp.materialise(list(xp.select(manifest)[0]), manifest, out)

        want = (manifest["repo"]["url"].rstrip("/")
                .removeprefix("https://github.com/"))
        ours = re.compile(r"github\.com/([\w.-]+/(?:evie|TDA-SST))\b", re.I)
        exts = {".md", ".py", ".toml", ".cff", ".yml", ".yaml", ".js",
                ".html", ".m", ".sh", ".ipynb", ".txt", ".cfg", ""}

        offenders = {}
        for p in out.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            bad = {s for s in ours.findall(text) if s != want}
            if bad:
                offenders[str(p.relative_to(out))] = sorted(bad)

        assert not offenders, (
            f"the exported tree names a repository other than {want!r}: "
            f"{offenders} -- retarget these together with [repo].url"
        )

    def test_third_party_trend_filtering_is_gone(self, xp, manifest):
        """l1tf.m was verbatim Stanford code carrying no license notice.

        Removed upstream 2026-08-30 rather than denylisted, so the export stays
        a pure subset of the source tree. Pinned so it cannot return by way of
        a broad ``matlab/Img_Seg/*.m`` selection.
        """
        kept, _, _ = xp.select(manifest)
        names = {Path(r).name for r in kept}
        assert not names & {"l1tf.m", "l1tf_lambdamax.m", "tf_seg.m"}


class TestLeakScanReadsEveryShippedText:
    """``check_internal_leaks`` must read every text format the export ships.

    A format left off ``_LEAK_SUFFIXES`` is never scanned, so a withheld path,
    an agent-instruction file or a home directory named in it would reach the
    public tree unseen. The dashboard's ``app.js`` alone is about 5,000 lines.
    """

    #: Shipped formats that are not text. A new shipped suffix fails the first
    #: test below until it is either scanned or listed here.
    BINARY = {".tif", ".tiff", ".jpg", ".jpeg", ".png", ".mat", ".npz", ".woff2"}

    def test_every_shipped_suffix_is_scanned_or_binary(self, xp, manifest):
        kept, _, _ = xp.select(manifest)
        overlay = REPO / manifest["transforms"]["overlay"]
        shipped = [Path(r) for r in kept]
        shipped += [p.relative_to(overlay) for p in overlay.rglob("*") if p.is_file()]
        unread = sorted({p.suffix.lower() for p in shipped}
                        - set(xp._LEAK_SUFFIXES) - self.BINARY)
        assert not unread, (
            f"shipped suffixes the leak scan never reads: {unread}. Add each to "
            f"_LEAK_SUFFIXES in export_public.py, or to BINARY here if it is "
            f"not text")

    def test_dashboard_and_script_formats_are_read(self, xp, tmp_path):
        files = {
            "python/evie/gui/static/app.js": "/* see plans/notes.md */",
            "python/evie/gui/static/tokens.css": "/* design/tokens */",
            "python/evie/schemas/session_schema.json": '{"see": "plans/x.md"}',
            "scripts/fetch.sh": "# see plans/fetch.md",
            "python/tests/fixtures/curve_io/open.csv": "x,y,design/notes",
            "LICENSE": "see plans/licence.md",
            ".gitignore": "design/",
        }
        for rel, text in files.items():
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text + "\n", encoding="utf-8")
        _, dangling = xp.check_internal_leaks(tmp_path)
        assert {d[0] for d in dangling} == set(files)

    def test_a_disclosure_in_javascript_is_caught(self, xp, tmp_path):
        p = tmp_path / "python" / "evie" / "gui" / "static" / "app.js"
        p.parent.mkdir(parents=True)
        p.write_text("// see CLAUDE.md\n", encoding="utf-8")
        disclosures, _ = xp.check_internal_leaks(tmp_path)
        assert [(d[0], d[2]) for d in disclosures] == [
            ("python/evie/gui/static/app.js", "CLAUDE.md")]
