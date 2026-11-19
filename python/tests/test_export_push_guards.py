"""``--push`` refuses a public target, and refuses to undo work done in evie.

Two launch decisions, pinned:

- **The private-only refusal is permanent** (owner, 2026-11-12). The launch
  export happens while evie is still private; after launch evie is the
  official release and takes pull requests. No flag reaches the check.
- **No export undoes work done in the target.** An export replaces evie's tree
  wholesale, so a commit made there since the last export (a reviewer's,
  Dependabot's, an edit by hand) blocks the push until TDA-SST carries it.
  These tests build real git repositories: the check is git's own three-way
  merge, and a stand-in for git would test nothing.

``scripts/export_public.py`` does not ship, so in the public tree these skip.

Author: Claude Code
"""
import importlib.util
import inspect
import json
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "export_public.py"
MANIFEST = REPO / "export" / "manifest.toml"

pytestmark = pytest.mark.skipif(
    not SCRIPT.exists() or not MANIFEST.exists() or shutil.which("git") is None,
    reason="export machinery is not part of the public tree",
)

FIRST = {
    "README.md": "evie\n",
    "pkg/a.py": "one\ntwo\nthree\nfour\nfive\nsix\nseven\n",
    "pkg/b.py": "keep me\n",
    "PROVENANCE": "source-commit: " + "a" * 40 + "\n",
}
#: pkg/a.py as a commit made in evie leaves it: line 2 changed.
A_THERE = FIRST["pkg/a.py"].replace("two", "TWO")


@pytest.fixture(scope="module")
def xp():
    spec = importlib.util.spec_from_file_location("export_public_guards", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def manifest():
    with open(MANIFEST, "rb") as f:
        return tomllib.load(f)


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                          check=True).stdout.strip()


def _configure(repo):
    for key, value in (("core.autocrlf", "false"), ("user.name", "Test"),
                       ("user.email", "test@example.org"),
                       ("commit.gpgsign", "false")):
        _git(repo, "config", key, value)


def _tree(changes=None):
    """FIRST with CHANGES applied: path -> new text, or None to delete it."""
    files = dict(FIRST)
    for path, text in (changes or {}).items():
        if text is None:
            files.pop(path, None)
        else:
            files[path] = text
    return files


def _lay(root, files):
    """Make ROOT's tree exactly FILES, keeping .git, as an export does."""
    root.mkdir(parents=True, exist_ok=True)
    for p in root.iterdir():
        if p.name != ".git":
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    for rel, text in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(text.encode())        # bytes: no newline translation


def _commit(repo, title, source=None):
    """Commit everything; with SOURCE, as an export commit (it names one)."""
    _git(repo, "add", "-A")
    body = f"\n\nsource-commit: {source}\n" if source else "\n"
    _git(repo, "commit", "-q", "--allow-empty", "-m", title + body)


def _work_there(repo, changes):
    """A commit made in the target itself, as a reviewer or Dependabot would."""
    _lay(repo, _tree(changes))
    _commit(repo, "work done in evie")
    _git(repo, "push", "-q", "origin", "HEAD:main")


def _base(xp, repo):
    return xp.last_export_commit(repo)[0]


@pytest.fixture
def evie(tmp_path):
    """A clone of a target whose history holds one export, as --push leaves it.

    Its origin is a bare repository standing in for GitHub.
    """
    origin = tmp_path / "origin.git"
    _git(tmp_path, "init", "-q", "--bare", str(origin))
    clone = tmp_path / "evie"
    _git(tmp_path, "clone", "-q", str(origin), str(clone))
    _configure(clone)
    _lay(clone, FIRST)
    _commit(clone, "evie 1.0.0", source="a" * 40)
    _git(clone, "push", "-q", "origin", "HEAD:main")
    return clone


def _gh_answering(private):
    """A stand-in for ``gh``: answers the visibility query, records each call."""
    calls = []

    def gh(*args):
        calls.append(args)
        info = {"isPrivate": private,
                "visibility": "PRIVATE" if private else "PUBLIC",
                "defaultBranchRef": {"name": "main"}}
        return subprocess.CompletedProcess(["gh", *args], 0, json.dumps(info), "")

    gh.calls = calls
    return gh


class TestPrivateOnly:
    """L3: the export writes only to a private target, and nothing lifts that."""

    @pytest.mark.parametrize("dry", [True, False])
    def test_a_public_target_is_refused_before_anything_is_cloned(
            self, xp, manifest, tmp_path, monkeypatch, capsys, dry):
        cloned = []
        monkeypatch.setattr(xp, "_source_status", lambda: "")
        monkeypatch.setattr(xp, "_gh", _gh_answering(private=False))
        monkeypatch.setattr(xp, "_clone_with_export", lambda *a: cloned.append(a))
        assert xp.publish(tmp_path, manifest, "0" * 40, dry) == 1
        assert "is PUBLIC" in capsys.readouterr().out
        assert not cloned

    def test_a_private_target_gets_past_that_check(self, xp, manifest, tmp_path,
                                                    monkeypatch):
        """So the refusal above is the visibility check, not an earlier one."""
        cloned = []
        monkeypatch.setattr(xp, "_source_status", lambda: "")
        monkeypatch.setattr(xp, "_gh", _gh_answering(private=True))
        monkeypatch.setattr(xp, "_clone_with_export", lambda *a: cloned.append(a))
        assert xp.publish(tmp_path, manifest, "0" * 40, True) == 1  # no clone: stops
        assert len(cloned) == 1

    def test_no_flag_reaches_the_check(self, xp):
        """``publish`` sees the command line only through ``dry``, and the test
        above tries both values, so no option can lift the refusal."""
        assert list(inspect.signature(xp.publish).parameters) == [
            "out", "manifest", "sha", "dry"]


class TestWorkDoneThere:
    """L5: what an export would undo of the target's own work since the last one."""

    def test_an_untouched_target_passes(self, xp, evie):
        _lay(evie, _tree({"pkg/a.py": "new work in TDA-SST\n",
                          "PROVENANCE": "source-commit: " + "b" * 40 + "\n"}))
        assert xp.guard_target(evie, "t/evie")

    def test_an_export_that_lacks_it_is_refused(self, xp, evie, capsys):
        _work_there(evie, {"pkg/a.py": A_THERE})
        _lay(evie, _tree())                              # TDA-SST never took it
        assert xp.target_changes_not_carried(evie, _base(xp, evie)) == [
            ("pkg/a.py", "changed there; the export would revert it")]
        assert not xp.guard_target(evie, "t/evie")
        out = capsys.readouterr().out
        assert "REFUSED" in out and "work done in evie" in out   # names the commit

    def test_an_export_that_carries_it_passes(self, xp, evie):
        _work_there(evie, {"pkg/a.py": A_THERE})
        _lay(evie, _tree({"pkg/a.py": A_THERE}))
        assert xp.guard_target(evie, "t/evie")

    def test_tda_sst_may_have_moved_on_elsewhere_in_the_file(self, xp, evie):
        _work_there(evie, {"pkg/a.py": A_THERE})
        _lay(evie, _tree({"pkg/a.py": A_THERE.replace("six", "SIX")}))
        assert xp.target_changes_not_carried(evie, _base(xp, evie)) == []

    def test_the_same_lines_changed_differently_is_refused(self, xp, evie):
        _work_there(evie, {"pkg/a.py": A_THERE})
        _lay(evie, _tree({"pkg/a.py": A_THERE.replace("TWO", "2")}))
        [(path, why)] = xp.target_changes_not_carried(evie, _base(xp, evie))
        assert path == "pkg/a.py" and "lacks the change made there" in why

    def test_files_added_or_deleted_there_survive(self, xp, evie):
        _work_there(evie, {"pkg/b.py": None, "pkg/c.py": "new there\n"})
        _lay(evie, _tree())
        assert sorted(xp.target_changes_not_carried(evie, _base(xp, evie))) == [
            ("pkg/b.py", "deleted there; the export would bring it back"),
            ("pkg/c.py", "added there; the export would delete it")]
        _lay(evie, _tree({"pkg/b.py": None, "pkg/c.py": "new there\n"}))
        assert xp.target_changes_not_carried(evie, _base(xp, evie)) == []

    def test_provenance_is_the_exports_own(self, xp, evie):
        _work_there(evie, {"PROVENANCE": "edited by hand\n"})
        _lay(evie, _tree())
        assert xp.target_changes_not_carried(evie, _base(xp, evie)) == []

    def test_crlf_copies_compare_as_the_blobs_they_become(self, xp, evie):
        """A Windows checkout holds CRLF copies; git stores them as LF."""
        _git(evie, "config", "core.autocrlf", "true")
        _work_there(evie, {"pkg/a.py": A_THERE})
        _lay(evie, _tree({"pkg/a.py": A_THERE.replace("\n", "\r\n")}))
        assert xp.target_changes_not_carried(evie, _base(xp, evie)) == []

    def test_the_newest_export_is_the_base(self, xp, evie):
        _work_there(evie, {"pkg/b.py": "changed\n"})
        _lay(evie, _tree({"pkg/b.py": "changed\n"}))
        _commit(evie, "evie 1.0.1", source="c" * 40)
        newest = _git(evie, "rev-parse", "HEAD")
        _work_there(evie, {"pkg/b.py": "changed\n", "README.md": "evie!\n"})
        assert xp.last_export_commit(evie) == (newest, "c" * 40)

    def test_a_history_with_no_export_is_refused(self, xp, tmp_path, capsys):
        """A template-seeded repository, say: nothing tells its own work apart."""
        repo = tmp_path / "seeded"
        repo.mkdir()
        _git(repo, "init", "-q")
        _configure(repo)
        _lay(repo, {"README.md": "a template\n"})
        _commit(repo, "Initial commit")
        assert xp.last_export_commit(repo) is None
        _lay(repo, FIRST)
        assert not xp.guard_target(repo, "t/evie")
        assert "names a source-commit" in capsys.readouterr().out

    def test_an_empty_target_passes(self, xp, tmp_path):
        repo = tmp_path / "empty"
        repo.mkdir()
        _git(repo, "init", "-q")
        _lay(repo, FIRST)
        assert xp.guard_target(repo, "t/evie")


class TestPushRunsTheGuard:
    """``publish`` itself: refuses before committing, and commits when clear."""

    @staticmethod
    def _publish(xp, manifest, monkeypatch, evie, out, sha, dry=False):
        monkeypatch.setattr(xp, "_source_status", lambda: "")
        monkeypatch.setattr(xp, "_gh", _gh_answering(private=True))

        def clone_with_export(slug, out_, work):
            xp._lay_export(evie, out_)
            return evie

        monkeypatch.setattr(xp, "_clone_with_export", clone_with_export)
        return xp.publish(out, manifest, sha, dry)

    def test_it_stops_before_committing_when_work_would_be_undone(
            self, xp, manifest, monkeypatch, evie, tmp_path):
        origin = evie.parent / "origin.git"
        _work_there(evie, {"pkg/a.py": A_THERE})
        before = _git(origin, "rev-parse", "main")
        out = tmp_path / "out"
        _lay(out, _tree())
        for dry in (True, False):            # the rehearsal runs the same check
            assert self._publish(xp, manifest, monkeypatch, evie, out, "d" * 40,
                                 dry) == 1
        assert _git(origin, "rev-parse", "main") == before

    def test_it_commits_under_the_manifest_identity_when_clear(
            self, xp, manifest, monkeypatch, evie, tmp_path):
        origin = evie.parent / "origin.git"
        _work_there(evie, {"pkg/a.py": A_THERE})
        out = tmp_path / "out"
        _lay(out, _tree({"pkg/a.py": A_THERE,
                         "PROVENANCE": "source-commit: " + "d" * 40 + "\n"}))
        assert self._publish(xp, manifest, monkeypatch, evie, out, "d" * 40) == 0
        name, email = xp.commit_identity(manifest)
        assert _git(origin, "log", "-1", "--format=%an <%ae>", "main") == f"{name} <{email}>"
        assert _git(origin, "show", "main:pkg/a.py") == A_THERE.strip()
        # ... and the next export takes this commit as its base.
        assert xp.last_export_commit(evie)[1] == "d" * 40
