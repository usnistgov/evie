"""Saved custom ensembles — a hand-built dataset stored as a manifest.

A *saved ensemble set* is a directory ``<name>.ensemble/`` containing a single
``manifest.json``.  It defines two or more labelled ensembles whose images may
live in several different directories.

Why a directory rather than a loose file: ``validate_path`` requires a
directory and confines paths to the data root, and relaxing a
security-critical validator to accept files would widen what every caller
trusts.  Wrapping the manifest in a directory keeps that validator untouched
and makes a saved set directory-shaped like every other dataset — the picker,
``[directories]`` config binding and session naming all behave normally.

Why JSON rather than TOML (deviation from the plan sketch): the manifest is a
*machine-written* record with a nested shape (a list of ensembles, each with a
list of sources), and this project's TOML writer is a hand-rolled serializer
with no array-of-tables support.  ``json`` is stdlib, round-trips exactly, and
is still readable.  ``.evierc`` remains TOML — that is hand-edited config,
which is a different job.

The payoff is that :func:`evie.img_seg._discover_file_label_pairs` resolves a
saved set into the same ``(path, label)`` pairs a directory walk produces, so
group selection, per-ensemble segmentation, the pre-run preview browser, the
scale-sweep mask cache and session save/load all work with no further change.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

#: Marker directory suffix and manifest filename.
ENSEMBLE_SUFFIX = ".ensemble"
MANIFEST_NAME = "manifest.json"

#: Bumped only on a breaking manifest change (ADR-001: an on-disk format older
#: code cannot read is a MAJOR version event).
MANIFEST_SCHEMA = 1


class EnsembleManifestError(ValueError):
    """Raised when a manifest is missing, malformed, or no longer matches the
    images it describes."""


def is_ensemble_dir(path: Union[str, Path]) -> bool:
    """True when *path* is a saved ensemble set (holds a manifest)."""
    try:
        return (Path(path) / MANIFEST_NAME).is_file()
    except OSError:
        return False


def manifest_path(path: Union[str, Path]) -> Path:
    return Path(path) / MANIFEST_NAME


def write_manifest(
    dest_dir: Union[str, Path],
    ensembles: List[Dict[str, Any]],
    name: Optional[str] = None,
) -> str:
    """Write ``manifest.json`` describing *ensembles*.

    Each entry is ``{"label": str, "sources": [{"dir": str,
    "indices": [int], "files": [str]}], "seg": dict|None}``.

    ``files`` is recorded alongside ``indices`` deliberately: indices address
    *positions* in a directory's discovery order, so if that directory's
    contents change the same manifest would silently describe a different
    comparison.  Recording the names lets :func:`resolve` detect that and
    refuse rather than quietly produce different science.
    """
    from evie import __version__

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": MANIFEST_SCHEMA,
        "name": name or dest.name[: -len(ENSEMBLE_SUFFIX)]
        if dest.name.endswith(ENSEMBLE_SUFFIX) else (name or dest.name),
        "created": datetime.now().isoformat(timespec="seconds"),
        "evie_version": __version__,
        "ensembles": ensembles,
    }
    p = manifest_path(dest)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    return str(p)


def read_manifest(path: Union[str, Path]) -> Dict[str, Any]:
    """Load and structurally validate a manifest."""
    p = manifest_path(path)
    if not p.is_file():
        raise EnsembleManifestError(f"no {MANIFEST_NAME} in {path}")
    try:
        with open(p, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except (OSError, ValueError) as exc:        # JSONDecodeError, bad UTF-8
        raise EnsembleManifestError(f"unreadable manifest {p}: {exc}")

    # Every way a manifest can be the wrong shape raises EnsembleManifestError,
    # the one error callers handle.  A hand-edited or foreign file must not be
    # able to surface as an AttributeError three calls away: that is what
    # turns one bad directory into a failed dataset listing.
    if not isinstance(doc, dict):
        raise EnsembleManifestError(f"{p}: not a manifest (expected an object)")
    try:
        schema = int(doc.get("schema", 0))
    except (TypeError, ValueError):
        raise EnsembleManifestError(f"{p}: 'schema' must be a number")
    if schema > MANIFEST_SCHEMA:
        raise EnsembleManifestError(
            f"{p} uses manifest schema {doc.get('schema')}, but this EVIE "
            f"understands up to {MANIFEST_SCHEMA} — upgrade EVIE to open it")

    ens = doc.get("ensembles")
    if not isinstance(ens, list) or len(ens) < 2:
        raise EnsembleManifestError(
            f"{p}: a saved set needs at least 2 ensembles")
    for e in ens:
        if not isinstance(e, dict):
            raise EnsembleManifestError(f"{p}: an ensemble is not an object")
        if not str(e.get("label", "")).strip():
            raise EnsembleManifestError(f"{p}: an ensemble has no label")
        srcs = e.get("sources")
        if not srcs:
            raise EnsembleManifestError(
                f"{p}: ensemble {e.get('label')!r} has no sources")
        if not isinstance(srcs, list) or not all(
                isinstance(s, dict) and str(s.get("dir") or "").strip()
                for s in srcs):
            raise EnsembleManifestError(
                f"{p}: ensemble {e.get('label')!r} has a source with no "
                f"directory")
    labels = [str(e["label"]) for e in ens]
    if len(set(labels)) != len(labels):
        raise EnsembleManifestError(f"{p}: ensemble labels must be unique")
    return doc


def source_dirs(path: Union[str, Path]) -> List[str]:
    """Every source directory a saved set's manifest names, as written.

    Reads the manifest only; no source is opened.  That is what lets
    :func:`evie.validation.validate_ensemble_sources` decide whether the
    sources may be opened at all.
    """
    doc = read_manifest(path)
    return [str(src["dir"]) for ent in doc["ensembles"]
            for src in ent["sources"]]


def resolve(path: Union[str, Path], *,
            allow_external: Optional[bool] = None,
            _seen: frozenset = frozenset()) -> List[Tuple[Path, str]]:
    """Resolve a saved set into ``(file_path, label)`` pairs.

    Ordering is ensemble order, then source order, then index order — stable,
    so a position in this list means the same thing across runs, which is what
    the preview browser and ``indices=`` subsetting rely on.

    **A source outside the data root is refused, and is not opened**, unless
    external sources are allowed.  This is the one function that opens the
    directories a manifest names, and a manifest is a file: it can be edited,
    or handed over by someone else, and it can name any path.  So the rule is
    enforced here rather than left to each caller to remember.
    ``allow_external`` states it outright; left as ``None`` it takes the
    enclosing :func:`evie.validation.allowing_external_sources` scope, which
    is refusal when there is none.

    Refuses (rather than silently shrinking an ensemble) when a source
    directory has gone away or when a recorded filename no longer sits at its
    recorded index.  A quietly smaller or quietly different ensemble is a wrong
    MMD result, and wrong-but-confident is the failure mode this project cares
    about most.

    A source may be another saved set, but not one that leads back here: a set
    naming itself, or two naming each other, is refused.  (``_seen`` carries
    the sets already being resolved; callers leave it alone.)
    """
    from evie.img_seg.image_io import _discover_file_label_pairs
    from evie.validation import (_data_root, external_sources_allowed,
                                 inside_data_root)

    if allow_external is None:
        allow_external = external_sources_allowed()
    seen = _seen | {str(Path(path).resolve())}
    doc = read_manifest(path)
    pairs: List[Tuple[Path, str]] = []
    for ent in doc["ensembles"]:
        label = str(ent["label"])
        for src in ent["sources"]:
            raw = str(src["dir"])
            # BEFORE anything touches the path: on Windows, asking whether a
            # network location exists is already a connection to it.
            if not allow_external and not inside_data_root(raw):
                raise EnsembleManifestError(
                    f"ensemble {label!r}: source directory {raw} is outside "
                    f"the allowed data directory {_data_root()}, so it was "
                    f"not opened. A saved set may name sources there only "
                    f"when external paths are allowed: --allow-external "
                    f"(dashboard), --allow-external-paths (terminal UI), or "
                    f"`with evie.validation.allowing_external_sources():` "
                    f"around a library call.")
            src_dir = Path(raw)
            if not src_dir.is_dir():
                raise EnsembleManifestError(
                    f"ensemble {label!r}: source directory is missing: "
                    f"{src_dir}. Re-open the set and rebuild it rather than "
                    f"running a partial ensemble.")
            if is_ensemble_dir(src_dir):
                # Resolved here, not through _discover_file_label_pairs, so
                # the chain of sets is known: without it a set that names
                # itself recursed until Python gave up, and that error took
                # the whole dataset listing down with it.
                if str(src_dir.resolve()) in seen:
                    raise EnsembleManifestError(
                        f"ensemble {label!r}: source {src_dir} leads back to "
                        f"this saved set. A set cannot be its own source.")
                available = resolve(src_dir, allow_external=allow_external,
                                    _seen=seen)
            else:
                available = _discover_file_label_pairs(src_dir)
            names = [p.name for p, _ in available]
            try:
                idxs = [int(i) for i in src.get("indices") or []]
                recorded = list(src.get("files") or [])
            except (TypeError, ValueError):
                raise EnsembleManifestError(
                    f"ensemble {label!r}: the image indices recorded for "
                    f"{src_dir.name} are not a list of whole numbers.")
            for k, i in enumerate(idxs):
                if not (0 <= i < len(available)):
                    raise EnsembleManifestError(
                        f"ensemble {label!r}: image index {i} is out of range "
                        f"for {src_dir.name} (now holds {len(available)}). "
                        f"The directory changed since this set was saved.")
                if k < len(recorded) and recorded[k] != names[i]:
                    raise EnsembleManifestError(
                        f"ensemble {label!r}: {src_dir.name} changed since "
                        f"this set was saved — position {i} was "
                        f"{recorded[k]!r}, now {names[i]!r}. Re-open the set "
                        f"and confirm membership; running it as-is would "
                        f"compare different images than intended.")
                pairs.append((available[i][0], label))
    return pairs


def update_seg(path: Union[str, Path],
               seg_by_label: Dict[str, Optional[Dict[str, Any]]]) -> str:
    """Record the segmentation each ensemble was analysed with.

    Membership is left untouched — this only rewrites the ``seg`` blocks — so
    a set's *definition* cannot drift as a side effect of changing how it is
    segmented.

    This is what makes "revisit the set later and get your settings back"
    true.  Without it a saved set remembers *which* images it compares but not
    *how* they were segmented, and reopening it silently reverts to defaults —
    the settings a user would reasonably expect to persist.
    """
    doc = read_manifest(path)
    for ent in doc["ensembles"]:
        label = str(ent["label"])
        if label in seg_by_label:
            seg = seg_by_label[label]
            ent["seg"] = dict(seg) if seg else None
    p = manifest_path(path)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    return str(p)


def label_indices(path: Union[str, Path], *,
                  allow_external: Optional[bool] = None) -> Dict[str, List[int]]:
    """``label -> positions`` within :func:`resolve`'s ordering.

    Used for per-ensemble segmentation: the runner cannot join a label onto
    ``img_dir`` for a saved set (the images live elsewhere), so it selects them
    by position instead.  ``allow_external`` is :func:`resolve`'s.
    """
    out: Dict[str, List[int]] = {}
    for i, (_, label) in enumerate(resolve(path, allow_external=allow_external)):
        out.setdefault(label, []).append(i)
    return out


def count_images(path: Union[str, Path], *,
                 allow_external: Optional[bool] = None) -> int:
    """Number of images a saved set references (0 if it cannot resolve,
    which includes a source it is not allowed to open)."""
    try:
        return len(resolve(path, allow_external=allow_external))
    except EnsembleManifestError:
        return 0
