"""EVIE configuration — per-directory defaults via .evierc (TOML)."""

import tomllib
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class EvieConfig:
    """Parsed .evierc configuration."""
    defaults: Dict[str, Any] = field(default_factory=dict)
    profiles: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    directories: Dict[str, str] = field(default_factory=dict)
    mmd: Dict[str, Any] = field(default_factory=dict)
    performance: Dict[str, Any] = field(default_factory=dict)
    #: User-registered image directories outside the repo data root, as
    #: ``display name -> path``.  Remembered here so a data
    #: location typed once survives restarts.
    data_paths: Dict[str, str] = field(default_factory=dict)
    #: ``[run]``: one complete run for ``python -m evie --headless`` -- the
    #: workflow, which profile holds its segmentation, and the settings a
    #: profile cannot hold (ensembles, scale sweep, seed, per-subdirectory
    #: segmentation, output paths).  Written by the dashboard's config export.
    run: Dict[str, Any] = field(default_factory=dict)
    source_path: Optional[str] = None  # path the config was loaded from


def _search_config() -> Optional[Path]:
    """Search for .evierc: current dir -> home dir."""
    candidates = [
        Path.cwd() / ".evierc",
        Path.home() / ".evierc",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def load_config(config_path: Optional[str] = None) -> EvieConfig:
    """Load and parse a .evierc TOML file.

    Search order when config_path is None: ./.evierc -> ~/.evierc.
    Returns an empty EvieConfig if no file is found.
    """
    if config_path is not None:
        p = Path(config_path)
        if not p.is_file():
            warnings.warn(f"Config file not found: {config_path}")
            return EvieConfig()
    else:
        p = _search_config()
        if p is None:
            return EvieConfig()

    with open(p, "rb") as f:
        raw = tomllib.load(f)

    # Parse sections
    config = EvieConfig(source_path=str(p))
    config.defaults = dict(raw.get("defaults", {}))
    config.mmd = dict(raw.get("mmd", {}))
    config.directories = dict(raw.get("directories", {}))
    config.data_paths = {str(k): str(v)
                         for k, v in dict(raw.get("data_paths", {})).items()}
    config.performance = dict(raw.get("performance", {}))
    config.run = dict(raw.get("run", {}))
    per_label = config.run.get("seg_kw_per_label")
    if isinstance(per_label, dict):
        config.run["seg_kw_per_label"] = {
            str(lbl): _int_key_overrides(dict(sk)) for lbl, sk in per_label.items()
        }

    # Parse profiles — TOML [profile.X] becomes {"profile": {"X": {...}}}
    for name, profile_data in raw.get("profile", {}).items():
        config.profiles[name] = dict(profile_data)
        # Convert musketeer_overrides string keys to int keys
        if "musketeer_overrides" in config.profiles[name]:
            overrides = config.profiles[name]["musketeer_overrides"]
            config.profiles[name]["musketeer_overrides"] = {
                int(k): dict(v) for k, v in overrides.items()
            }

    # Same int-key conversion for defaults
    if "musketeer_overrides" in config.defaults:
        overrides = config.defaults["musketeer_overrides"]
        config.defaults["musketeer_overrides"] = {
            int(k): dict(v) for k, v in overrides.items()
        }

    return config


def _int_key_overrides(seg_kw: Dict[str, Any]) -> Dict[str, Any]:
    """TOML table keys are strings; musketeer_overrides is keyed by int."""
    if "musketeer_overrides" in seg_kw:
        seg_kw["musketeer_overrides"] = {
            int(k): dict(v) for k, v in seg_kw["musketeer_overrides"].items()
        }
    return seg_kw


def _match_directory(img_dir: str, directories: Dict[str, str]) -> Optional[str]:
    """Match img_dir against directory bindings.

    Checks for exact path match first, then suffix match (directory name).
    Returns the profile name or None.
    """
    img_path = Path(img_dir).resolve()
    img_name = img_path.name

    for pattern, profile_name in directories.items():
        # Exact path match
        try:
            if Path(pattern).resolve() == img_path:
                return profile_name
        except (OSError, ValueError):
            pass
        # Suffix/name match
        if pattern == img_name:
            return profile_name

    return None


def resolve_defaults(img_dir: str, config: EvieConfig) -> Dict[str, Any]:
    """Resolve parameter defaults for a given data directory.

    Resolution order:
    1. Directory match -> named profile
    2. Local .evierc in img_dir (not implemented yet, future)
    3. Config [defaults] section
    4. Built-in defaults (returned as empty — caller uses its own)

    Returns a dict with seg and pipeline keys. Missing keys are omitted
    (caller fills in built-in defaults for anything not specified).
    """
    result = {}

    # Start with [defaults]
    result.update(config.defaults)

    # Check directory bindings -> profile override
    profile_name = _match_directory(img_dir, config.directories)
    if profile_name and profile_name in config.profiles:
        result.update(config.profiles[profile_name])

    return result


def resolve_mmd_defaults(config: EvieConfig) -> Dict[str, Any]:
    """Resolve MMD-specific defaults from config.

    Returns a dict with mmd keys (alpha, shuff, r_vals, nre_vals, test).
    """
    return dict(config.mmd)


def save_profile(
    name: str,
    params: Dict[str, Any],
    config_path: Optional[str] = None,
) -> str:
    """Save parameters as a named profile in the config file.

    If the config file doesn't exist, creates it at ~/.evierc.
    If the profile already exists, it is overwritten.

    Returns the path to the config file.
    """
    if config_path is None:
        p = _search_config()
        if p is None:
            p = Path.home() / ".evierc"
    else:
        p = Path(config_path)

    # Load existing config or start fresh
    if p.is_file():
        with open(p, "rb") as f:
            raw = tomllib.load(f)
    else:
        raw = {}

    # Set the profile
    if "profile" not in raw:
        raw["profile"] = {}

    # Clean params for TOML serialization
    clean = {}
    for k, v in params.items():
        if v is None:
            continue
        # Convert tuples to lists for TOML
        if isinstance(v, tuple):
            v = list(v)
        # Convert numpy types if present
        if hasattr(v, 'item'):
            v = v.item()
        clean[k] = v

    # Handle musketeer_overrides — TOML needs string keys
    if "musketeer_overrides" in clean:
        overrides = clean["musketeer_overrides"]
        clean["musketeer_overrides"] = {
            str(k): v for k, v in overrides.items()
        }

    raw["profile"][name] = clean

    # Write TOML manually (tomllib is read-only)
    _write_toml(p, raw)
    return str(p)


def _clean_toml_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Prepare a params dict for TOML serialization: drop Nones, convert
    tuples to lists and numpy scalars to Python scalars."""
    clean: Dict[str, Any] = {}
    for k, v in params.items():
        if v is None:
            continue
        if isinstance(v, tuple):
            v = [list(x) if isinstance(x, (tuple, list)) else x for x in v]
        if hasattr(v, "item"):
            v = v.item()
        clean[k] = v
    return clean


def render_run_config(
    profile_name: str,
    img_dir: str,
    workflow: str,
    seg_kw: Dict[str, Any],
    pipeline: Optional[Dict[str, Any]] = None,
    mmd: Optional[Dict[str, Any]] = None,
    existing_path: Optional[str] = None,
    run: Optional[Dict[str, Any]] = None,
) -> "tuple[dict, str]":
    """Build the .evierc structure capturing one dialed-in run; return
    ``(raw_dict, toml_text)`` without writing anything (dry-run preview).

    With *run*, the file also carries a ``[run]`` table: the workflow, the
    profile, and what a profile cannot hold (ensembles, scale sweep, seed,
    per-subdirectory segmentation).  That makes it a complete description of
    one run, which ``python -m evie --headless --config <file> --dir <data>``
    executes without asking anything.  ``[run]`` is replaced, not merged: a
    config file describes one headless run.

    The written config is also what the interactive quick paths consume:

    - ``[directories]`` binds the dataset's directory NAME to the profile, so
      ``evie --quick --dir /any/machine/path/<name> --config <file>`` resolves
      it regardless of where the data lives (HPC-portable);
    - ``[profile.<name>]`` carries the segmentation params (plus ``r``/
      ``n_re``/``cut`` for g2image) — read via ``resolve_defaults``;
    - ``[mmd]`` carries ``r_vals``/``nre_vals``/``alpha``/``shuff``/``test``
      for mmdg2image — read via ``resolve_mmd_defaults`` (the quick_compare
      path takes these from the section, not the profile).

    When *existing_path* points at a readable .evierc, its content is merged
    (this export updates/adds rather than clobbering other profiles).
    """
    raw: Dict[str, Any] = {}
    if existing_path:
        p = Path(existing_path)
        if p.is_file():
            try:
                with open(p, "rb") as f:
                    raw = tomllib.load(f)
            except Exception:
                raw = {}

    profile = _clean_toml_params(dict(seg_kw))
    if workflow == "g2image" and pipeline:
        profile.update(_clean_toml_params(pipeline))
    raw.setdefault("profile", {})[profile_name] = profile
    raw.setdefault("directories", {})[Path(img_dir).name] = profile_name
    if workflow == "mmdg2image" and mmd:
        raw["mmd"] = _clean_toml_params(mmd)
    if run is not None:
        clean_run = _clean_toml_params(
            {k: v for k, v in run.items() if k != "seg_kw_per_label"})
        per_label = run.get("seg_kw_per_label")
        if per_label:
            clean_run["seg_kw_per_label"] = {
                str(lbl): _clean_toml_params(dict(sk))
                for lbl, sk in per_label.items()}
        raw["run"] = clean_run

    # Provenance (ADR-001 decision 2), matching the .npz stamp in
    # evie.save.save_results.  An exported config is meant to be carried to an
    # HPC machine and re-run later, possibly much later — so it has to say which
    # EVIE wrote it.  Written on every export so a stale hand-edited file is
    # distinguishable from a freshly generated one.
    from evie import __version__
    raw["evie_version"] = __version__

    # Render via the same serializer _write_toml uses, without touching disk.
    return raw, _render_toml(raw)


def save_run_config(
    path: str,
    profile_name: str,
    img_dir: str,
    workflow: str,
    seg_kw: Dict[str, Any],
    pipeline: Optional[Dict[str, Any]] = None,
    mmd: Optional[Dict[str, Any]] = None,
    run: Optional[Dict[str, Any]] = None,
) -> str:
    """Write the run-capturing .evierc built by :func:`render_run_config`
    to *path* (merging with the file if it already exists).  Returns the
    written path."""
    raw, text = render_run_config(profile_name, img_dir, workflow, seg_kw,
                                  pipeline=pipeline, mmd=mmd,
                                  existing_path=path, run=run)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return str(p)


def _write_toml(path: Path, data: dict) -> None:
    """Write a dict as TOML to path (see :func:`_render_toml`)."""
    path.write_text(_render_toml(data), encoding="utf-8")


_BS = chr(92)   # a backslash, spelled so that no escape sequence is needed here
_TOML_SHORT_ESCAPES = {"\b": _BS + "b", "\t": _BS + "t", "\n": _BS + "n",
                       "\f": _BS + "f", "\r": _BS + "r", '"': _BS + '"',
                       _BS: _BS + _BS}


def _toml_basic_string(s: str) -> str:
    """``s`` as a quoted TOML basic string that reads back as exactly ``s``.

    TOML forbids control characters inside a basic string, so each one is
    written as an escape: the short form where TOML has one, otherwise the
    four-digit Unicode escape.  Strings written here can come from folder
    names, and on Linux a folder name may hold a line break; escaping only the
    backslash and the quote wrote such a name raw, and the file then refused
    to load.
    """
    out = []
    for ch in s:
        if ch in _TOML_SHORT_ESCAPES:
            out.append(_TOML_SHORT_ESCAPES[ch])
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append(f"{_BS}u{ord(ch):04X}")
        else:
            out.append(ch)
    return '"' + "".join(out) + '"'


def _render_toml(data: dict) -> str:
    """Serialize a dict as TOML text.

    Uses a simple serializer since tomllib is read-only.
    Handles the subset of TOML we need: scalars, lists, and nested tables.
    """
    lines = []

    import re as _re
    _BARE_KEY = _re.compile(r"^[A-Za-z0-9_-]+$")

    def _format_key(k):
        """Quote a TOML key unless it is a bare key.

        Keys here are user-derived -- dataset names in ``[directories]``,
        display names in ``[data_paths]`` -- so they can contain anything, and
        an unquoted key holding a colon or backslash produces a file that will
        not parse back.

        This surfaced the first time CI ran these tests on Linux:
        ``Path(r"C:\\anywhere\\MPEG7").name`` is ``MPEG7`` on Windows but the
        WHOLE string on POSIX, where a backslash is not a separator, so the key
        became ``C:\\anywhere\\MPEG7``.  The bug was always present; a
        Windows-only test run hid it.
        """
        k = str(k)
        if _BARE_KEY.match(k):
            return k
        return _toml_basic_string(k)

    def _format_value(v):
        if isinstance(v, bool):
            return "true" if v else "false"
        elif isinstance(v, int):
            return str(v)
        elif isinstance(v, float):
            return str(v)
        elif isinstance(v, str):
            # Escape for a TOML basic string.  Windows paths are full of
            # backslashes, which TOML reads as escape sequences -- writing them
            # raw produced a file that would not parse back (or silently
            # mangled the path).  Paths are additionally stored as POSIX-style
            # by the callers, but escaping here keeps any string safe.
            return _toml_basic_string(v)
        elif isinstance(v, (list, tuple)):
            items = ", ".join(_format_value(item) for item in v)
            return f"[{items}]"
        else:
            return repr(v)

    def _write_section(data, prefix=""):
        for key, value in data.items():
            if isinstance(value, dict):
                # Check if it's a table of tables (nested dicts)
                has_nested = any(isinstance(v, dict) for v in value.values())
                if has_nested:
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, dict):
                            section = f"{prefix}{key}.{sub_key}" if prefix else f"{key}.{sub_key}"
                            lines.append(f"\n[{section}]")
                            _write_section(sub_value)
                        else:
                            # Scalar in a section that also has nested tables
                            pass
                else:
                    section = f"{prefix}{key}" if prefix else key
                    lines.append(f"\n[{section}]")
                    for k, v in value.items():
                        lines.append(f'{_format_key(k)} = {_format_value(v)}')
            else:
                if not prefix:
                    # Top-level scalar (unusual in our format but handle it)
                    lines.append(f'{_format_key(key)} = {_format_value(value)}')

    # Top-level scalars FIRST.  In TOML a bare key belongs to whichever table
    # precedes it, so emitting these after a [section] header would silently
    # reparent them (e.g. evie_version becoming directories.evie_version).
    # They were previously dropped outright: the "remaining sections" pass
    # below only handles dicts, so a top-level scalar never reached the file.
    for key, value in data.items():
        if not isinstance(value, dict):
            lines.append(f'{_format_key(key)} = {_format_value(value)}')

    def _write_table(path, table):
        """A table's scalars, then its sub-tables, recursively.  Scalars must
        come first: in TOML a bare key belongs to the most recent header."""
        lines.append(f"\n[{path}]")
        for k, v in table.items():
            if not isinstance(v, dict):
                lines.append(f"{_format_key(k)} = {_format_value(v)}")
        for k, v in table.items():
            if isinstance(v, dict):
                _write_table(f"{path}.{_format_key(k)}", v)

    # [run] first: it is the headline of a file written for a headless run
    if isinstance(data.get("run"), dict):
        _write_table("run", data["run"])

    # Write top-level sections in order
    section_order = ["defaults", "mmd", "directories", "data_paths",
                     "performance"]

    for section in section_order:
        if section in data and isinstance(data[section], dict):
            lines.append(f"\n[{section}]")
            for k, v in data[section].items():
                if not isinstance(v, dict):
                    lines.append(f'{_format_key(k)} = {_format_value(v)}')

    # Write profiles
    if "profile" in data:
        for prof_name, prof_data in data["profile"].items():
            lines.append(f"\n[profile.{prof_name}]")
            for k, v in prof_data.items():
                if isinstance(v, dict):
                    # Nested table (musketeer_overrides)
                    for sub_k, sub_v in v.items():
                        lines.append(f"\n[profile.{prof_name}.{k}.{sub_k}]")
                        for kk, vv in sub_v.items():
                            lines.append(f"{_format_key(kk)} = {_format_value(vv)}")
                else:
                    lines.append(f"{_format_key(k)} = {_format_value(v)}")

    # Write remaining sections not in order
    for key, value in data.items():
        if key in section_order or key in ("profile", "run"):
            continue
        if isinstance(value, dict):
            lines.append(f"\n[{key}]")
            for k, v in value.items():
                if not isinstance(v, dict):
                    lines.append(f'{_format_key(k)} = {_format_value(v)}')

    return "\n".join(lines).strip() + "\n"


def save_performance_setting(
    key: str,
    value: Any,
    config_path: Optional[str] = None,
    *,
    extra: Optional[Dict[str, Any]] = None,
) -> str:
    """Write a single ``[performance]`` setting to the config file.

    If the config file doesn't exist, creates one at ``~/.evierc``.  When
    ``extra`` is supplied, those keys are written into ``[performance]``
    alongside ``key``/``value`` (used by the calibration script to record a
    timestamp and machine identifier so the recorded value remains
    interpretable).

    Returns the path to the config file.
    """
    if config_path is None:
        p = _search_config()
        if p is None:
            p = Path.home() / ".evierc"
    else:
        p = Path(config_path)

    if p.is_file():
        with open(p, "rb") as f:
            raw = tomllib.load(f)
    else:
        raw = {}

    perf = dict(raw.get("performance", {}))
    perf[key] = value
    if extra:
        for k, v in extra.items():
            perf[k] = v
    raw["performance"] = perf

    _write_toml(p, raw)
    return str(p)


def save_data_path(name: str, path: str,
                   config_path: Optional[str] = None,
                   *, remove: bool = False) -> str:
    """Remember (or forget) a user data directory in ``[data_paths]``.

    Makes image directories outside the repository data root reachable from the
    dashboard, and persists a location typed once.  Stored as
    ``display name -> path``, mirroring ``[directories]``.

    The path is written POSIX-style: a Windows path is full of backslashes and
    TOML basic strings read those as escapes.  ``_format_value`` escapes them
    too, but storing forward slashes keeps the file readable and Windows
    accepts them everywhere.

    Returns the path to the config file.
    """
    if config_path is None:
        p = _search_config()
        if p is None:
            p = Path.home() / ".evierc"
    else:
        p = Path(config_path)

    if p.is_file():
        with open(p, "rb") as f:
            raw = tomllib.load(f)
    else:
        raw = {}

    entries = dict(raw.get("data_paths", {}))
    if remove:
        entries.pop(str(name), None)
    else:
        entries[str(name)] = Path(path).as_posix()
    raw["data_paths"] = entries

    _write_toml(p, raw)
    return str(p)


def apply_performance_overrides(config: EvieConfig) -> Dict[str, Any]:
    """Apply ``[performance]`` settings to runtime modules.

    Today this only touches the SRQD multiprocess threshold; future perf
    settings would extend this mapping.  Returns a dict of
    ``{key: applied_value}`` so callers can surface the change in a startup
    banner or notification.

    Marks :mod:`evie.planar_curves.parallel`'s lazy-autoload flag as done,
    so ``select_backend`` does not re-load the config on its first
    dispatch.  Standalone scripts that bypass EVIE's startup will hit the
    autoload path on their first SRQD call instead.
    """
    applied: Dict[str, Any] = {}
    perf = config.performance or {}

    from evie.planar_curves import parallel as _parallel
    _parallel._threshold_autoloaded = True

    threshold = perf.get("srqd_mp_threshold")
    if threshold is not None:
        try:
            n = int(threshold)
        except (TypeError, ValueError):
            warnings.warn(
                f"Ignoring non-integer [performance] srqd_mp_threshold: {threshold!r}"
            )
        else:
            _parallel._MULTIPROCESS_THRESHOLD_N = n
            applied["srqd_mp_threshold"] = n
    return applied


def list_profiles(config: EvieConfig) -> List[str]:
    """Return names of all defined profiles."""
    return sorted(config.profiles.keys())


def get_profile(config: EvieConfig, name: str) -> Optional[Dict[str, Any]]:
    """Return a named profile's parameters, or None if not found."""
    return config.profiles.get(name)
