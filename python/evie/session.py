"""Session state persistence for EVIE.

Provides loading and saving of session records with JSON‑schema validation and
atomic writes to protect against corruption.
"""

import json
import warnings
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import jsonschema

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class SessionRecord:
    """One completed EVIE workflow run."""
    timestamp: str
    workflow: str          # "g2_image" or "mmd_g2_image"
    img_dir: str
    n_shapes: int
    r: int
    n_re: int
    summary: str           # one-line human summary
    seg_kw: Optional[Dict] = None       # segmentation params for replay
    pipeline_kw: Optional[Dict] = None  # pipeline/mmd params for replay
    seg_kw2: Optional[Dict] = None      # second‑dir seg params (MMD recovery)
    img_dir2: Optional[str] = None      # second directory (MMD recovery)
    # Per-subdirectory segmentation params (mmd workflow opt-in).  Maps
    # subdir label → seg_kw dict.  When set, takes precedence over seg_kw.
    seg_kw_per_label: Optional[Dict[str, Dict]] = None

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _default_path() -> Path:
    """Default session file — ``<results_dir>/evie_sessions.json``.

    Delegates to :func:`evie.save.results_dir` rather than repeating the path
    hop; see that function for why an installed wheel needs different handling
    from a clone.
    """
    from .save import results_dir
    return results_dir() / "evie_sessions.json"

# Load the JSON schema for session validation.
#
# This file is shipped via `[tool.setuptools.package-data] "evie.schemas"`.  If
# that declaration is ever dropped the schema is absent from the wheel, the
# else-branch fires, and _validate_session() silently validates nothing --
# which is exactly what happened before it was declared.  Failing closed is not
# an option (a missing schema should not stop someone loading their own saved
# sessions), so the guard is a loud warning plus a packaging test.
_schema_path = Path(__file__).resolve().parent / "schemas" / "session_schema.json"
if _schema_path.is_file():
    with open(_schema_path, "r", encoding="utf-8") as f:
        SESSION_SCHEMA = json.load(f)
else:
    warnings.warn(
        f"session_schema.json not found at {_schema_path}; session records "
        "will NOT be validated. This means the installed package is missing "
        "its packaged data -- reinstall, and report it if it persists.",
        RuntimeWarning,
        stacklevel=2,
    )
    SESSION_SCHEMA = {}

def _validate_session(record: Dict) -> None:
    """Validate a session record against the JSON schema.
    Raises ``jsonschema.ValidationError`` on failure.
    """
    if SESSION_SCHEMA:
        jsonschema.validate(instance=record, schema=SESSION_SCHEMA)

def _atomic_write(path: Path, data: str) -> None:
    """Write ``data`` atomically to ``path``.
    Writes to a temporary file in the same directory then renames.
    """
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(data, encoding="utf-8")
    tmp_path.replace(path)

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_sessions(path: Optional[Path] = None) -> List[SessionRecord]:
    """Load all session records from disk, validating each against the schema.
    Back‑compat defaults are added for missing optional fields.
    Invalid records are skipped.
    """
    path = path or _default_path()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        records: List[SessionRecord] = []
        for rec in data:
            if not isinstance(rec, dict):
                continue
            # Back‑compat defaults for optional fields
            rec.setdefault("seg_kw", None)
            rec.setdefault("pipeline_kw", None)
            rec.setdefault("seg_kw2", None)
            rec.setdefault("img_dir2", None)
            rec.setdefault("seg_kw_per_label", None)
            try:
                _validate_session(rec)
            except jsonschema.ValidationError:
                continue
            records.append(SessionRecord(**rec))
        return records
    except (json.JSONDecodeError, TypeError, KeyError):
        return []


def save_session(record: SessionRecord, path: Optional[Path] = None) -> None:
    """Append a session record to disk using an atomic write."""
    path = path or _default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions(path)
    sessions.append(record)
    data = json.dumps([asdict(r) for r in sessions], indent=2)
    _atomic_write(path, data)

# ---------------------------------------------------------------------------
# Additional helper functions retained from original implementation
# ---------------------------------------------------------------------------

def format_latest(sessions: List[SessionRecord]) -> str:
    """Format the most recent session as a one-line banner string."""
    if not sessions:
        return ""
    s = sessions[-1]
    return f"Last session: {s.timestamp[:10]} -- {s.summary}"


def get_replayable(sessions: List[SessionRecord]):
    """Return the most recent session that has stored params for replay.

    Returns None if no session has replay data.
    """
    for s in reversed(sessions):
        if s.seg_kw is not None and s.pipeline_kw is not None:
            return s
    return None


def get_replayable_by_workflow(sessions: List[SessionRecord]):
    """Return the most recent replayable session per workflow type.

    Returns a dict keyed by workflow name ("g2_image", "mmd_g2_image"),
    containing at most one entry per workflow.
    """
    result: Dict[str, SessionRecord] = {}
    for s in reversed(sessions):
        if s.seg_kw is None or s.pipeline_kw is None:
            continue
        if s.workflow not in result:
            result[s.workflow] = s
        if len(result) == 2:
            break
    return result


def format_replay_table(rec: SessionRecord):
    """Build a Rich Table summarizing a replayable session.

    Returns a ``rich.table.Table`` ready for ``console.print()``.
    """
    from pathlib import Path
    from rich.table import Table

    dir_name = Path(rec.img_dir).name

    if rec.workflow == "g2_image":
        title = f"G2Image — {dir_name}/"
    else:
        title = f"mmdG2Image — {dir_name}/"

    tbl = Table(title=title, show_header=True, header_style="table.header",
                expand=False, padding=(0, 1))
    tbl.add_column("Parameter", style="table.label", no_wrap=True)
    tbl.add_column("Value")

    # Common info
    tbl.add_row("Directory", rec.img_dir)
    tbl.add_row("Date", rec.timestamp[:19])

    if rec.workflow == "mmd_g2_image":
        tbl.add_row("Previous result", rec.summary)

    # Segmentation params
    def _add_seg_rows(tbl, sk, prefix=""):
        label = f"{prefix} " if prefix else ""
        tbl.add_row(f"{label}Seg method", str(sk.get("seg_type", "?")))
        tbl.add_row(f"{label}Seg scale", str(sk.get("scale", "?")))
        tbl.add_row(f"{label}Min arc length", str(sk.get("min_arc", "?")))
        if sk.get("sub_reg"):
            tbl.add_row(f"{label}Sub-region", str(sk["sub_reg"]))

    if rec.seg_kw_per_label:
        # Per-subdirectory methods (mmd opt-in)
        for sub_label, sk in rec.seg_kw_per_label.items():
            _add_seg_rows(tbl, sk, prefix=f"{sub_label}:")
    elif rec.seg_kw:
        if rec.seg_kw2:
            _add_seg_rows(tbl, rec.seg_kw, prefix="Dir 1")
        else:
            _add_seg_rows(tbl, rec.seg_kw)

    # Second-directory seg params (MMD recovery)
    if rec.seg_kw2:
        if rec.img_dir2:
            tbl.add_row("Directory 2", rec.img_dir2)
        _add_seg_rows(tbl, rec.seg_kw2, prefix="Dir 2")

    # Pipeline / MMD params
    if rec.pipeline_kw:
        pk = rec.pipeline_kw
        if rec.workflow == "g2_image":
            tbl.add_row("r", str(pk.get("r", "?")))
            tbl.add_row("n_re", str(pk.get("n_re", "?")))
            tbl.add_row("Cut locus", str(pk.get("cut", "?")))
        else:
            tbl.add_row("r_vals", str(pk.get("r_vals", "?")))
            tbl.add_row("nre_vals", str(pk.get("nre_vals", "?")))
            tbl.add_row("Alpha", str(pk.get("alpha", "?")))
            tbl.add_row("Permutations", str(pk.get("shuff", "?")))
            tbl.add_row("Test", str(pk.get("test", "?")))

    return tbl
