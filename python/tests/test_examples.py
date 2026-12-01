"""The worked examples must keep working.

An example that has stopped running is a documentation defect: it tells a reader
to type something that fails. Nothing else in the suite exercises `examples/`,
so without this gate the whole directory rots the first time a signature moves,
and the failure surfaces to a reviewer rather than to CI.

This runs the examples through `run_all.py --fast`, the same entry point the
README documents, rather than importing their internals. What is tested is the
thing a reader actually does.

⚠ `--fast` is not cosmetic here. It shrinks parameters *and* crops the solar
frames, which is what keeps this to about half a minute; the full run is roughly
twice that. The crop is scoped to the solar dataset -- it is meaningless on the
256x256 MPEG7 silhouettes and applying it there produced zero curves and six
failures, which is the bug this gate caught on its first run.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = REPO / "examples" / "python"
RUN_ALL = EXAMPLES / "run_all.py"

pytestmark = pytest.mark.skipif(
    not RUN_ALL.is_file(),
    reason="examples/ is not present in this tree",
)


def _needs_data() -> str | None:
    """The examples read shipped demo data; say plainly if it is missing.

    Only the solar sets are required. `data/MPEG7` was listed here too, but no
    example reads it -- both tracks run on `data/sun` and `data/sun_temporal`
    -- and the silhouettes are fetched rather than shipped, so requiring them
    skipped this whole gate on any clone that had not run
    `scripts/fetch_mpeg7.sh`.
    """
    for rel in ("data/sun", "data/sun_temporal"):
        if not (REPO / rel).is_dir():
            return f"{rel} is not present"
    return None


def test_run_all_discovers_both_tracks():
    """Both workflow tracks are found, and numbering is contiguous.

    Cheap enough to run always, and it catches a whole example file being
    deleted or misnamed -- which `run_all` would otherwise report as a clean
    pass over whatever remains.
    """
    sys.path.insert(0, str(EXAMPLES))
    try:
        import run_all
    finally:
        sys.path.pop(0)

    scripts = run_all.discover([])
    tracks = {p.parent.name for p in scripts}
    assert tracks == {"g2image", "mmdg2image"}, tracks

    for track, expected in (("g2image", 10), ("mmdg2image", 7)):
        names = sorted(p.name for p in scripts if p.parent.name == track)
        assert len(names) == expected, f"{track}: {names}"
        numbers = [int(n[:2]) for n in names]
        assert numbers == list(range(1, expected + 1)), \
            f"{track} numbering is not contiguous: {numbers}"


@pytest.mark.slow
def test_every_example_runs():
    """The whole suite, through the documented entry point.

    Asserted on the exit status, which `run_all` sets from the per-example
    results, and on the summary line -- so a runner that silently skipped
    everything and exited 0 would still fail here.
    """
    missing = _needs_data()
    if missing:
        pytest.skip(missing)

    env = dict(os.environ)
    env.pop("EVIE_EXAMPLES_INTERACTIVE", None)   # force the headless backend
    # Output to a pipe on Windows: the system code page, not UTF-8.  An
    # example printing a character outside cp1252 crashes there, so make
    # every runner see the same pipe (RC5, 2026-11-30).
    env.pop("PYTHONUTF8", None)
    env["PYTHONIOENCODING"] = "cp1252"

    proc = subprocess.run(
        [sys.executable, str(RUN_ALL), "--fast"],
        capture_output=True, encoding="cp1252", errors="replace",
        cwd=str(REPO), env=env, timeout=900,
    )

    tail = "\n".join(proc.stdout.splitlines()[-30:])
    assert proc.returncode == 0, (
        f"run_all.py --fast exited {proc.returncode}\n"
        f"--- stdout tail ---\n{tail}\n--- stderr tail ---\n"
        + "\n".join(proc.stderr.splitlines()[-30:])
    )
    assert "17/17 passed" in proc.stdout, (
        "expected all 17 examples to pass; summary was:\n" + tail)
