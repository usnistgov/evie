"""Run every worked example, in order, in one process.

One process is deliberate: `_shared.segmented()` is memoised per process, so the
whole suite segments the image once instead of once per example. Run an example
on its own and it pays that cost itself -- the examples stay independent, the
runner just avoids repeating the expensive part.

    python examples/python/run_all.py            # everything
    python examples/python/run_all.py --fast     # smaller parameters, for CI
    python examples/python/run_all.py g2image    # one track
    python examples/python/run_all.py 03 06      # by number

Exit status is non-zero if any example fails, which is what makes this usable as
a gate: an example that stops running is a documentation defect, and it should
break the build rather than rot quietly.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACKS = ("g2image", "mmdg2image")


def discover(selectors: list[str]) -> list[Path]:
    """Example scripts matching the selectors, in track then numeric order."""
    found: list[Path] = []
    for track in TRACKS:
        d = HERE / track
        if d.is_dir():
            found.extend(sorted(d.glob("[0-9][0-9]_*.py")))
    if not selectors:
        return found
    keep = []
    for p in found:
        hay = f"{p.parent.name}/{p.name}"
        if any(s.lower() in hay.lower() for s in selectors):
            keep.append(p)
    return keep


def run_one(path: Path) -> tuple[bool, float, str]:
    """Import the script and call its ``main()``. Returns (ok, seconds, error)."""
    name = f"example_{path.parent.name}_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        return False, 0.0, f"could not load {path}"

    module = importlib.util.module_from_spec(spec)
    start = time.time()
    try:
        spec.loader.exec_module(module)
        module.main()
        return True, time.time() - start, ""
    except Exception:                                  # noqa: BLE001
        return False, time.time() - start, traceback.format_exc()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("selectors", nargs="*",
                    help="substrings to match, e.g. 'g2image' or '03'")
    ap.add_argument("--fast", action="store_true",
                    help="smaller parameters; same code paths, less waiting")
    args = ap.parse_args()

    if args.fast:
        # Set before anything imports _shared, which reads it at import time.
        os.environ["EVIE_EXAMPLES_FAST"] = "1"

    scripts = discover(args.selectors)
    if not scripts:
        print(f"no examples matched {args.selectors}", file=sys.stderr)
        return 2

    print(f"running {len(scripts)} example(s)"
          f"{' (fast)' if args.fast else ''}\n")

    results = []
    for path in scripts:
        ok, secs, err = run_one(path)
        results.append((path, ok, secs))
        if not ok:
            print(f"\n!!! {path.parent.name}/{path.name} FAILED\n{err}",
                  file=sys.stderr)

    print(f"\n{'=' * 72}\nsummary\n{'=' * 72}")
    failed = 0
    for path, ok, secs in results:
        status = "ok  " if ok else "FAIL"
        failed += not ok
        print(f"  {status}  {secs:6.1f}s  {path.parent.name}/{path.name}")

    total = sum(s for _, _, s in results)
    print(f"\n{len(results) - failed}/{len(results)} passed in {total:.1f}s")
    if failed:
        print(f"{failed} example(s) FAILED", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
