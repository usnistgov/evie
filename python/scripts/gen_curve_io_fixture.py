"""
Generate (and verify) the fixtures for the parity test for curve-ensemble I/O.

Two directions, because parity is not one-way:

    python python/scripts/gen_curve_io_fixture.py
    octave --no-gui --quiet matlab/Img_Seg/check_curve_io_parity.m
    python python/scripts/gen_curve_io_fixture.py --verify

Pass 1 writes the CSVs, a packed ``.mat``, and an ``expected.mat`` of the
values MATLAB must reproduce. The Octave gate reads them, asserts agreement,
and writes ``from_matlab.mat``. Pass 2 reads that back and checks Python sees
what Octave wrote.

The three things this is really guarding are listed in
``check_curve_io_parity.m``; the sharpest is the **offset base**. Offsets are
0-based on disk in both languages and MATLAB adds the 1 when slicing. Store them
1-based on one side and the same file means two different things -- every curve
shifted by a point, silently, with no error anywhere.

Author: Claude Code
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_PY = Path(__file__).resolve().parents[1]
if str(REPO_PY) not in sys.path:
    sys.path.insert(0, str(REPO_PY))

FIXTURES = REPO_PY / "tests" / "fixtures" / "curve_io"


def _closed(n=30, r=1.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    p = np.column_stack([r * np.cos(t), r * np.sin(t)])
    return np.vstack([p, p[0:1]])


def _open(n=25):
    t = np.linspace(0, np.pi, n)
    return np.column_stack([np.cos(t), np.sin(t)])


def generate() -> int:
    from scipy.io import savemat
    from evie.curve_io import split_by_closure, write_curves_mat, read_curves_mat

    FIXTURES.mkdir(parents=True, exist_ok=True)
    closed_pts, open_pts = _closed(), _open()

    np.savetxt(FIXTURES / "closed.csv", closed_pts, delimiter=",")
    np.savetxt(FIXTURES / "open.csv", open_pts, delimiter=",")
    # A closed polygon WITHOUT its seam point. Both languages must read this as
    # OPEN -- they genuinely cannot tell it from an arc, and agreeing to be
    # wrong together is the parity that matters here.
    np.savetxt(FIXTURES / "noseam.csv", closed_pts[:-1], delimiter=",")

    curves = [_closed(30), _open(25), _closed(40, 2.0), _open(15)]
    flags = [True, False, True, False]
    labels = ["A", "A", "B", "B"]
    write_curves_mat(FIXTURES / "from_python.mat", curves, flags, labels=labels,
                     meta={"surface": "python"})

    # A stored flag that contradicts the geometry.
    write_curves_mat(FIXTURES / "flagged.mat", [closed_pts[:-1]], [True])

    # Something that is a .mat but not ours.
    savemat(str(FIXTURES / "generic.mat"), {"foo": np.arange(5.0),
                                            "bar": np.eye(3)})

    ens = read_curves_mat(FIXTURES / "from_python.mat")
    parts = split_by_closure(ens)

    expected = {
        "n_closed_pts": len(closed_pts),
        "closed_pts": closed_pts,
        "n_curves": len(curves),
        "closed": np.array(flags, dtype=bool).reshape(-1, 1),
        "labels": np.array(labels, dtype=object).reshape(-1, 1),
        "n_split_closed": len(parts["closed"]),
        "n_split_open": len(parts["open"]),
    }
    for i, c in enumerate(curves, start=1):
        expected[f"curve{i}"] = c
    savemat(str(FIXTURES / "expected.mat"), expected)

    print(f"wrote fixtures to {FIXTURES}")
    for p in sorted(FIXTURES.iterdir()):
        print(f"  {p.name:20s} {p.stat().st_size / 1024:7.1f} KB")
    print("\nnow run:  octave --no-gui --quiet "
          "matlab/Img_Seg/check_curve_io_parity.m")
    return 0


def verify() -> int:
    """Read what Octave wrote and check Python agrees."""
    from evie.curve_io import read_curves_mat, split_by_closure

    src = FIXTURES / "from_matlab.mat"
    if not src.is_file():
        print(f"{src} not found -- run the Octave gate first", file=sys.stderr)
        return 1

    want = read_curves_mat(FIXTURES / "from_python.mat")
    got = read_curves_mat(src)

    checks = []
    checks.append(("curve count", len(got) == len(want)))
    checks.append(("closure flags", list(got.closed) == list(want.closed)))
    checks.append(("labels", got.labels == want.labels))
    same_pts = (len(got) == len(want) and all(
        a.shape == b.shape and np.allclose(a, b, atol=1e-12)
        for a, b in zip(got.curves, want.curves)))
    checks.append(("every point survives the round trip", same_pts))
    gp, wp = split_by_closure(got), split_by_closure(want)
    checks.append(("split agrees",
                   {k: len(v) for k, v in gp.items()} ==
                   {k: len(v) for k, v in wp.items()}))

    print(f"Python <- Octave round trip ({src.name}):")
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    failed = [n for n, ok in checks if not ok]
    if failed:
        print(f"\n{len(failed)} check(s) failed", file=sys.stderr)
        return 1
    print("\nPASS -- an ensemble crosses surfaces unchanged in both directions.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--verify", action="store_true",
                    help="read from_matlab.mat and check Python agrees")
    args = ap.parse_args()
    return verify() if args.verify else generate()


if __name__ == "__main__":
    raise SystemExit(main())
