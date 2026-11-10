"""
The ice-EBSD fetch script and the data README describe the same scans.

``scripts/fetch_ice_ebsd.sh`` pins every download by SHA-256, and
``data/ice_ebsd/README.md`` documents which scan belongs to which strain
series. Nothing runs the script in CI (``--series`` downloads 1.87 GB), so
these checks read both files as text:

- a scan listed twice in the script carries the same file id and pin both
  times, so the two entries cannot accept different bytes;
- the strain-series table in the README and ``SERIES_FILES`` name the same
  scans in the same order;
- each series' strains really do increase, as the table's heading says;
- the baselines table in the README and ``BASELINE_FILES`` name the same
  scans, and ``--series`` fetches them.
"""

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "fetch_ice_ebsd.sh"
README = REPO / "data" / "ice_ebsd" / "README.md"

pytestmark = pytest.mark.skipif(
    not (SCRIPT.is_file() and README.is_file()),
    reason="needs the repository checkout, not an installed package",
)


def _entries(array):
    """Parse one bash array of name|subdir|id|MB|sha256 strings."""
    text = SCRIPT.read_text(encoding="utf-8")
    m = re.search(rf"^{array}=\(\n(.*?)^\)", text, re.MULTILINE | re.DOTALL)
    assert m, f"{array} not found in {SCRIPT.name}"
    rows = re.findall(r'^\s*"([^"]*)"\s*$', m.group(1), re.MULTILINE)
    return [dict(zip(("name", "subdir", "fid", "mb", "sha"), r.split("|"))) for r in rows]


def _series_table():
    """(scans, strains) per row of the README's strain-series table."""
    text = README.read_text(encoding="utf-8")
    section = text.split("## Strain series", 1)[1].split("\n## ", 1)[0]
    rows = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"[−-]?\d+ °C", cells[0]):
            scans = [s.strip() for s in cells[2].split(",")]
            strains = [float(s) for s in cells[3].split(",")]
            rows.append((scans, strains))
    return rows


def _baseline_table():
    """Baseline scan names, in order, from the README's baselines table."""
    text = README.read_text(encoding="utf-8")
    section = text.split("### Baselines", 1)[1].split("\n## ", 1)[0]
    names = []
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0].startswith(("PIL", "OIL")):
            names.append(cells[1])
    return names


def test_series_entries_are_well_formed():
    series = _entries("SERIES_FILES")
    baselines = _entries("BASELINE_FILES")
    assert len(series) == 19
    assert len(baselines) == 2
    assert len({e["name"] for e in series + baselines}) == 21
    for e in series + baselines:
        assert e["name"].endswith(".ctf"), e["name"]
        assert e["subdir"] == "", f"{e['name']}: the series directory is flat"
        assert re.fullmatch(r"\d+", e["fid"]), e
        assert re.fullmatch(r"[0-9a-f]{64}", e["sha"]), e


def test_a_scan_listed_twice_has_one_id_and_one_pin():
    seen = {}
    for array in ("CORE_FILES", "EXTRA_FILES", "SERIES_FILES", "BASELINE_FILES"):
        for e in _entries(array):
            first = seen.setdefault(e["name"], (array, e["fid"], e["sha"]))
            assert (e["fid"], e["sha"]) == first[1:], (
                f"{e['name']} is pinned differently in {first[0]} and {array}"
            )


def test_readme_table_and_script_name_the_same_scans_in_order():
    rows = _series_table()
    assert len(rows) == 4, "expected the four series rows"
    documented = [f"{s}.ctf" for scans, _ in rows for s in scans]
    fetched = [e["name"] for e in _entries("SERIES_FILES")]
    assert documented == fetched


def test_each_series_is_ordered_by_increasing_strain():
    for scans, strains in _series_table():
        assert len(scans) == len(strains), scans
        assert all(a < b for a, b in zip(strains, strains[1:])), (scans, strains)


def test_readme_and_script_name_the_same_baselines():
    documented = [f"{s}.ctf" for s in _baseline_table()]
    assert documented == [e["name"] for e in _entries("BASELINE_FILES")]


def test_series_fetch_includes_the_baselines():
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'files=("${SERIES_FILES[@]}" "${BASELINE_FILES[@]}")' in text
