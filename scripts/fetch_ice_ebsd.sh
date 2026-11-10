#!/usr/bin/env bash
# fetch_ice_ebsd.sh — fetch the published ice EBSD dataset used to validate the
# EBSD modality and to drive the dashboard demo.
#
# Source (CC BY 4.0):
#   Fan, Sheng; Prior, David J.; Cross, Andrew J.; Goldsby, David L.;
#   Hager, Travis; Negrini, Marianne; Qi, Chao (2020). "EBSD data for synthetic
#   polycrystalline pure water ice samples deformed at high homologous
#   temperatures." figshare. doi:10.6084/m9.figshare.13456550
#
# The .ctf files are gitignored (26-486 MB each, too large to keep in git), so
# this script is how a fresh clone reproduces the dataset rather than syncing
# it through git.
#
# Downloads into <repo>/data/ice_ebsd/{undeformed,deformed}/ so the dashboard
# sees a two-group dataset and the mmdG2Image workflow is available.
#
# Usage:
#   ./scripts/fetch_ice_ebsd.sh [options]
#
# Options:
#   -d, --dir DIR   Output directory (default: <repo>/data/ice_ebsd, or
#                   <repo>/data/ice_ebsd_series with --series)
#   -a, --all       Also fetch the remaining deformed scans (adds ~130 MB)
#   -s, --series    Fetch the 19 scans of the four strain series and their two
#                   undeformed baselines instead (~1.87 GB), flat, into
#                   data/ice_ebsd_series/. Which scan has which temperature and
#                   strain, and where those values are published:
#                   data/ice_ebsd/README.md
#   -h, --help      Show this help and exit.
#
# Requires: curl, and sha256sum or shasum (every download is verified).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR=""
FETCH_ALL=0
FETCH_SERIES=0

# figshare file ids, resolved from the article's public API record
# (`GET https://api.figshare.com/v2/articles/13456550`, version 2, 42 files).
# name|subdir|figshare file id|approx MB|sha256
#
# The SHA-256 of each file is pinned: a download that does not match is
# discarded, so a changed or substituted file is never used. Each value was
# recorded from a copy whose MD5 matched the `computed_md5` figshare publishes
# for that file.
#
# PIL184 is CORE, not extra, because notebooks/07_tda_bifiltration.ipynb runs on
# it: it is the scan behind the published bifiltration figures, so a reader who
# runs the plain command must end up able to reproduce them. It costs the same
# ~40 MB as PIL176 and comes from the same CC BY 4.0 article.
CORE_FILES=(
  "Undeformed_medium-grained.ctf|undeformed|25843976|26|028fb681cbb60787c168801615ef5c7d1d40479fc98d77739a547a5007e13554"
  "PIL176.ctf|deformed|25843901|40|410680811cd0e30f303322741334ea0c787d09ee7bf319bd3ec918bb6466a59b"
  "PIL184.ctf|deformed|25843919|40|80c509620ee9f7f51b47a893c89fc4d0a2eb7a8ce4b9a1aab8f691241e5a6b33"
)
EXTRA_FILES=(
  "PIL177.ctf|deformed|25843904|41|0577dafd51d914b2053472c2d699723bf6b8ac1ce77d20eb85ddabd4f9006564"
  "PIL178.ctf|deformed|25843907|41|4e09e6992fd2a356103677f060a2552654a95a29404ba3062f2d39a892fafe65"
  "PIL185.ctf|deformed|25843925|42|7e43feb9bae23ea90ec29cea11483200094599b0a1afedc349a7a9bb010882a7"
  "Undeformed_fine-grained_Vaughan.crc|undeformed|25843973|9|5ab184c1c9424d7f50c6383651b48b20956d506630f607d2125f8f55d156d3a6"
)
# The strain series, grouped by series and ordered by increasing strain. The
# subdir field is empty: the series directory is flat, and the series a scan
# belongs to is documented in data/ice_ebsd/README.md rather than encoded in
# the layout. Five of these scans also appear above; their pins must agree.
SERIES_FILES=(
  # -10 C, constant displacement rate, fine-grained (Fan et al. 2020, Table 1)
  "PIL176.ctf||25843901|40|410680811cd0e30f303322741334ea0c787d09ee7bf319bd3ec918bb6466a59b"
  "PIL163.ctf||25843877|57|57ec995ea67cdbd4a313a645b3d212012f3376a6fba705f3ac277c2560912354"
  "PIL178.ctf||25843907|41|4e09e6992fd2a356103677f060a2552654a95a29404ba3062f2d39a892fafe65"
  "PIL177.ctf||25843904|41|0577dafd51d914b2053472c2d699723bf6b8ac1ce77d20eb85ddabd4f9006564"
  "PIL007.ctf||25843865|49|947db783e318354ecc55f6c599bc2cd6a628a39b69807f9c55e8efde3a99a7e6"
  # -20 C
  "PIL254.ctf||25843934|90|b23d0749f285439ad6ee36dcb388e247417d8f3adfa6bb7390b3efbf6c0e19fb"
  "PIL182.ctf||25843913|41|8dae6295b072f12330c251314e54191fabb0a289053e47e69e1f43978afd65c0"
  "PIL184.ctf||25843919|40|80c509620ee9f7f51b47a893c89fc4d0a2eb7a8ce4b9a1aab8f691241e5a6b33"
  "PIL185.ctf||25843925|42|7e43feb9bae23ea90ec29cea11483200094599b0a1afedc349a7a9bb010882a7"
  "PIL255.ctf||25843937|135|ed2ca2f3acb3ff84a0e10481e3584a1025451b866342a57a5a6bc0ff9b222147"
  # -30 C
  "PIL165.ctf||25843892|278|e7b08683ef561c47279a17591c315dac879f7f7ba119f67a5e78b1f9d413e4d8"
  "PIL162.ctf||25843874|57|99e28be6b8a7552e6ffe36af53d0c715d657a170cc038a6cf1be6481f780e8aa"
  "PIL164.ctf||25843880|38|6797e3ac33f43c45c0cdedf87a3faf4156682cc3c11b2e596cde622a7c63fd3c"
  "PIL166.ctf||25843895|58|aaea84164b6bc28af6bc40e115d35b916f887c1e92b9b01b9026b54115ec5e49"
  "PIL268.ctf||25843961|106|2048e04b555db2b11791ba3ceb2e80b2eb39ecf5efaf5bad57b654744f2b3850"
  # -4 C, constant load, medium-grained (Fan et al. 2021, Table 1)
  "OIL009.ctf||25843862|47|13be1520af5dc892caec25341d1583bbb2e519a15d3f7b9546be33d51fd082ca"
  "OIL008.ctf||25843853|59|d623555e08424cbbded742e05bb2567499cce307dc7b6baeae808251029a926f"
  "OIL007.ctf||25843850|36|076d03f15a9d86acd5d04d659d4ae2b957f572f56cba79dc8700e01b528e0955"
  "OIL006.ctf||25843847|37|89b0c8974d7fbd39fcfeeb7f440d0a84cde66e20b303cb4831e413fad4300ae6"
)
# The strain-0 baselines, fetched with the series into the same flat
# directory: one undeformed sample per family, matched by grain-size class and
# EBSD step (fine-grained at 5 um for PIL, medium-grained at 30 um for OIL).
BASELINE_FILES=(
  "undeformed_fine-grained.ctf||25843967|464|9650189394020c9eec9679b3dff8ffb64ea667773c55375392012a96f7457da4"
  "Undeformed_medium-grained.ctf||25843976|26|028fb681cbb60787c168801615ef5c7d1d40479fc98d77739a547a5007e13554"
)

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1
  fi
}

# The help text is this file's header: line 2 up to the first blank line.
usage() { sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--dir) OUT_DIR="$2"; shift 2 ;;
    -a|--all) FETCH_ALL=1; shift ;;
    -s|--series) FETCH_SERIES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [[ $FETCH_SERIES -eq 1 && $FETCH_ALL -eq 1 ]]; then
  echo "--series and --all fetch different sets; run them separately" >&2
  exit 2
fi

command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }
command -v sha256sum >/dev/null 2>&1 || command -v shasum >/dev/null 2>&1 || {
  echo "sha256sum or shasum is required to verify the downloads" >&2; exit 1; }

if [[ $FETCH_SERIES -eq 1 ]]; then
  files=("${SERIES_FILES[@]}" "${BASELINE_FILES[@]}")
  OUT_DIR="${OUT_DIR:-${REPO_ROOT}/data/ice_ebsd_series}"
else
  files=("${CORE_FILES[@]}")
  [[ $FETCH_ALL -eq 1 ]] && files+=("${EXTRA_FILES[@]}")
  OUT_DIR="${OUT_DIR:-${REPO_ROOT}/data/ice_ebsd}"
fi

echo "Ice EBSD data — Fan et al. 2020, CC BY 4.0"
echo "doi:10.6084/m9.figshare.13456550"
echo "Destination: ${OUT_DIR}"
echo

for entry in "${files[@]}"; do
  IFS='|' read -r name subdir fid mb sha <<< "${entry}"
  dest_dir="${OUT_DIR}/${subdir}"
  dest="${dest_dir}/${name}"
  shown="${subdir:+${subdir}/}${name}"
  mkdir -p "${dest_dir}"
  if [[ -s "${dest}" ]]; then
    if [[ "$(sha256_of "${dest}")" == "${sha}" ]]; then
      echo "  ✓ ${shown} — already present, verified"
    else
      # Never delete a file the user already has; say so instead.
      echo "  ⚠ ${shown} — present but does NOT match the published" \
           "file; delete it and re-run to fetch a verified copy" >&2
    fi
    continue
  fi
  echo "  ↓ ${shown} (~${mb} MB)"
  # -L: figshare redirects to a presigned S3 URL that expires in seconds.
  # Write to a .part file so an interrupted download is never mistaken for a
  # complete one on the next run.
  curl -fSL --progress-bar -o "${dest}.part" \
    "https://ndownloader.figshare.com/files/${fid}"
  got="$(sha256_of "${dest}.part")"
  if [[ "${got}" != "${sha}" ]]; then
    rm -f "${dest}.part"
    echo "  ✗ ${name}: checksum mismatch (expected ${sha}, got ${got})." >&2
    echo "    The download was discarded. Nothing was kept." >&2
    exit 1
  fi
  mv "${dest}.part" "${dest}"
done

echo
if [[ $FETCH_SERIES -eq 1 ]]; then
  echo "Done. ${#SERIES_FILES[@]} strain-series scans and ${#BASELINE_FILES[@]} baselines;"
  echo "data/ice_ebsd/README.md lists each scan's temperature and strain, and"
  echo "where they are published."
else
  echo "Done. The dashboard will list 'ice_ebsd' as a 2-group EBSD dataset."
fi
echo "Requires the optional extra:  pip install -e 'python/[ebsd]'"
